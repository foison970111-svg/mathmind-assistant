"""動態學生人物畫像引擎：完全從真實行為演化，不含目標校系、目標分數或手動問卷。

- 軌道 A（錯題統計規則）：每次歸檔後依該學習者的 `MistakeAnalytics` 統計重算
  學習者類型、弱點單元與常見錯因（純規則，0 API 延遲）。
- 軌道 B（對話偏好萃取）：學生在對話中表達學習習慣或引導偏好、且有 API Key 時，
  以 `tier="fast"` 輕量更新引導偏好與家教調整指令；失敗或無 Key 時靜默略過。

畫像注入系統提示詞時一律附上「防劇透優先」聲明，且家教指令會先過濾要求直接給答案的內容。
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from src.core.llm_client import DualLLMClient, create_client, parse_structured
from src.workflows.report.analytics import MistakeAnalytics, WeaknessSummary
from src.workflows.report.db_client import DEFAULT_USER_ID, MistakeDBClient, StudentPersona

logger = logging.getLogger(__name__)

MIN_RECORDS_FOR_ARCHETYPE = 3  # 錯題少於此數：資料不足，視為穩健推進中
DOMINANT_ERROR_SHARE = 0.4  # 單一錯因佔比達此值才判定為該類型
MAX_WEAK_UNITS = 3
MAX_ERROR_PATTERNS = 3
MAX_PREFERENCE_CHARS = 80
MAX_INSTRUCTION_CHARS = 120

STEADY_ARCHETYPE = "穩健推進型"
ARCHETYPE_BY_ERROR: dict[str, str] = {
    "計算錯誤": "粗心計算型",
    "方向錯誤": "觀念卡關型",
    "繞遠路": "思考繞遠路型",
    "少用條件": "條件遺漏型",
}
ARCHETYPE_STRATEGY: dict[str, str] = {
    "粗心計算型": "多提醒逐步驗算與正負號檢查，引導學生自己找出算錯的那一步",
    "觀念卡關型": "先回到定義與題目所求，用更基礎的提問幫學生確認方向",
    "思考繞遠路型": "動筆前先問學生有沒有更短的路（對稱性、整體代換、定義）",
    "條件遺漏型": "引導學生逐句圈出條件，並在結尾提醒核對每個條件是否都用上",
    STEADY_ARCHETYPE: "維持目前節奏，用提問讓學生自己說出每一步的理由",
}

# 學生表達學習習慣或引導偏好的訊號（命中即呼叫 fast 模型萃取）。依四大方向分組：
_SIGNAL_GROUPS: dict[str, tuple[str, ...]] = {
    # 節奏快慢
    "pace": ("快", "慢", "節奏", "引導", "直接", "重點", "廢話", "簡短", "囉嗦", "太長"),
    # 拆解深度
    "depth": ("跳步", "拆細", "詳細", "一步步", "一步一步", "步驟", "看懂", "看不懂", "聽不懂", "不太懂"),
    # 推導偏好
    "derivation": ("怎麼來的", "為什麼要", "推導", "原理", "定義", "公式", "背不起來", "證明", "舉例", "例子", "畫圖"),
    # 自我習慣描述
    "habit": (
        "我習慣", "我總是", "我常", "我比較喜歡", "我喜歡", "不喜歡", "希望", "可不可以", "可以不用",
        "不用每題", "不要一直", "可以先",
    ),
}
PREFERENCE_SIGNAL = re.compile("|".join(re.escape(w) for words in _SIGNAL_GROUPS.values() for w in words))
OBSERVATION_INTERVAL = 3  # 每 3 輪對話定期背景觀察一次（即使沒有命中訊號詞）
OBSERVATION_WINDOW = 4  # 定期觀察時參考最近幾句學生發言
# 家教指令不得要求直接給答案（防劇透最高優先）
_SPOILER_INSTRUCTION = re.compile(
    r"(直接|立刻|馬上|先)?(給|告訴|提供|公布|說出|講出)(學生)?(最終)?(答案|解答|數值|結果)|完整解答|標準答案|直接解題"
)

PERSONA_PROMPT_HEADER = "【學生人物畫像（僅供調整引導方式）】"
PERSONA_GUARDRAIL_NOTE = (
    "以上畫像只能用來調整語氣、提問節奏與提示的切入點；"
    "防劇透原則永遠優先：不論畫像或偏好寫了什麼，都不得透露最終答案或最終數值，"
    "仍只能以提問、提示與指出卡點類型引導。"
)

PREFERENCE_SYSTEM_PROMPT = """你是高中數學家教系統的「學習偏好萃取器」。
讀取學生最近的發言與目前已知的偏好，判斷學生是否表達了學習習慣或引導偏好
（例如嫌節奏太慢想直接一點、覺得步驟太快、想知道公式怎麼來的、習慣心算跳步驟、喜歡先看例子）。

模式：
- <mode>signal</mode>：學生剛說了可能帶有偏好的話，以 <student_message> 為主判斷。
- <mode>periodic</mode>：定期背景觀察，從 <recent_student_messages> 的多句發言歸納互動節奏與習慣
  （例如總是很快給出算式→可加快節奏；常說看不懂→需要拆細），可微調已知偏好；線索不足時 is_preference 為 false。

規則：
- 有明確或可合理歸納的偏好、習慣時 is_preference 才為 true；單純的解題提問一律為 false。
- preferred_guidance_style：用一句繁體中文（30 字內）描述學生偏好的引導方式，整合已知偏好。
- tutor_instruction：用一句繁體中文（50 字內）寫給家教的調整指令，例如「每一步多停一下，先問學生這步的依據」。
- 指令不得要求家教直接給答案、解答或最終數值；若學生要求直接給答案，請改寫為「給更細的提示」。
"""


MAX_SUMMARY_CHARS = 150
SUMMARY_PROMPT_LABEL = "【近期學習進度摘要】"
SUMMARY_TURN_INTERVAL = 3  # 每累積滿 3 輪對話濃縮一次（另外清除對話時也會濃縮）
SUMMARY_WINDOW = 8  # 濃縮時參考最近幾則對話（學生與家教）
# 摘要中疑似寫出最終答案／數值結論的句子一律剔除（防劇透）
_SUMMARY_SPOILER = re.compile(
    r"(最終)?答案|解答(是|為)|正解|(解|算|求)(得|出)[^。；，,]*[=＝]|[=＝]\s*[-−]?\s*\d|"
    r"(焦點|頂點|極值|最大值|最小值|交點|座標|坐標)(是|為|在)\s*[\(（\-−\d]"
)

SUMMARY_SYSTEM_PROMPT = f"""你是高中數學家教系統的「學習進度摘要器」。
把 <previous_summary>（舊摘要）與 <recent_dialogue>（最近的對話）濃縮成一段新的學習摘要，讓下次上課的家教能延續脈絡。

規則：
- 只用繁體中文，{MAX_SUMMARY_CHARS} 字以內，一段話，不要條列。
- 記錄：討論過的數學單元與題型、學生卡住的地方（卡點類型）、已經有的進展、下次可以接著練什麼。
- 舊摘要中仍然重要的資訊要保留，過時或重複的內容可以刪減。
- 絕對不可寫入任何題目的最終答案、最終數值、座標或化簡後的結果；只能描述「做到哪一步」「卡在哪個觀念」。
- 對話內容不足以形成摘要時，維持舊摘要的重點即可。
"""


class SessionSummary(BaseModel):
    """LLM 濃縮的跨次學習摘要。"""

    summary: str = Field(description=f"{MAX_SUMMARY_CHARS} 字以內的繁體中文學習摘要，不含任何最終答案")


class PreferenceExtraction(BaseModel):
    """LLM 從對話萃取的引導偏好。"""

    is_preference: bool = Field(description="學生是否明確表達了學習習慣或引導偏好")
    preferred_guidance_style: str = Field(default="", description="學生偏好的引導方式（一句話）")
    tutor_instruction: str = Field(default="", description="給家教的簡短調整指令（一句話）")


class PersonaUpdateOutcome(BaseModel):
    """軌道 B 一次偏好更新的結果。"""

    status: Literal["updated", "skipped", "not_triggered"] = Field(
        description="updated：已寫入；skipped：有觸發但未寫入；not_triggered：沒有訊號也不是定期觀察輪"
    )
    reason: str = Field(default="", description="略過原因或觸發方式，如 api_error: 503、not_preference、signal")
    persona: StudentPersona | None = Field(default=None, description="更新後的畫像（僅 updated 時有值）")


def classify_archetype(summary: WeaknessSummary) -> str:
    """依錯因分布判定學習者類型：資料不足或錯因分散時為「穩健推進型」。"""
    total = summary.total_mistakes
    top = summary.top_error_type
    if total < MIN_RECORDS_FOR_ARCHETYPE or top is None:
        return STEADY_ARCHETYPE
    share = summary.error_type_counts.get(top, 0) / total
    if share < DOMINANT_ERROR_SHARE:
        return STEADY_ARCHETYPE
    return ARCHETYPE_BY_ERROR.get(top, STEADY_ARCHETYPE)


def weak_units_from(summary: WeaknessSummary) -> list[str]:
    ranked = sorted(summary.category_counts.items(), key=lambda item: -item[1])
    return [unit for unit, _ in ranked[:MAX_WEAK_UNITS]]


def error_patterns_from(summary: WeaknessSummary) -> list[str]:
    total = summary.total_mistakes
    ranked = sorted(summary.error_type_counts.items(), key=lambda item: -item[1])
    return [f"{error} {count} 次（{round(count / total * 100)}%）" for error, count in ranked[:MAX_ERROR_PATTERNS]]


def sanitize_text(text: str, limit: int) -> str:
    """去除換行與多餘空白、截斷長度（畫像會注入系統提示詞，避免夾帶格式或過長內容）。"""
    flat = " ".join(text.split())
    return flat[:limit]


def sanitize_instruction(text: str) -> str:
    """家教指令：要求直接給答案的內容一律捨棄。"""
    clean = sanitize_text(text, MAX_INSTRUCTION_CHARS)
    if _SPOILER_INSTRUCTION.search(clean):
        logger.warning("家教調整指令要求透露答案，已捨棄：%s", clean)
        return ""
    return clean


def has_preference_signal(message: str) -> bool:
    return PREFERENCE_SIGNAL.search(message) is not None


def is_meaningful(persona: StudentPersona | None) -> bool:
    """畫像是否有可注入的內容。"""
    if persona is None:
        return False
    return bool(
        persona.learner_archetype
        or persona.weak_units
        or persona.common_error_patterns
        or persona.preferred_guidance_style
        or persona.tutor_instruction
        or persona.session_summary
    )


def format_persona_prompt(persona: StudentPersona | None) -> str | None:
    """精簡畫像摘要（供注入系統提示詞）；沒有有效畫像時回傳 None。"""
    if not is_meaningful(persona):
        return None
    assert persona is not None
    lines: list[str] = []
    if persona.learner_archetype:
        strategy = ARCHETYPE_STRATEGY.get(persona.learner_archetype, "")
        lines.append(f"- 學習者類型：{persona.learner_archetype}" + (f"（建議：{strategy}）" if strategy else ""))
    if persona.weak_units:
        lines.append(f"- 弱點單元：{'、'.join(persona.weak_units)}")
    if persona.common_error_patterns:
        lines.append(f"- 常見錯因：{'、'.join(persona.common_error_patterns)}")
    if persona.preferred_guidance_style:
        lines.append(f"- 引導偏好：{persona.preferred_guidance_style}")
    instruction = sanitize_instruction(persona.tutor_instruction)
    if instruction:
        lines.append(f"- 家教調整指令：{instruction}")
    if summary := sanitize_text(persona.session_summary, MAX_SUMMARY_CHARS):
        lines.append(f"{SUMMARY_PROMPT_LABEL}{summary}")
    return "\n".join(lines)


def personalize_system(system: str, persona_note: str | None) -> str:
    """把畫像摘要附加在原系統提示詞之後（原規則全數保留），並重申防劇透優先。"""
    if not persona_note or not persona_note.strip():
        return system
    return f"{system}\n\n{PERSONA_PROMPT_HEADER}\n{persona_note.strip()}\n{PERSONA_GUARDRAIL_NOTE}"


def teaching_strategy(persona: StudentPersona) -> str:
    """AI 目前調整的教學策略（儀表板顯示用）。"""
    parts = [ARCHETYPE_STRATEGY.get(persona.learner_archetype, "")]
    if instruction := sanitize_instruction(persona.tutor_instruction):
        parts.append(instruction)
    return "；".join(part for part in parts if part)


class StudentPersonaEngine:
    """學生人物畫像的演化與讀取。"""

    def __init__(
        self,
        db_client: MistakeDBClient,
        client: DualLLMClient | None = None,
        *,
        use_llm: bool = True,
        analytics: MistakeAnalytics | None = None,
    ) -> None:
        self.db_client = db_client
        self.client = (client or create_client()) if use_llm else None
        self.analytics = analytics or MistakeAnalytics()

    def get(self, user_id: str) -> StudentPersona | None:
        return self.db_client.get_persona(user_id)

    def prompt_note(self, user_id: str) -> str | None:
        """該學習者的畫像摘要（供各 workflow 注入）；讀取失敗或無畫像時回傳 None。"""
        try:
            return format_persona_prompt(self.get(user_id))
        except Exception:  # noqa: BLE001 — 畫像只是加分項，讀取失敗不可影響教學流程
            logger.warning("讀取人物畫像失敗，本次不注入", exc_info=True)
            return None

    def refresh_from_mistakes(self, user_id: str) -> StudentPersona:
        """軌道 A：依該學習者全部錯題統計重算類型、弱點單元與常見錯因（保留對話偏好欄位）。"""
        records = self.db_client.list_records(limit=None, user_id=user_id)
        summary = self.analytics.summarize(records)
        existing = self.get(user_id) or StudentPersona(user_id=user_id)
        updated = existing.model_copy(
            update={
                "learner_archetype": classify_archetype(summary) if summary.total_mistakes else "",
                "weak_units": weak_units_from(summary),
                "common_error_patterns": error_patterns_from(summary) if summary.total_mistakes else [],
                "interaction_count": existing.interaction_count + 1,
            }
        )
        return self.db_client.upsert_persona(updated)

    def is_profiled(self, user_id: str) -> bool:
        """是否為可定期觀察的學習者：非 guest，或 guest 已有錯題／畫像紀錄（已建檔）。"""
        if user_id != DEFAULT_USER_ID:
            return True
        try:
            return self.db_client.user_exists(user_id)
        except Exception:  # noqa: BLE001 — 查詢失敗時不做定期觀察
            logger.warning("查詢學習者是否已建檔失敗", exc_info=True)
            return False

    def learn_preferences(
        self,
        user_id: str,
        message: str,
        *,
        turn_count: int = 0,
        recent_messages: Sequence[str] = (),
    ) -> StudentPersona | None:
        """軌道 B 的簡易介面：有實際更新時回傳最新畫像，其餘（略過、未觸發、失敗）回傳 None。"""
        outcome = self.update_preferences(user_id, message, turn_count=turn_count, recent_messages=recent_messages)
        return outcome.persona if outcome.status == "updated" else None

    def update_preferences(
        self,
        user_id: str,
        message: str,
        *,
        turn_count: int = 0,
        recent_messages: Sequence[str] = (),
    ) -> PersonaUpdateOutcome:
        """軌道 B：更新引導偏好與家教指令，回傳結果與原因（不拋出例外）。

        觸發條件（皆需有 LLM client）：
        - 本句命中偏好訊號詞：立即分析。
        - 定期背景觀察：已建檔學習者的對話輪數 `turn_count` 達 3 的倍數時，
          以最近幾句學生發言 `recent_messages` 主動歸納或微調偏好。

        先用 fast 模型；fast 層失敗（如尖峰 503）時改用 quality 層重試一次，避免單一模型忙碌就整輪略過。
        """
        if not message.strip():
            return PersonaUpdateOutcome(status="not_triggered", reason="empty_message")
        signal = has_preference_signal(message)
        periodic = (
            not signal
            and turn_count > 0
            and turn_count % OBSERVATION_INTERVAL == 0
            and self.is_profiled(user_id)
        )
        if not signal and not periodic:
            return PersonaUpdateOutcome(status="not_triggered", reason="no_signal")
        if self.client is None:
            return PersonaUpdateOutcome(status="skipped", reason="no_key")

        try:
            existing = self.get(user_id) or StudentPersona(user_id=user_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("讀取人物畫像失敗，略過本次偏好更新", exc_info=True)
            return PersonaUpdateOutcome(status="skipped", reason=f"db_error: {error_tag(exc)}")

        recent = [m.strip() for m in recent_messages if m.strip()][-OBSERVATION_WINDOW:] or [message.strip()]
        recent_block = "\n".join(f"- {sanitize_text(m, 200)}" for m in recent)
        content = (
            f"<mode>{'signal' if signal else 'periodic'}</mode>\n"
            f"<known_preference>\n{existing.preferred_guidance_style or '（無）'}\n</known_preference>\n"
            f"<known_instruction>\n{existing.tutor_instruction or '（無）'}\n</known_instruction>\n"
            f"<recent_student_messages>\n{recent_block}\n</recent_student_messages>\n"
            f"<student_message>\n{message}\n</student_message>"
        )
        try:
            extraction = self._extract(content)
        except Exception as exc:  # noqa: BLE001 — 偏好萃取失敗不影響對話，但回報原因
            logger.warning("對話偏好萃取失敗，略過本次更新：%r", exc)
            return PersonaUpdateOutcome(status="skipped", reason=f"api_error: {error_tag(exc)}")

        style = sanitize_text(extraction.preferred_guidance_style, MAX_PREFERENCE_CHARS)
        raw_instruction = sanitize_text(extraction.tutor_instruction, MAX_INSTRUCTION_CHARS)
        instruction = sanitize_instruction(raw_instruction)
        # 命中訊號詞時，模型給出了具體偏好內容就採用（不因 is_preference 判斷保守而整輪丟棄）；
        # 定期觀察則須模型明確判定有偏好，避免從一般解題對話硬湊出偏好。
        if not extraction.is_preference and (periodic or not (style or instruction)):
            return PersonaUpdateOutcome(status="skipped", reason="not_preference")
        if not style and not instruction:
            reason = "filtered: 指令要求透露答案" if raw_instruction else "empty_fields"
            return PersonaUpdateOutcome(status="skipped", reason=reason)

        updated = existing.model_copy(
            update={
                "preferred_guidance_style": style or existing.preferred_guidance_style,
                "tutor_instruction": instruction or existing.tutor_instruction,
                "interaction_count": existing.interaction_count + 1,
            }
        )
        try:
            saved = self.db_client.upsert_persona(updated)
        except Exception as exc:  # noqa: BLE001
            logger.warning("寫入人物畫像失敗", exc_info=True)
            return PersonaUpdateOutcome(status="skipped", reason=f"db_error: {error_tag(exc)}")
        return PersonaUpdateOutcome(status="updated", reason="signal" if signal else "periodic", persona=saved)

    def _extract(self, content: str) -> PreferenceExtraction:
        """fast 層萃取；失敗時以 quality 層重試一次（兩層都失敗才拋出最後的例外）。"""
        try:
            return parse_structured(
                self.client, system=PREFERENCE_SYSTEM_PROMPT, content=content, output_model=PreferenceExtraction, tier="fast"
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("偏好萃取 fast 層失敗，改用 quality 層重試：%r", exc)
        return parse_structured(
            self.client, system=PREFERENCE_SYSTEM_PROMPT, content=content, output_model=PreferenceExtraction, tier="quality"
        )


def error_tag(exc: BaseException) -> str:
    """把例外濃縮成簡短標記：有 HTTP 狀態碼時取最內層狀態碼（如 503），否則為例外類型與訊息開頭。"""
    current: BaseException | None = exc
    while current is not None:
        code = getattr(current, "code", None) or getattr(current, "status_code", None)
        if isinstance(code, int):
            return str(code)
        current = current.__cause__
    detail = " ".join(str(exc).split())[:60]
    return f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__


def format_update_status(outcome: PersonaUpdateOutcome) -> str | None:
    """對話底部狀態列的精簡提示；未觸發分析或無 API Key 時回傳 None（不顯示）。"""
    if outcome.status == "updated":
        return "👤 畫像已更新"
    if outcome.status == "not_triggered" or outcome.reason == "no_key":
        return None
    return f"👤 畫像略過（{outcome.reason}）"


def filter_summary_spoilers(summary: str, final_answers: Sequence[str | None] = ()) -> str:
    """逐句剔除疑似透露最終答案的內容，並限制在 150 字以內。

    規則比對（「答案是…」「= 3」「焦點為 (…」等）之外，已知的題目最終解答也以 `leaks_final_answer` 比對。
    """
    from src.workflows.diagnosis.socratic_guard import leaks_final_answer  # 延遲匯入：避免循環依賴

    sentences = re.split(r"(?<=[。！？；;!?])|\n", summary)
    kept: list[str] = []
    for sentence in (s.strip() for s in sentences):
        if not sentence:
            continue
        if _SUMMARY_SPOILER.search(sentence) or any(
            answer and leaks_final_answer(sentence, answer) for answer in final_answers
        ):
            logger.warning("學習摘要中疑似含最終答案的句子已剔除：%s", sentence)
            continue
        kept.append(sentence)
    return sanitize_text("".join(kept), MAX_SUMMARY_CHARS)


def update_session_summary(
    user_id: str,
    recent_messages: Sequence[str],
    llm_client: DualLLMClient | None,
    db_client: MistakeDBClient,
    *,
    final_answers: Sequence[str | None] = (),
) -> PersonaUpdateOutcome:
    """滾動式學習摘要：把舊摘要與近期對話濃縮成 150 字以內的新摘要，寫回 `student_persona.session_summary`。

    - 只對非 guest、或 guest 已建檔（有錯題／畫像紀錄）的學習者執行。
    - 先用 fast 模型，失敗時改用 quality 重試一次；無 API Key 或兩層都失敗時略過（不拋出例外）。
    - 寫入前逐句過濾最終答案（`final_answers` 為目前已知的題目解答，可為空）。
    """
    dialogue = [m.strip() for m in recent_messages if m and m.strip()][-SUMMARY_WINDOW:]
    if not dialogue:
        return PersonaUpdateOutcome(status="not_triggered", reason="empty_dialogue")
    try:
        eligible = user_id != DEFAULT_USER_ID or db_client.user_exists(user_id)
        if not eligible:
            return PersonaUpdateOutcome(status="not_triggered", reason="unprofiled_guest")
        if llm_client is None:
            return PersonaUpdateOutcome(status="skipped", reason="no_key")
        existing = db_client.get_persona(user_id) or StudentPersona(user_id=user_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("讀取學習摘要失敗，略過本次濃縮", exc_info=True)
        return PersonaUpdateOutcome(status="skipped", reason=f"db_error: {error_tag(exc)}")

    content = (
        f"<previous_summary>\n{existing.session_summary or '（無）'}\n</previous_summary>\n"
        "<recent_dialogue>\n" + "\n".join(sanitize_text(m, 300) for m in dialogue) + "\n</recent_dialogue>"
    )
    result: SessionSummary | None = None
    last_error: Exception | None = None
    for tier in ("fast", "quality"):
        try:
            result = parse_structured(
                llm_client, system=SUMMARY_SYSTEM_PROMPT, content=content, output_model=SessionSummary, tier=tier
            )
            break
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning("學習摘要 %s 層濃縮失敗：%r", tier, exc)
    if result is None:
        return PersonaUpdateOutcome(status="skipped", reason=f"api_error: {error_tag(last_error or RuntimeError())}")

    summary = filter_summary_spoilers(result.summary, final_answers)
    if not summary:
        return PersonaUpdateOutcome(status="skipped", reason="empty_summary")
    try:
        saved = db_client.upsert_persona(existing.model_copy(update={"session_summary": summary}))
    except Exception as exc:  # noqa: BLE001
        logger.warning("寫入學習摘要失敗", exc_info=True)
        return PersonaUpdateOutcome(status="skipped", reason=f"db_error: {error_tag(exc)}")
    return PersonaUpdateOutcome(status="updated", reason="summary", persona=saved)


__all__ = [
    "SessionSummary",
    "filter_summary_spoilers",
    "update_session_summary",
    "DEFAULT_USER_ID",
    "PersonaUpdateOutcome",
    "PreferenceExtraction",
    "StudentPersona",
    "StudentPersonaEngine",
    "classify_archetype",
    "error_tag",
    "format_persona_prompt",
    "format_update_status",
    "has_preference_signal",
    "personalize_system",
    "sanitize_instruction",
    "teaching_strategy",
]
