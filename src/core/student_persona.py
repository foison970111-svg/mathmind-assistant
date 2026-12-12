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

# 學生表達學習習慣或引導偏好的訊號（命中才呼叫 LLM 萃取，避免每句話都多一次 API 呼叫）
PREFERENCE_SIGNAL = re.compile(
    r"太快|太慢|慢一點|快一點|跳步|跳太|步驟|一步一步|一步步|看不懂|聽不懂|不太懂|"
    r"怎麼來的|為什麼要|推導|原理|證明|詳細|簡短|簡單一點|講重點|直接一點|"
    r"舉例|例子|畫圖|圖形|我習慣|我比較喜歡|我喜歡|我希望|我不喜歡|不要一直|可以先"
)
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
讀取學生的一則訊息與目前已知的偏好，判斷學生是否表達了學習習慣或引導偏好
（例如想知道推導原理、覺得步驟太快、習慣跳步驟、喜歡先看例子）。

規則：
- 只有學生明確表達偏好或習慣時 is_preference 才為 true；一般解題提問一律為 false。
- preferred_guidance_style：用一句繁體中文（30 字內）描述學生偏好的引導方式，整合已知偏好。
- tutor_instruction：用一句繁體中文（50 字內）寫給家教的調整指令，例如「每一步多停一下，先問學生這步的依據」。
- 指令不得要求家教直接給答案、解答或最終數值；若學生要求直接給答案，請改寫為「給更細的提示」。
"""


class PreferenceExtraction(BaseModel):
    """LLM 從對話萃取的引導偏好。"""

    is_preference: bool = Field(description="學生是否明確表達了學習習慣或引導偏好")
    preferred_guidance_style: str = Field(default="", description="學生偏好的引導方式（一句話）")
    tutor_instruction: str = Field(default="", description="給家教的簡短調整指令（一句話）")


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

    def learn_preferences(self, user_id: str, message: str) -> StudentPersona | None:
        """軌道 B：偵測到偏好訊號且有 LLM 時萃取並更新偏好；未更新（含任何失敗）時回傳 None。"""
        if self.client is None or not message.strip() or not has_preference_signal(message):
            return None
        try:
            existing = self.get(user_id) or StudentPersona(user_id=user_id)
            content = (
                f"<known_preference>\n{existing.preferred_guidance_style or '（無）'}\n</known_preference>\n"
                f"<student_message>\n{message}\n</student_message>"
            )
            extraction = parse_structured(
                self.client,
                system=PREFERENCE_SYSTEM_PROMPT,
                content=content,
                output_model=PreferenceExtraction,
                tier="fast",
            )
            if not extraction.is_preference:
                return None
            style = sanitize_text(extraction.preferred_guidance_style, MAX_PREFERENCE_CHARS)
            instruction = sanitize_instruction(extraction.tutor_instruction)
            if not style and not instruction:
                return None
            updated = existing.model_copy(
                update={
                    "preferred_guidance_style": style or existing.preferred_guidance_style,
                    "tutor_instruction": instruction or existing.tutor_instruction,
                    "interaction_count": existing.interaction_count + 1,
                }
            )
            return self.db_client.upsert_persona(updated)
        except Exception:  # noqa: BLE001 — 偏好萃取失敗時靜默略過，不影響對話
            logger.warning("對話偏好萃取失敗，略過本次更新", exc_info=True)
            return None


__all__ = [
    "DEFAULT_USER_ID",
    "PreferenceExtraction",
    "StudentPersona",
    "StudentPersonaEngine",
    "classify_archetype",
    "format_persona_prompt",
    "has_preference_signal",
    "personalize_system",
    "sanitize_instruction",
    "teaching_strategy",
]
