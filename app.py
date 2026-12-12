"""MathMind Assistant — Streamlit 前端原型 (Sprint 4)。"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from enum import Enum

from dotenv import load_dotenv

# 必須在 import 任何 src.* 模組之前：以 .env 的最新內容覆寫行程中殘留的舊金鑰。
# Streamlit 伺服器是長時間執行的行程，不覆寫的話，啟動時載入的（可能已失效的）金鑰會一直沿用。
load_dotenv(override=True)

import streamlit as st  # noqa: E402
from pydantic import BaseModel  # noqa: E402
from streamlit.delta_generator import DeltaGenerator  # noqa: E402

from src.core.intent_router import IntentRouter, RouterDecision, WorkflowIntent
from src.core.llm_client import get_api_key, has_api_key
from src.core.ocr_engine import OCREngine, OCRResult
from src.core.student_persona import (
    OBSERVATION_WINDOW,
    SUMMARY_TURN_INTERVAL,
    SUMMARY_WINDOW,
    StudentPersonaEngine,
    error_tag,
    format_update_status,
    is_meaningful,
    teaching_strategy,
    update_session_summary,
)
from src.workflows.concept_rag.workflow import ConceptRAGWorkflow
from src.workflows.diagnosis.draft_correction import (
    CorrectionInterpreter,
    DraftCorrection,
    apply_correction,
    looks_like_correction,
    mentions_recognition_error,
    parse_correction,
)
from src.workflows.diagnosis.math_text import (
    fix_display_math,
    normalize_math_display,
    restore_literal_newlines,
)
from src.workflows.diagnosis.socratic_guard import ChatTurn, SocraticGuard, leaks_final_answer
from src.workflows.diagnosis.workflow import DiagnosisPipelineResult, DiagnosisWorkflow, format_guidance_markdown
from src.workflows.report.analytics import EMPTY_RECOMMENDATION, LearningPlan
from src.workflows.report.custom_practice import (
    MATH_UNITS,
    ComboProblemGenerator,
    archive_failed_practice_problem,
    generate_combo_practice_problem,
    judge_practice_mistake,
    to_practice_question,
)
from src.workflows.report.db_client import (
    DEFAULT_USER_ID,
    TURSO_TOKEN_ENV,
    TURSO_URL_ENV,
    MistakeRecord,
    StudentPersona,
)
from src.workflows.report.practice import (
    ERROR_LABELS,
    PracticeQuestion,
    PracticeSession,
    PracticeSet,
    SectionStatus,
    build_practice_set,
    combo_status_grid,
    evaluate_practice,
    section_statuses,
)
from src.workflows.report.workflow import ReportWorkflow, format_receipt_markdown, question_snippet

st.set_page_config(
    page_title="MathMind Assistant",
    page_icon="🧮",
    # 病歷庫儀表板（current_view == VIEW_REPORT）使用全寬版面，糾錯對話維持置中
    layout="wide" if st.session_state.get("current_view") == "report" else "centered",
)


class DiagnosisTestCase(BaseModel):
    """側欄一鍵測試情境。"""

    label: str
    question: str = ""
    draft: str
    final_answer: str | None = None  # 題目最終解答，供 Guardrail 比對


# 拋物線 $(y-1)^2 = 4(x-2)$：頂點 $(2, 1)$、$c = 1$
TEST_CASES: list[DiagnosisTestCase] = [
    DiagnosisTestCase(
        label="情境 1：計算錯誤",
        question=r"已知拋物線方程式為 $(y-1)^2 = 4(x-2)$，求其焦點與準線。",
        draft=r"$4x = y^2 - 2y + 9$",
        final_answer="(3, 1)",
    ),
    DiagnosisTestCase(
        label="情境 2：繞遠路",
        question=r"求拋物線 $(y-1)^2 = 4(x-2)$ 的焦點坐標。",
        draft=(
            r"展開得 $y^2 - 2y + 1 = 4x - 8$，設焦點 $F(a, b)$、準線 $x = d$，"
            r"取拋物線上三點 $(2, 1)$、$(3, 3)$、$(3, -1)$ 代入 $(x-a)^2 + (y-b)^2 = (x-d)^2$，"
            r"得聯立方程 $(2-a)^2 + (1-b)^2 = (2-d)^2$、$(3-a)^2 + (3-b)^2 = (3-d)^2$ ..."
        ),
        final_answer="(3, 1)",
    ),
    DiagnosisTestCase(
        label="情境 3：無想法",
        draft="我完全沒有頭緒，不知道第一步怎麼做",
    ),
]

# 各 workflow 的預設回應（Sprint 1 尚未接 LLM）。遵守防劇透原則：只提問、不給答案。
DEFAULT_RESPONSES: dict[WorkflowIntent, str] = {
    WorkflowIntent.DIAGNOSIS: (
        "我看到你的草稿了！先不急著算下去，我們一起檢查看看：\n\n"
        "- 題目給了哪些**條件**？你的草稿裡每個條件都用到了嗎？\n"
        "- 你現在這一步想達成什麼**目標**？它離題目要求的東西更近了嗎？"
    ),
    WorkflowIntent.CONCEPT_RAG: (
        "好問題！我們先回到**定義**：\n\n"
        "你能用自己的話說說這個觀念是在描述什麼嗎？試著舉一個最簡單的例子。"
    ),
    WorkflowIntent.REPORT: "學習報告功能開發中，之後會整理你常見的卡點類型與進步軌跡 📊",
    WorkflowIntent.GENERAL_CHAT: (
        "嗨，我是 MathMind 🧮！可以在左側上傳題目與手寫草稿，"
        "或直接問我數學觀念。我不會直接給答案，但會陪你一步步想出來。\n\n"
        "🎛️ **想調整互動節奏與風格？** 隨時在對話框直接告訴我，例如："
        "「**節奏快一點 / 不用每題慢慢引導**」、「**步驟拆細一點 / 一步步帶我看**」、"
        "「**講一下公式怎麼來的 / 推導原理**」、「**我習慣心算跳步驟**」，"
        "我會自動記住你的偏好並更新你的專屬學習者畫像。"
    ),
}


class StudentAction(str, Enum):
    """上傳圖片後的學生意圖快捷按鈕。"""

    DIAGNOSE = "diagnose"
    CONCEPT = "concept"
    REPORT = "report"
    CONCEPT_FOLLOWUP = "concept_followup"  # 診斷回應結尾的追問按鈕


ACTION_LABELS: dict[StudentAction, str] = {
    StudentAction.DIAGNOSE: "💡 我卡住了，幫我看算式哪裡算不出來",
    StudentAction.CONCEPT: "🧠 我不太知道為什麼要這樣做（觀念/解法困惑）",
    StudentAction.REPORT: "📊 歸檔並產生這題的錯題分析報告",
    StudentAction.CONCEPT_FOLLOWUP: "🧠 看完提示還是卡住？幫我展開這題的觀念聯想",
}

# 視圖：糾錯對話（預設）／錯題病歷庫儀表板
VIEW_TUTOR = "tutor"
VIEW_REPORT = "report"
VIEW_REPORT_LABEL = "📊 查看弱點分析報告"
AUTO_ARCHIVE_LABEL = "診斷完成後自動歸檔"
GOTO_REPORT_LABEL = "📊 前往錯題病歷庫查看完整分析 ➡️"
BACK_TO_TUTOR_LABEL = "⬅️ 返回糾錯對話"
DASHBOARD_TITLE = "📊 數甲錯題病歷庫與弱點分析儀表板"
ALL_CATEGORIES = "全部單元"
ALL_ERROR_TYPES = "全部錯因"
# 學生在對話中更正圖片辨識內容後的文字：(圖片 hash, 更正後文字)，換圖片即自然失效
CORRECTED_OCR_KEY = "corrected_ocr_text"
OCR_REFRESH_KEY = "ocr_display_refresh"  # 本輪更正了圖片內容，需重跑讓側欄顯示更新
OCR_LINE_LABELS: tuple[str, ...] = ("題目：", "學生草稿：", "草稿：")
# 相似題練習
PRACTICE_ERROR_KEY = "practice_error_choice"
PRACTICE_UNIT_KEY = "practice_unit_choice"
# 儀表板的自選組合下拉選單（與作答橫幅分開，避免切換視圖時互相影響）
GEN_ERROR_KEY = "generate_error_choice"
GEN_UNIT_KEY = "generate_unit_choice"
GENERATE_LABEL = "✨ 生成此組合練習題"
ARCHIVE_PRACTICE_LABEL = "📥 把這題歸檔為錯題"
OPTIMIZED_BADGE = "✅ 已優化"
PENDING_BADGE = "⬜ 待優化"
# 暱稱識別：系統完全依靠暱稱辨識錯題本與人物畫像
NICKNAME_LABEL = "👤 學習者暱稱"
NICKNAME_KEY = "nickname_input"
NICKNAME_STATUS_KEY = "nickname_status"  # (暱稱, 設定當下是否已有紀錄)
USER_QUERY_PARAM = "user"
MAX_NICKNAME_LENGTH = 30
NICKNAME_HINT = (
    "💡 系統完全依靠『暱稱』辨識你的專屬錯題本與 AI 人物畫像，請務必記住自己的暱稱"
    "（建議直接將含暱稱的網址加入書籤），下次輸入相同暱稱即可接續學習紀錄。"
)
NICKNAME_EXISTS_TEMPLATE = (
    "⚠️ 系統已有『{nickname}』的學習紀錄！如果是你本人回來複習，系統已自動載入你的歷史錯題與人物畫像；"
    "若是新使用者，為避免紀錄混在一起，建議改用其他專屬暱稱。"
)
NICKNAME_NEW_TEMPLATE = "✨ 已為『{nickname}』建立全新專屬檔案！"
# 進場「二選一」身分選擇卡
IDENTITY_CHOSEN_KEY = "identity_chosen"
IDENTITY_INPUT_KEY = "identity_nickname_input"
IDENTITY_ERROR_KEY = "identity_input_error"
IDENTITY_TITLE = "👋 歡迎來到 MathMind！請選擇使用方式"
IDENTITY_INPUT_LABEL = "輸入你的專屬暱稱"
IDENTITY_START_LABEL = "🚀 使用此暱稱開始"
IDENTITY_EMPTY_ERROR = "請先輸入你的專屬暱稱（不可為空白，也不可使用 guest）。"
IDENTITY_NEW_PREVIEW_TEMPLATE = "✨ 『{nickname}』目前沒有任何紀錄，按下「🚀 使用此暱稱開始」就會為你建立全新專屬檔案！"
GUEST_MODE_LABEL = "👤 以訪客模式繼續"
GUEST_MODE_HINT = (
    "不需要暱稱，直接開始提問。訪客模式的紀錄存在共用的 guest 檔案；"
    "之後隨時可以在左側欄「👤 學習者暱稱」設定或切換成自己的暱稱。"
)
NICKNAME_SUMMARY_NOTE = "📝 也會一併載入你的上次學習摘要，AI 家教會延續上次的進度。"
WELCOME_BACK_TEMPLATE = "👋 歡迎回來，**{nickname}**！上次學習摘要：{summary}"
SUMMARY_UPDATED_STATUS = "📝 學習摘要已更新"
PERSONA_TURNS_KEY = "persona_dialogue_turns"  # {暱稱: 本工作階段對話輪數}，供每 3 輪定期觀察
STYLE_TIPS_LABEL = "💡 想要調整 AI 的教學節奏或風格？點我看推薦關鍵字"
STYLE_TIPS_MARKDOWN = (
    "直接在對話框用自己的話告訴我就可以，系統會自動記住並更新你的畫像：\n\n"
    "- ⏩ **節奏快慢**：「節奏快一點」、「不用每題都慢慢引導」、「講重點就好」\n"
    "- 🪜 **拆解深度**：「步驟拆細一點」、「一步步帶我看」、「這裡跳太快我看不懂」\n"
    "- 📐 **觀念推導**：「講一下公式怎麼來的」、「想知道推導原理」、「定義背不起來」\n"
    "- 🧠 **習慣告知**：「我習慣心算跳步驟」、「我常忘記檢查條件」、「我希望先看例子」\n\n"
    "不論怎麼調整，我都會用提示與提問陪你想，不會直接給最終答案。"
)
PERSONA_EMPTY_HINT ="尚未累積足夠資料：歸檔錯題，或在對話中告訴我你的學習習慣（例如「步驟太快了」），畫像就會自動演化。"
CORRECTION_HELP = (
    "我想採用你的更正，但不確定要改的是哪一段 🤔\n\n"
    "可以用「把 A 改成 B」或「不是 A，是 B」告訴我要改哪一段。"
)


class ConceptQuery(BaseModel):
    """觀念聯想的查詢內容；附在診斷訊息上，讓追問按鈕能針對同一題展開。"""

    query_text: str
    final_answer: str | None = None  # 題目最終解答（如 DEMO 測試案例），供 Guardrail 比對
    draft_latex: str | None = None


class ActiveProblem(BaseModel):
    """目前討論中的題目：最近一次成功的診斷、觀念查詢或 DEMO 案例，供多輪追問保留上下文。"""

    question_latex: str
    draft_latex: str = ""
    final_answer: str | None = None

    @classmethod
    def from_query(cls, query: ConceptQuery) -> ActiveProblem:
        return cls(question_latex=query.query_text, draft_latex=query.draft_latex or "", final_answer=query.final_answer)


logger = logging.getLogger(__name__)


def llm_key_fingerprint() -> str:
    """目前 API Key 的指紋（雜湊，不保存金鑰本身）。

    含 LLM client 的元件以此作為快取鍵：`.env` / `st.secrets` 的金鑰一變更就重建 client，
    避免 `st.cache_resource` 在伺服器生命週期內一直沿用建立當下（可能已失效）的金鑰。
    """
    raw = f"{get_api_key('GEMINI_API_KEY') or ''}|{get_api_key('ANTHROPIC_API_KEY') or ''}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


@st.cache_resource
def _ocr_engine_for(key_fingerprint: str) -> OCREngine:
    return OCREngine()


def get_ocr_engine() -> OCREngine:
    # 有 API Key 時使用 Vision，否則自動降級為 Mock
    return _ocr_engine_for(llm_key_fingerprint())


@st.cache_resource
def _router_for(key_fingerprint: str) -> IntentRouter:
    return IntentRouter()


def get_router() -> IntentRouter:
    # 有 API Key 時以 LLM 語意分類，否則使用關鍵字；金鑰變更時自動重建
    return _router_for(llm_key_fingerprint())


@st.cache_resource
def _diagnosis_workflow_for(key_fingerprint: str) -> DiagnosisWorkflow:
    return DiagnosisWorkflow()


def get_diagnosis_workflow() -> DiagnosisWorkflow:
    # 有 API Key 時使用 LLM，否則降級為離線保底；金鑰變更時自動重建
    return _diagnosis_workflow_for(llm_key_fingerprint())


@st.cache_resource
def _concept_workflow_for(key_fingerprint: str) -> ConceptRAGWorkflow:
    return ConceptRAGWorkflow()


def get_concept_workflow() -> ConceptRAGWorkflow:
    # 有 API Key 時使用 LLM，否則降級為離線保底；金鑰變更時自動重建
    return _concept_workflow_for(llm_key_fingerprint())


@st.cache_resource
def _socratic_guard_for(key_fingerprint: str) -> SocraticGuard:
    return SocraticGuard()


def get_socratic_guard() -> SocraticGuard:
    # 有 API Key 時使用 LLM，否則降級為離線保底；金鑰變更時自動重建
    return _socratic_guard_for(llm_key_fingerprint())


@st.cache_resource
def _correction_interpreter_for(key_fingerprint: str) -> CorrectionInterpreter:
    return CorrectionInterpreter()


def get_correction_interpreter() -> CorrectionInterpreter:
    # 有 API Key 時使用 LLM，否則降級為離線保底；金鑰變更時自動重建
    return _correction_interpreter_for(llm_key_fingerprint())


@st.cache_resource
def _combo_generator_for(key_fingerprint: str) -> ComboProblemGenerator:
    return ComboProblemGenerator()


def get_combo_generator() -> ComboProblemGenerator:
    # 有 API Key 時使用 LLM，否則降級為離線保底；金鑰變更時自動重建
    return _combo_generator_for(llm_key_fingerprint())


def storage_fingerprint() -> str:
    """Turso 連線設定的指紋（雜湊，不保存權杖本身）：設定變更時重建資料庫連線。"""
    raw = f"{get_api_key(TURSO_URL_ENV) or ''}|{get_api_key(TURSO_TOKEN_ENV) or ''}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


@st.cache_resource
def _report_workflow_for(db_path: str | None, storage_fp: str = "") -> ReportWorkflow:
    # 明確指定 db_path（測試）時一律使用本地 SQLite；否則有 Turso 設定就連雲端，沒有則用本地預設檔
    return ReportWorkflow(db_path=db_path)


def get_report_workflow() -> ReportWorkflow:
    """錯題病歷庫 Workflow。

    預設使用 `data/mathmind_mistakes.db`；測試可設定 `st.session_state["report_db_path"]` 隔離資料庫。
    """
    return _report_workflow_for(st.session_state.get("report_db_path"), storage_fingerprint())


@st.cache_resource
def _persona_engine_for(key_fingerprint: str, db_path: str | None, storage_fp: str) -> StudentPersonaEngine:
    return StudentPersonaEngine(_report_workflow_for(db_path, storage_fp).db_client)


def get_persona_engine() -> StudentPersonaEngine:
    """學生人物畫像引擎：與病歷庫共用同一個資料庫；有 API Key 時才啟用對話偏好萃取。"""
    return _persona_engine_for(
        llm_key_fingerprint(), st.session_state.get("report_db_path"), storage_fingerprint()
    )


def normalize_nickname(raw: str | None) -> str:
    """暱稱正規化：去除多餘空白、限制長度；空白時為 guest。"""
    nickname = " ".join((raw or "").split())[:MAX_NICKNAME_LENGTH]
    return nickname or DEFAULT_USER_ID


def current_user_id() -> str:
    return st.session_state.get("user_id") or DEFAULT_USER_ID


def set_user_query_param(user_id: str) -> None:
    """同步網址參數 ?user=暱稱，方便學生把專屬網址加入書籤；guest 時移除參數。"""
    try:
        if user_id == DEFAULT_USER_ID:
            st.query_params.pop(USER_QUERY_PARAM, None)
        else:
            st.query_params[USER_QUERY_PARAM] = user_id
    except Exception:  # noqa: BLE001 — 網址參數只是便利功能，失敗不影響使用
        logger.warning("無法同步網址參數 user", exc_info=True)


def stored_summary(user_id: str) -> str:
    """該學習者上次的滾動式學習摘要；沒有或讀取失敗時為空字串。"""
    try:
        persona = get_persona_engine().get(user_id)
    except Exception:  # noqa: BLE001
        logger.warning("讀取學習摘要失敗", exc_info=True)
        return ""
    return persona.session_summary.strip() if persona is not None else ""


def apply_welcome_message(user_id: str) -> None:
    """依目前學習者更新開場歡迎訊息：既有暱稱且有上次學習摘要時，在歡迎語前加上「歡迎回來」與摘要。"""
    messages = st.session_state.get("messages") or []
    if not messages or not messages[0].get("welcome"):
        return  # 對話已清除或開場訊息不在了：不改動
    summary = stored_summary(user_id) if user_id != DEFAULT_USER_ID else ""
    welcome = DEFAULT_RESPONSES[WorkflowIntent.GENERAL_CHAT]
    if summary:
        welcome = f"{WELCOME_BACK_TEMPLATE.format(nickname=user_id, summary=summary)}\n\n{welcome}"
    messages[0]["content"] = welcome


def switch_user(user_id: str) -> None:
    """切換目前學習者：同步網址參數與側欄暱稱、標記已選擇身分，並更新開場歡迎訊息。"""
    if user_id != current_user_id():
        st.session_state.archived_image_hashes = set()
        st.session_state.archived_practice_ids = set()
    st.session_state.user_id = user_id
    st.session_state[NICKNAME_KEY] = "" if user_id == DEFAULT_USER_ID else user_id
    st.session_state[IDENTITY_CHOSEN_KEY] = True
    set_user_query_param(user_id)
    apply_welcome_message(user_id)


def sync_nickname() -> None:
    """側欄暱稱輸入框 on_change：切換學習者（等同完成進場身分選擇）。"""
    switch_user(normalize_nickname(st.session_state.get(NICKNAME_KEY)))


def confirm_identity() -> None:
    """進場選擇卡「🚀 使用此暱稱開始」on_click：暱稱不可為空或 guest。"""
    user_id = normalize_nickname(st.session_state.get(IDENTITY_INPUT_KEY))
    if user_id == DEFAULT_USER_ID:
        st.session_state[IDENTITY_ERROR_KEY] = True
        return
    st.session_state[IDENTITY_ERROR_KEY] = False
    switch_user(user_id)


def choose_guest() -> None:
    """進場選擇卡「👤 以訪客模式繼續」on_click。"""
    st.session_state[IDENTITY_ERROR_KEY] = False
    switch_user(DEFAULT_USER_ID)


def render_identity_selector() -> None:
    """進場「二選一」身分選擇卡：建立／載入專屬學習檔案，或以訪客模式快速體驗（不阻擋對話）。"""
    with st.container(border=True):
        st.markdown(f"### {IDENTITY_TITLE}")
        profile_col, guest_col = st.columns(2)
        with profile_col:
            st.markdown("**🔐 建立／載入專屬學習檔案**")
            st.text_input(
                IDENTITY_INPUT_LABEL,
                key=IDENTITY_INPUT_KEY,
                max_chars=MAX_NICKNAME_LENGTH,
                placeholder="例如：小明-高二",
            )
            st.caption(NICKNAME_HINT)
            candidate = normalize_nickname(st.session_state.get(IDENTITY_INPUT_KEY))
            if candidate != DEFAULT_USER_ID:
                render_identity_preview(candidate)
            if st.session_state.get(IDENTITY_ERROR_KEY):
                st.error(IDENTITY_EMPTY_ERROR)
            st.button(IDENTITY_START_LABEL, key="identity_start", on_click=confirm_identity, type="primary")
        with guest_col:
            st.markdown("**⚡ 免註冊快速體驗**")
            st.caption(GUEST_MODE_HINT)
            st.button(GUEST_MODE_LABEL, key="identity_guest", on_click=choose_guest)


def render_identity_preview(candidate: str) -> None:
    """選擇卡內的重複暱稱即時檢測：已有紀錄 → 提示會載入歷史錯題、畫像與上次學習摘要；新暱稱 → 建立新檔案。"""
    try:
        existed = get_report_workflow().db_client.user_exists(candidate)
    except Exception:  # noqa: BLE001
        logger.warning("查詢暱稱是否已存在失敗", exc_info=True)
        return
    if existed:
        message = NICKNAME_EXISTS_TEMPLATE.format(nickname=candidate)
        if stored_summary(candidate):
            message += NICKNAME_SUMMARY_NOTE
        st.warning(message)
    else:
        st.success(IDENTITY_NEW_PREVIEW_TEMPLATE.format(nickname=candidate))


def nickname_existed(user_id: str) -> bool | None:
    """設定暱稱「當下」資料庫是否已有該暱稱的紀錄（之後自己歸檔不會把提示改成重複警告）。

    查詢失敗時回傳 None（不顯示重複判斷）。
    """
    status = st.session_state.get(NICKNAME_STATUS_KEY)
    if status is not None and status[0] == user_id:
        return status[1]
    try:
        existed = get_report_workflow().db_client.user_exists(user_id)
    except Exception:  # noqa: BLE001
        logger.warning("查詢暱稱是否已存在失敗", exc_info=True)
        return None
    st.session_state[NICKNAME_STATUS_KEY] = (user_id, existed)
    return existed


def render_nickname() -> None:
    """側欄頂部：學習者暱稱輸入框、記憶提醒與重複暱稱即時提示。"""
    user_id = current_user_id()
    if NICKNAME_KEY not in st.session_state:
        st.session_state[NICKNAME_KEY] = "" if user_id == DEFAULT_USER_ID else user_id
    st.text_input(
        NICKNAME_LABEL,
        key=NICKNAME_KEY,
        on_change=sync_nickname,
        max_chars=MAX_NICKNAME_LENGTH,
        placeholder="未填寫時以 guest 身分使用",
    )
    st.caption(NICKNAME_HINT)
    if user_id == DEFAULT_USER_ID:
        return
    existed = nickname_existed(user_id)
    if existed:
        st.warning(NICKNAME_EXISTS_TEMPLATE.format(nickname=user_id))
    elif existed is not None:
        st.success(NICKNAME_NEW_TEMPLATE.format(nickname=user_id))


def persona_kwargs() -> dict[str, str]:
    """目前學習者有有效畫像時回傳 {"persona_note": 摘要}，否則為空（各 workflow 照原本提示詞執行）。"""
    try:
        note = get_persona_engine().prompt_note(current_user_id())
    except Exception:  # noqa: BLE001 — 畫像只是加分項，失敗不影響教學流程
        logger.warning("取得人物畫像失敗，本次不注入", exc_info=True)
        return {}
    return {"persona_note": note} if note else {}


def refresh_persona_from_mistakes() -> None:
    """軌道 A：錯題歸檔成功後，依該學習者的錯題統計即時重算畫像（純規則，無 API 呼叫）。"""
    try:
        get_persona_engine().refresh_from_mistakes(current_user_id())
    except Exception:  # noqa: BLE001
        logger.warning("錯題歸檔後更新人物畫像失敗", exc_info=True)


def recent_student_messages(user_text: str, window: int = OBSERVATION_WINDOW) -> list[str]:
    """最近幾句學生發言（含本句；本句尚未寫入對話紀錄）。"""
    previous = [str(m["content"]) for m in st.session_state.messages if m["role"] == "user"]
    return [*previous, user_text][-window:]


def next_dialogue_turn() -> int:
    """目前學習者在本次工作階段的對話輪數 +1 並回傳（依暱稱分別累計，切換暱稱不會混算）。"""
    user_id = current_user_id()
    turns: dict[str, int] = st.session_state.setdefault(PERSONA_TURNS_KEY, {})
    turns[user_id] = turns.get(user_id, 0) + 1
    return turns[user_id]


def known_final_answers() -> list[str]:
    """目前已知的題目最終解答（討論中的題目、作答中的相似題），供學習摘要過濾劇透。"""
    answers: list[str | None] = []
    if (problem := st.session_state.get("active_problem")) is not None:
        answers.append(problem.final_answer)
    if (session := st.session_state.get("practice_session")) is not None:
        answers.append(session.current.final_answer)
    return [answer for answer in answers if answer]


def summary_dialogue_lines() -> list[str]:
    """最近的對話（學生與家教），轉成摘要濃縮用的文字行；不含開場歡迎訊息。"""
    lines = [
        f"{'學生' if msg['role'] == 'user' else '家教'}：{msg['content']}"
        for msg in st.session_state.get("messages", [])
        if msg["role"] in ("user", "assistant") and not msg.get("welcome")
    ]
    return lines[-SUMMARY_WINDOW:]


def refresh_session_summary() -> str | None:
    """滾動式學習摘要：把舊摘要與近期對話濃縮後寫回資料庫；成功時回傳狀態列提示，略過或失敗時為 None（靜默）。"""
    lines = summary_dialogue_lines()
    if not any(line.startswith("學生：") for line in lines):
        return None
    try:
        engine = get_persona_engine()
        outcome = update_session_summary(
            current_user_id(), lines, engine.client, engine.db_client, final_answers=known_final_answers()
        )
    except Exception:  # noqa: BLE001 — 摘要只是加分項，失敗不影響對話
        logger.warning("學習摘要濃縮發生未預期錯誤", exc_info=True)
        return None
    if outcome.status != "updated":
        if outcome.status == "skipped":
            logger.warning("學習摘要略過：%s", outcome.reason)
        return None
    return SUMMARY_UPDATED_STATUS


def learn_preferences(user_text: str, turn_count: int) -> str | None:
    """軌道 B：對話中更新引導偏好，回傳狀態列提示（本輪沒有觸發分析時為 None）。

    命中偏好訊號詞時立即分析；另外每位學習者的對話輪數達 3 的倍數時做一次定期背景觀察。
    失敗不影響主回覆，但會以「👤 畫像略過（原因）」顯示在狀態列，方便即時排查。
    """
    user_id = current_user_id()
    try:
        outcome = get_persona_engine().update_preferences(
            user_id,
            user_text,
            turn_count=turn_count,
            recent_messages=recent_student_messages(user_text),
        )
    except Exception as exc:  # noqa: BLE001 — 防禦性保底，update_preferences 正常不會拋出
        logger.warning("對話偏好萃取發生未預期錯誤", exc_info=True)
        return f"👤 畫像略過（unexpected: {error_tag(exc)}）"
    return format_update_status(outcome)


def init_session() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = [
            # welcome 標記：載入既有暱稱時可改寫為「歡迎回來＋上次學習摘要」，也不會被算進摘要內容
            {"role": "assistant", "content": DEFAULT_RESPONSES[WorkflowIntent.GENERAL_CHAT], "welcome": True}
        ]
    if "ocr_result" not in st.session_state:
        st.session_state.ocr_result = None
    if "ocr_image_hash" not in st.session_state:
        st.session_state.ocr_image_hash = None
    if "pending_action" not in st.session_state:
        st.session_state.pending_action = None
    if "pending_query" not in st.session_state:
        st.session_state.pending_query = None
    if "image_diagnosis" not in st.session_state:
        st.session_state.image_diagnosis = None  # (圖片 hash, DiagnosisPipelineResult)
    if "archived_image_hashes" not in st.session_state:
        st.session_state.archived_image_hashes = set()
    if "active_problem" not in st.session_state:
        st.session_state.active_problem = None
    if "current_view" not in st.session_state:
        st.session_state.current_view = VIEW_TUTOR
    if "auto_archive_enabled" not in st.session_state:
        # 獨立於勾選框 widget 保存：切到儀表板時勾選框不會繪製，widget 狀態會被清除
        st.session_state.auto_archive_enabled = False
    if "practice_session" not in st.session_state:
        st.session_state.practice_session = None  # 進行中的相似題作答（PracticeSession）
    if "pending_generation" not in st.session_state:
        st.session_state.pending_generation = None  # 待生成的 (錯因, 單元)
    if "archived_practice_ids" not in st.session_state:
        st.session_state.archived_practice_ids = set()  # 已歸檔的自選組合練習題，防重複寫入
    if "user_id" not in st.session_state:
        # 網址參數 ?user=暱稱 優先（書籤網址），否則以 guest 身分使用
        try:
            from_url = st.query_params.get(USER_QUERY_PARAM)
        except Exception:  # noqa: BLE001
            from_url = None
        st.session_state.user_id = normalize_nickname(from_url)
        # 書籤網址已帶 ?user=暱稱：視同已選擇身分，不再顯示進場選擇卡，並載入上次學習摘要
        st.session_state[IDENTITY_CHOSEN_KEY] = bool((from_url or "").strip())
        if st.session_state[IDENTITY_CHOSEN_KEY]:
            apply_welcome_message(st.session_state.user_id)
    if IDENTITY_CHOSEN_KEY not in st.session_state:
        st.session_state[IDENTITY_CHOSEN_KEY] = False


def sync_auto_archive() -> None:
    """勾選框 on_change：將勾選狀態寫回偏好設定。"""
    st.session_state.auto_archive_enabled = st.session_state.auto_archive_checkbox


def maybe_auto_archive(ocr_result: OCRResult | None, diagnosis: DiagnosisPipelineResult | None) -> dict[str, object] | None:
    """勾選「診斷完成後自動歸檔」時，於圖片診斷成功後自動歸檔；回傳歸檔訊息（未觸發則為 None）。

    只在目前圖片尚未歸檔時觸發，並沿用 run_archive 的防重複歸檔與失敗不誤標邏輯。
    """
    if (
        not st.session_state.auto_archive_enabled
        or ocr_result is None
        or diagnosis is None
        or st.session_state.ocr_image_hash in st.session_state.archived_image_hashes
    ):
        return None
    reply = run_archive(ocr_result)
    reply["debug"] = f"🤖 自動歸檔｜{reply.get('debug', '')}"
    return reply


def set_active_problem(query: ConceptQuery) -> None:
    if query.query_text.strip():
        st.session_state.active_problem = ActiveProblem.from_query(query)


def queue_action(action: StudentAction, query: ConceptQuery | None = None) -> None:
    """按鈕 on_click：記錄動作（與追問對應的題目），於本輪 render_history 之前處理，回應才能立即顯示。"""
    st.session_state.pending_action = action
    st.session_state.pending_query = query


def ocr_concept_query(ocr_result: OCRResult | None) -> ConceptQuery:
    """上傳圖片的 OCR 結果同時包含題目與草稿；無圖片時為空查詢。"""
    if ocr_result is None:
        return ConceptQuery(query_text="")
    return ConceptQuery(query_text=ocr_result.latex_text, draft_latex=ocr_result.latex_text)


def render_sidebar() -> OCRResult | None:
    with st.sidebar:
        render_nickname()
        if (session := st.session_state.practice_session) is not None:
            st.info(f"📝 正在作答相似題：{session.current.title}（可上傳草稿圖片一起檢核）")
        st.header("📤 上傳題目 / 草稿")
        uploaded = st.file_uploader("支援 PNG / JPG", type=["png", "jpg", "jpeg"])

        if st.button("清除對話"):
            # 清除前先把這段對話濃縮進滾動式學習摘要，下次回來仍能接續
            with st.spinner("正在整理這段對話的學習摘要..."):
                refresh_session_summary()
            st.session_state.messages = []
            st.session_state.active_problem = None
            st.session_state.practice_session = None
            st.rerun()

        if uploaded is None:
            st.session_state.ocr_result = None
            st.session_state.ocr_image_hash = None
            return None

        st.image(uploaded, caption=uploaded.name)
        result = recognize_once(uploaded.getvalue())
        if result is None:
            return None

        # 學生在對話中更正過這張圖片時，顯示與後續診斷／觀念聯想／歸檔都採用更正後的文字
        corrected = st.session_state.get(CORRECTED_OCR_KEY)
        if corrected is not None and corrected[0] == st.session_state.ocr_image_hash:
            result = result.model_copy(update={"latex_text": corrected[1]})

        mode = "Mock" if get_ocr_engine().is_mock else "Claude Vision"
        with st.expander(f"🔍 OCR 辨識結果 ({mode})", expanded=True):
            st.markdown(normalize_math_display(format_ocr_markdown(result.latex_text)))
            if corrected is not None and corrected[0] == st.session_state.ocr_image_hash:
                st.caption("✏️ 已套用你在對話中的更正")
            st.caption(format_ocr_summary(result))

        return result


def format_ocr_markdown(text: str) -> str:
    """OCR 文字逐行分段呈現：Markdown 會把單一換行併成同一段，因此改以空行分隔；行首標籤加粗。"""
    lines: list[str] = []
    # 先還原字面上的 \n 並修復跨行／未閉合的 $$，否則逐行分段後公式會斷裂成紅字
    text = fix_display_math(restore_literal_newlines(text))
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        for label in OCR_LINE_LABELS:
            if line.startswith(label):
                line = f"**{label}**{line[len(label):].strip()}"
                break
        lines.append(line)
    return "\n\n".join(lines)


def format_ocr_summary(result: OCRResult) -> str:
    return f"含手寫草稿：{'是' if result.has_handwritten_draft else '否'}｜信心：{result.confidence:.0%}"


def recognize_once(image_bytes: bytes) -> OCRResult | None:
    """同一張圖片只辨識一次：Streamlit 每次互動都會重跑腳本，避免重複呼叫 Vision API。

    辨識失敗時在側欄顯示錯誤並回傳 None（不快取，重新上傳或重整即可重試）。
    """
    image_hash = hashlib.sha256(image_bytes).hexdigest()
    if st.session_state.ocr_image_hash == image_hash and st.session_state.ocr_result is not None:
        return st.session_state.ocr_result

    try:
        with st.spinner("正在辨識圖片..."):
            result = get_ocr_engine().recognize(image_bytes)
    except Exception as e:
        st.session_state.ocr_result = None
        st.session_state.ocr_image_hash = None
        st.error(f"圖片辨識失敗，請稍後再試或直接以文字描述你的問題。（{e}）")
        return None

    st.session_state.ocr_result = result
    st.session_state.ocr_image_hash = image_hash
    return result


def render_test_cases() -> DiagnosisTestCase | None:
    """側欄開發者測試區（預設收合）；回傳被點擊的案例。"""
    clicked: DiagnosisTestCase | None = None
    with st.sidebar:
        st.divider()
        with st.expander("🛠️ 開發者 DEMO 測試區", expanded=False):
            st.caption("🧪 一鍵帶入題目與草稿，直接觸發 DiagnosisWorkflow")
            # 先畫完所有按鈕再回傳，避免點擊後其餘按鈕在本輪消失
            for i, case in enumerate(TEST_CASES):
                if st.button(case.label, key=f"test_case_{i}", width="stretch"):
                    clicked = case
    return clicked


def render_records_panel(panel: DeltaGenerator) -> None:
    """側欄「📚 我的錯題病歷庫」：累計題數與查看報告快捷按鈕。"""
    with panel:
        st.divider()
        st.subheader("📚 我的錯題病歷庫")
        try:
            count = get_report_workflow().db_client.count_records(user_id=current_user_id())
        except Exception as e:
            st.caption(f"⚠️ 病歷庫讀取失敗：{e}")
            return
        st.metric("累計錯題", f"{count} 題")
        st.button(
            VIEW_REPORT_LABEL,
            key="view_report",
            on_click=set_view,
            args=(VIEW_REPORT,),
            width="stretch",
            disabled=st.session_state.current_view == VIEW_REPORT,
        )


def render_action_buttons() -> None:
    """上傳圖片後浮出的 3 大學生意圖快捷按鈕。"""
    st.markdown("**📷 已收到你的圖片，想要我怎麼幫你？**")
    for action in (StudentAction.DIAGNOSE, StudentAction.CONCEPT, StudentAction.REPORT):
        st.button(
            ACTION_LABELS[action],
            key=f"action_{action.value}",
            on_click=queue_action,
            args=(action,),
            width="stretch",
        )
    st.checkbox(
        AUTO_ARCHIVE_LABEL,
        value=st.session_state.auto_archive_enabled,
        key="auto_archive_checkbox",
        on_change=sync_auto_archive,
        help="預設關閉，由你決定哪些題目要歸檔；勾選後，每張圖片診斷完成會自動寫入病歷庫（同一題只歸檔一次）。",
    )


def run_diagnosis(
    debug: str, concept_query: ConceptQuery, **run_kwargs: object
) -> tuple[dict[str, object], DiagnosisPipelineResult | None]:
    """執行 DiagnosisWorkflow，回傳 (助理訊息, 診斷結果)；失敗時改用預設引導、結果為 None。

    成功的診斷回應會附帶「觀念聯想」追問按鈕，並記下該題內容（concept_query）供追問使用。
    """
    try:
        with st.spinner("正在分析你的草稿..."):
            result = get_diagnosis_workflow().run(**run_kwargs, **persona_kwargs())
    except Exception as e:
        reply = {
            "role": "assistant",
            "content": DEFAULT_RESPONSES[WorkflowIntent.DIAGNOSIS],
            "debug": f"{debug}｜⚠️ 診斷失敗，改用預設引導：{e}",
        }
        return reply, None

    set_active_problem(concept_query)
    guard_status = "⛔ 已攔截劇透" if result.guidance.contains_spoiler else "✅ 通過"
    reply = {
        "role": "assistant",
        "content": format_guidance_markdown(result),
        "debug": f"{debug}｜🛡️ Guardrail：{guard_status}",
        "followup": StudentAction.CONCEPT_FOLLOWUP,
        "concept_query": concept_query,
    }
    return reply, result


def remember_image_diagnosis(result: DiagnosisPipelineResult | None) -> None:
    """記下當前圖片的診斷結果，供「📊 歸檔」按鈕直接使用，不必重新診斷。"""
    if result is not None and st.session_state.ocr_image_hash is not None:
        st.session_state.image_diagnosis = (st.session_state.ocr_image_hash, result)


def current_image_diagnosis(ocr_result: OCRResult | None) -> DiagnosisPipelineResult | None:
    """目前圖片的診斷結果；學生修改辨識文字後，舊文字的診斷不再沿用。"""
    cached = st.session_state.image_diagnosis
    if (
        cached is not None
        and ocr_result is not None
        and cached[0] == st.session_state.ocr_image_hash
        and cached[1].question_latex == ocr_result.latex_text
    ):
        return cached[1]
    return None


def set_view(view: str) -> None:
    """按鈕 on_click：切換「糾錯對話」與「錯題病歷庫儀表板」視圖。"""
    st.session_state.current_view = view


def practice_intro_message(session: PracticeSession) -> dict[str, object]:
    question = session.current
    total = len(session.practice_set.questions)
    how_to = (
        "請先在下方作答區選出**錯因**、再選**單元**，然後在對話框說明你的理由與修正方式。"
        if question.kind == "error_unit_combo"
        else "完成後直接在下方對話框寫下你的做法或答案（也可以上傳草稿圖片），我會檢核你是否依建議調整做法。"
    )
    return {
        "role": "assistant",
        "content": (
            f"📝 **開始作答相似題（{session.index + 1}/{total}）：{question.title}**\n\n{question.prompt}\n\n"
            f"🧭 **建議切入策略**：{question.strategy}\n\n💡 **提示**：{question.hint}\n\n{how_to}"
        ),
        "debug": f"📝 相似題練習模式｜{question.optimization_note}"
        if question.kind == "custom_combo"
        else "📝 相似題練習模式",
    }


def _reset_practice_choices() -> None:
    st.session_state.pop(PRACTICE_ERROR_KEY, None)
    st.session_state.pop(PRACTICE_UNIT_KEY, None)


def start_practice(practice_set: PracticeSet, index: int) -> None:
    """按鈕 on_click：選定相似題並切回糾錯對話頁作答。"""
    session = PracticeSession(practice_set=practice_set, index=index)
    st.session_state.practice_session = session
    st.session_state.current_view = VIEW_TUTOR
    _reset_practice_choices()
    st.session_state.messages.append(practice_intro_message(session))


def next_practice() -> None:
    """按鈕 on_click：切換到下一題。"""
    session: PracticeSession | None = st.session_state.practice_session
    if session is None or not session.has_next:
        return
    session = session.model_copy(
        update={"index": session.index + 1, "attempts": 0, "has_mistake": False, "wrong_attempt": ""}
    )
    st.session_state.practice_session = session
    _reset_practice_choices()
    st.session_state.messages.append(practice_intro_message(session))


def stop_practice() -> None:
    """按鈕 on_click：離開相似題練習模式。"""
    if st.session_state.practice_session is None:
        return
    st.session_state.practice_session = None
    _reset_practice_choices()
    st.session_state.messages.append(
        {"role": "assistant", "content": "⏹️ 已結束相似題練習，回到一般糾錯對話。", "debug": "📝 相似題練習模式已結束"}
    )


def render_practice_banner() -> None:
    """糾錯對話頁輸入區上方：目前題目（含算式）、策略與提示、錯因 × 單元選單與生成、歸檔與離開／切換操作。"""
    session: PracticeSession | None = st.session_state.practice_session
    if session is None:
        return
    question = session.current
    total = len(session.practice_set.questions)
    with st.container(border=True):
        st.markdown(f"**📝 目前正在作答相似題（{session.index + 1}/{total}）｜{question.title}**")
        st.markdown(normalize_math_display(question.prompt))
        st.caption(normalize_math_display(f"🧭 建議策略：{question.strategy}"))
        st.caption(normalize_math_display(f"💡 提示：{question.hint}"))

        # ① 先選錯因 → ② 再選單元：判斷題用來作答；任何題目都可用來生成新的組合練習題
        unit_options = list(dict.fromkeys([*question.unit_choices, *MATH_UNITS]))
        error_choice = st.selectbox(
            "① 先選錯因", ERROR_LABELS, index=None, placeholder="選擇錯因", key=PRACTICE_ERROR_KEY
        )
        unit_choice = st.selectbox(
            "② 再選單元",
            unit_options,
            index=None,
            placeholder="先選錯因後再選單元",
            key=PRACTICE_UNIT_KEY,
            disabled=error_choice is None,
        )
        st.button(
            GENERATE_LABEL,
            key="generate_banner",
            on_click=request_generation,
            args=(error_choice, unit_choice),
            disabled=error_choice is None or unit_choice not in MATH_UNITS,
        )

        if question.kind == "custom_combo" and session.has_mistake:
            if question.problem_id in st.session_state.archived_practice_ids:
                st.caption("📥 這題已歸檔至錯題病歷庫")
            else:
                st.button(ARCHIVE_PRACTICE_LABEL, key="practice_archive", on_click=archive_practice_from_banner)

        next_col, report_col, stop_col = st.columns(3)
        next_col.button("⏭️ 下一題", key="practice_next", on_click=next_practice, disabled=not session.has_next)
        report_col.button("🔀 回病歷庫換題", key="practice_switch", on_click=set_view, args=(VIEW_REPORT,))
        stop_col.button("⏹️ 結束練習", key="practice_stop", on_click=stop_practice)


def request_generation(error_type: str | None, unit: str | None) -> None:
    """「✨ 生成此組合練習題」on_click：記錄要生成的組合並切回對話頁；實際生成於本輪主流程進行（可顯示進度）。"""
    if error_type is None or unit is None:
        return
    st.session_state.pending_generation = (error_type, unit)
    st.session_state.current_view = VIEW_TUTOR


def run_pending_generation() -> None:
    """生成自選組合練習題，並以它開始作答（題目顯示於對話頁上方的作答橫幅）。"""
    error_type, unit = st.session_state.pending_generation
    st.session_state.pending_generation = None
    try:
        with st.spinner(f"正在生成「{error_type} × {unit}」練習題..."):
            problem = generate_combo_practice_problem(error_type, unit, get_combo_generator())
    except Exception as e:
        st.session_state.messages.append(
            {"role": "assistant", "content": "練習題生成失敗，請稍後再試一次。", "debug": f"✨ 自選組合練習 | ⚠️ {e}"}
        )
        return
    start_practice(PracticeSet(questions=[to_practice_question(problem)]), 0)


def archive_practice(debug_prefix: str = "") -> dict[str, object]:
    """把目前答錯的自選組合練習題（與錯誤作答）寫入錯題病歷庫；同一題只歸檔一次，失敗時不標記。"""
    session: PracticeSession = st.session_state.practice_session
    question = session.current
    try:
        record = archive_failed_practice_problem(
            question,
            session.wrong_attempt,
            get_report_workflow().db_client,
            st.session_state.archived_practice_ids,
            user_id=current_user_id(),
        )
        total = get_report_workflow().db_client.count_records(user_id=current_user_id())
    except Exception as e:
        return {
            "role": "assistant",
            "content": "歸檔時發生問題，這題暫時沒有寫入病歷庫，請稍後再試一次。",
            "debug": f"{debug_prefix}📊 練習題歸檔 | ⚠️ 歸檔失敗：{e}",
        }
    if record is None:
        return {
            "role": "assistant",
            "content": "這題已經在你的數甲病歷庫裡了，不會重複寫入。",
            "debug": f"{debug_prefix}📊 此練習題已歸檔過，未重複寫入 | 🗄️ 累計 {total} 題",
            "goto_report": True,
        }
    refresh_persona_from_mistakes()
    return {
        "role": "assistant",
        "content": format_receipt_markdown(record),
        "debug": f"{debug_prefix}📊 練習題已歸檔至病歷庫 | 🗄️ 累計 {total} 題",
        "goto_report": True,
    }


def archive_practice_from_banner() -> None:
    """作答橫幅「📥 把這題歸檔為錯題」on_click。"""
    session: PracticeSession | None = st.session_state.practice_session
    if session is None or not session.has_mistake:
        return
    st.session_state.messages.append({"role": "user", "content": ARCHIVE_PRACTICE_LABEL})
    st.session_state.messages.append(archive_practice())


def run_practice_check(user_text: str, ocr_result: OCRResult | None) -> tuple[dict[str, object], dict[str, object] | None]:
    """檢核相似題作答：是否依建議調整做法（判斷題另檢核錯因與單元），再接續蘇格拉底引導；不透露答案。

    自選組合生成題答錯時記錄錯誤作答；勾選自動歸檔時一併歸檔。回傳 (檢核回覆, 自動歸檔回覆或 None)。
    """
    session: PracticeSession = st.session_state.practice_session
    question: PracticeQuestion = session.current
    draft = ocr_result.latex_text if ocr_result is not None else ""
    feedback = evaluate_practice(
        question,
        user_text,
        draft,
        error_choice=st.session_state.get(PRACTICE_ERROR_KEY),
        unit_choice=st.session_state.get(PRACTICE_UNIT_KEY),
    )
    mistake = question.kind == "custom_combo" and judge_practice_mistake(question, user_text, draft)
    update: dict[str, object] = {"attempts": session.attempts + 1}
    if mistake:
        update |= {"has_mistake": True, "wrong_attempt": "\n".join(part for part in (user_text, draft) if part)}
    session = session.model_copy(update=update)
    st.session_state.practice_session = session

    problem = ActiveProblem(question_latex=question.prompt, draft_latex=draft, final_answer=question.final_answer)
    followup = run_followup(user_text, problem)
    sections = [f"📝 **相似題檢核｜{question.title}**", feedback.feedback]
    archived = question.problem_id in st.session_state.archived_practice_ids
    if mistake:
        note = "🔍 這次的結果和題目要求的不一致，先別急著看答案，照著建議策略再檢查一次。"
        if not archived and not st.session_state.auto_archive_enabled:
            note += f"想記下這次的錯誤，可以按上方的「{ARCHIVE_PRACTICE_LABEL}」。"
        sections.append(note)
    sections.append(followup["content"])
    reply = {
        "role": "assistant",
        "content": "\n\n".join(sections),
        "debug": f"📝 相似題作答檢核｜{followup['debug']}",
    }

    archive_reply = None
    if mistake and st.session_state.auto_archive_enabled and not archived:
        archive_reply = archive_practice(debug_prefix="🤖 自動歸檔｜")
    return reply, archive_reply


def run_archive(ocr_result: OCRResult | None) -> dict[str, object]:
    """入口：上傳圖片後的「📊 歸檔」按鈕，回覆精簡歸檔收據（附前往病歷庫按鈕）。

    沿用此圖片已有的診斷結果；尚未診斷時先在背景執行 DiagnosisWorkflow 取得錯因與切入點。
    同一張圖片只寫入一次，避免重複點擊灌水弱點統計。
    """
    image_hash = st.session_state.ocr_image_hash
    if ocr_result is None or image_hash is None:
        return {"role": "assistant", "content": "請先在左側上傳題目或草稿圖片，再進行歸檔。"}

    try:
        if image_hash in st.session_state.archived_image_hashes:
            total = get_report_workflow().db_client.count_records(user_id=current_user_id())
            return {
                "role": "assistant",
                "content": "這題已經在你的數甲病歷庫裡了，不會重複寫入。",
                "debug": f"📊 此題已歸檔過，未重複寫入 | 🗄️ 累計 {total} 題",
                "goto_report": True,
            }

        with st.spinner("正在診斷錯因並歸檔至病歷庫..."):
            diagnosis = current_image_diagnosis(ocr_result)
            if diagnosis is None:
                diagnosis = get_diagnosis_workflow().run(ocr_result=ocr_result)
                remember_image_diagnosis(diagnosis)
            result = get_report_workflow().archive_diagnosis(diagnosis, user_id=current_user_id())
    except Exception as e:
        return {
            "role": "assistant",
            "content": "歸檔時發生問題，這題暫時沒有寫入病歷庫，請稍後再試一次。",
            "debug": f"📊 錯題歸檔 | ⚠️ 歸檔失敗：{e}",
        }

    st.session_state.archived_image_hashes.add(image_hash)
    refresh_persona_from_mistakes()
    return {
        "role": "assistant",
        "content": format_receipt_markdown(result.saved_record),
        "debug": f"📊 錯題已歸檔至病歷庫 | 🗄️ 累計 {result.summary.total_mistakes} 題",
        "goto_report": True,
    }


def open_report_view() -> dict[str, object]:
    """入口：對話框輸入查看報告類指令 → 切換至病歷庫儀表板，並在對話中留下紀錄。"""
    st.session_state.current_view = VIEW_REPORT
    return {
        "role": "assistant",
        "content": "📊 已為你開啟錯題病歷庫與弱點分析儀表板；看完點「⬅️ 返回糾錯對話」即可繼續討論。",
        "goto_report": True,
    }


def render_report_dashboard() -> None:
    """全寬「📊 數甲錯題病歷庫與弱點分析儀表板」（只查詢，不新增紀錄）。"""
    st.button(BACK_TO_TUTOR_LABEL, key="back_to_tutor", on_click=set_view, args=(VIEW_TUTOR,))
    st.header(DASHBOARD_TITLE)
    render_persona_card()

    try:
        report_workflow = get_report_workflow()
        records = report_workflow.db_client.list_records(limit=None, user_id=current_user_id())
    except Exception as e:
        st.error(f"目前無法讀取錯題病歷庫，請稍後再試。（{e}）")
        return

    summary = report_workflow.analytics.summarize(records)
    if summary.total_mistakes == 0:
        st.info(EMPTY_RECOMMENDATION)
        render_custom_generator()  # 沒有錯題紀錄也能自選組合練習
        return

    practice_set = build_practice_set(summary)
    statuses = {status.key: status for status in section_statuses(summary, practice_set)}

    total_col, error_col, unit_col = st.columns(3)
    total_col.metric("累計錯題數", f"{summary.total_mistakes} 題", border=True)
    error_col.metric("頭號盲點", summary.top_error_type or "—", border=True)
    unit_col.metric("重點補強單元", summary.weakest_category or "—", border=True)
    render_status(statuses["metrics"])

    error_chart_col, unit_chart_col = st.columns(2)
    with error_chart_col:
        render_count_chart("4 大錯因分布", "錯因", summary.error_type_counts)
    with unit_chart_col:
        render_count_chart("數甲單元分布", "單元", summary.category_counts)
    render_status(statuses["charts"])

    st.subheader("💡 個人化補強建議")
    render_status(statuses["recommendations"])
    st.markdown(normalize_math_display("\n".join(f"- {rec}" for rec in summary.study_recommendations)))

    if summary.learning_plan is not None:
        render_learning_plan(summary.learning_plan, statuses["learning_plan"])
    if practice_set is not None:
        render_practice_set(practice_set, statuses)
    render_combo_grid(list(summary.category_counts))
    render_custom_generator()

    render_record_history(records)


def render_persona_card() -> None:
    """儀表板最上方：目前學習者的 AI 學習者畫像摘要卡片（學習類型、互動偏好、AI 調整的教學策略）。"""
    user_id = current_user_id()
    try:
        persona: StudentPersona | None = get_persona_engine().get(user_id)
    except Exception as e:  # noqa: BLE001
        persona = None
        logger.warning("讀取人物畫像失敗：%s", e)
    with st.container(border=True):
        st.markdown(f"#### 👤 {user_id} 的 AI 學習者畫像")
        if persona is None or not is_meaningful(persona):
            st.caption(PERSONA_EMPTY_HINT)
        else:
            lines = [
                f"- **學習類型**：{persona.learner_archetype or '資料累積中'}",
                f"- **弱點單元**：{'、'.join(persona.weak_units) or '尚無'}",
                f"- **互動風格偏好**：{persona.preferred_guidance_style or '尚未從對話中觀察到'}",
                f"- **AI 目前調整的教學策略**：{teaching_strategy(persona) or '維持蘇格拉底式提問引導'}",
            ]
            if persona.session_summary.strip():
                lines.append(f"- **📝 上次學習摘要**：{persona.session_summary.strip()}")
            st.markdown(normalize_math_display("\n".join(lines)))
            st.caption(f"畫像已更新 {persona.interaction_count} 次｜最後更新：{persona.updated_at}（UTC）")
        with st.expander(STYLE_TIPS_LABEL):
            st.markdown(STYLE_TIPS_MARKDOWN)


def render_custom_generator() -> None:
    """自選「① 錯因 × ② 單元」即時生成練習題；兩者都選好才能生成。"""
    st.subheader("✨ 自選錯因 × 單元生成練習")
    mode = "由 Claude 依你選的組合即時出題" if get_combo_generator().client is not None else "目前未設定 API Key：使用離線保底題庫"
    st.caption(f"{mode}；生成後會回到對話頁作答，答錯可歸檔到錯題病歷庫。")
    error_col, unit_col = st.columns(2)
    error_choice = error_col.selectbox(
        "① 先選錯因", ERROR_LABELS, index=None, placeholder="選擇錯因", key=GEN_ERROR_KEY
    )
    unit_choice = unit_col.selectbox(
        "② 再選單元", MATH_UNITS, index=None, placeholder="先選錯因後再選單元", key=GEN_UNIT_KEY,
        disabled=error_choice is None,
    )
    st.button(
        GENERATE_LABEL,
        key="generate_dashboard",
        on_click=request_generation,
        args=(error_choice, unit_choice),
        disabled=error_choice is None or unit_choice is None,
    )


def render_status(status: SectionStatus) -> None:
    """子區塊的優化狀態標示：已優化，或待優化（留白小註記）。"""
    badge = OPTIMIZED_BADGE if status.optimized else PENDING_BADGE
    st.caption(f"{badge}｜{status.note}")


def render_learning_plan(plan: LearningPlan, status: SectionStatus) -> None:
    """整體學習建議：優勢與卡點對照，以及不同解題情境下的優先著手順序。"""
    st.subheader("🧭 整體學習建議與優先著手策略")
    render_status(status)
    st.markdown(normalize_math_display(plan.overall))

    strength_col, blocker_col = st.columns(2)
    strengths = "\n".join(f"- {item}" for item in plan.strengths) or "- 目前四大錯因都有紀錄，持續累積後再比較"
    strength_col.markdown(normalize_math_display(f"**💪 相對優勢**\n\n{strengths}"))
    blocker_col.markdown(
        normalize_math_display("**🚧 主要卡點**\n\n" + "\n".join(f"- {item}" for item in plan.blockers))
    )

    steps = "\n".join(
        f"{i}. **{step.situation}**：{step.action}（{step.reason}）" for i, step in enumerate(plan.priorities, 1)
    )
    st.markdown(normalize_math_display(f"**🪜 不同解題情境的優先著手順序**\n\n{steps}"))


def render_practice_set(practice_set: PracticeSet, statuses: dict[str, SectionStatus]) -> None:
    """多題組合相似題練習：每題獨立卡片與優化標示，可單題作答或依序作答整組。"""
    questions = practice_set.questions
    st.subheader(f"🎯 相似題組合練習（{len(questions)} 題）")
    st.caption("依你的錯題資料量組成；選一題開始作答，或依序作答整組。作答會回到糾錯對話頁進行。")
    st.button("▶️ 依序作答整組", key="practice_start_all", on_click=start_practice, args=(practice_set, 0))

    for question in questions:
        with st.container(border=True):
            st.markdown(f"**{question.title}**")
            render_status(statuses[f"practice_{question.number}"])
            st.markdown(normalize_math_display(question.prompt))
            st.markdown(normalize_math_display(f"🧭 **建議切入策略**：{question.strategy}"))
            st.markdown(normalize_math_display(f"💡 **提示**：{question.hint}"))
            if question.kind == "error_unit_combo":
                st.caption(
                    f"作答方式：先選錯因（{'、'.join(question.error_choices)}），"
                    f"再選單元（{'、'.join(question.unit_choices)}），並說明理由。"
                )
            st.button(
                "✏️ 作答這題",
                key=f"practice_start_{question.number}",
                on_click=start_practice,
                args=(practice_set, question.number - 1),
            )
    if "practice_3" in statuses and len(questions) < 3:
        st.markdown("**第 3 題｜錯因 × 單元判斷題**")
        render_status(statuses["practice_3"])


def render_combo_grid(units: list[str]) -> None:
    """「四大錯因 × 單元」排列組合的獨立優化標示：有專屬情境題者已優化，其餘留白待優化。"""
    if not units:
        return
    grid = combo_status_grid(units)
    st.subheader("🧩 錯因 × 單元 優化狀態")
    header = "| 錯因 ＼ 單元 | " + " | ".join(units) + " |"
    divider = "| --- |" + " --- |" * len(units)
    rows = [
        f"| {error} | " + " | ".join(OPTIMIZED_BADGE if grid[error][unit] else "⬜" for unit in units) + " |"
        for error in ERROR_LABELS
    ]
    st.markdown("\n".join([header, divider, *rows]))
    done = sum(cell for row in grid.values() for cell in row.values())
    st.caption(f"{OPTIMIZED_BADGE}：已有專屬判斷情境（{done}/{len(ERROR_LABELS) * len(units)}）｜⬜：待優化，尚無專屬情境")


def render_record_history(records: list[MistakeRecord]) -> None:
    """歷史錯題病歷明細：依數甲單元與錯因類型篩選，展開可看完整題目與草稿。"""
    st.subheader("📚 歷史錯題病歷明細")
    category_col, error_col = st.columns(2)
    category = category_col.selectbox(
        "數甲單元", [ALL_CATEGORIES, *sorted({r.concept_category for r in records})], key="filter_category"
    )
    error_type = error_col.selectbox(
        "錯因類型", [ALL_ERROR_TYPES, *sorted({r.error_type for r in records})], key="filter_error_type"
    )

    filtered = [
        r
        for r in records
        if category in (ALL_CATEGORIES, r.concept_category) and error_type in (ALL_ERROR_TYPES, r.error_type)
    ]
    st.caption(f"共 {len(filtered)} 筆符合條件（由新到舊）")
    for record in filtered:
        label = f"#{record.id}｜{record.concept_category}｜{record.error_type}｜{question_snippet(record.question_text)}"
        with st.expander(label):
            st.markdown(normalize_math_display(f"**題目**：{record.question_text}"))
            if record.draft_latex:
                st.markdown(normalize_math_display(f"**草稿算式**：{record.draft_latex}"))
            st.caption(normalize_math_display(f"建議切入點：{record.strategy_used}｜歸檔時間：{record.created_at}（UTC）"))


def render_count_chart(title: str, label: str, counts: dict[str, int]) -> None:
    """單一系列的類別計數：橫向長條（中文標籤易讀）、依題數由多到少排序、單一顏色。"""
    st.markdown(f"**{title}**")
    st.bar_chart(
        {label: list(counts), "題數": list(counts.values())},
        x=label,
        y="題數",
        horizontal=True,
        sort="-題數",
        height=max(120, 44 * len(counts)),
    )


def run_concept(query: ConceptQuery) -> dict[str, object]:
    """執行 ConceptRAGWorkflow，回傳助理訊息；失敗時改用預設觀念引導。"""
    try:
        with st.spinner("正在整理核心觀念與思考路徑..."):
            result = get_concept_workflow().run(
                query.query_text,
                final_answer=query.final_answer,
                draft_latex=query.draft_latex,
                **persona_kwargs(),
            )
    except Exception as e:
        return {
            "role": "assistant",
            "content": DEFAULT_RESPONSES[WorkflowIntent.CONCEPT_RAG],
            "debug": f"🧠 觀念聯想導引 | ⚠️ 檢索失敗，改用預設引導：{e}",
        }

    set_active_problem(query)
    guard_status = "✅ 通過" if result.guardrail_passed else "⛔ 已攔截劇透"
    return {
        "role": "assistant",
        "content": result.formatted_markdown,
        "debug": f"🧠 觀念聯想導引 | 🛡️ Guardrail：{guard_status}",
    }


def recent_chat_history() -> list[ChatTurn]:
    """目前對話中的使用者／助理訊息（供多輪追問的上下文）。"""
    return [
        ChatTurn(role=msg["role"], content=msg["content"])
        for msg in st.session_state.messages
        if msg["role"] in ("user", "assistant")
    ]


def run_followup(user_text: str, problem: ActiveProblem, correction_note: str | None = None) -> dict[str, object]:
    """蘇格拉底多輪追問：針對目前討論中的題目回應學生想法並給下一步提問。"""
    try:
        with st.spinner("正在思考你的想法..."):
            response = get_socratic_guard().reply_followup(
                question_latex=problem.question_latex,
                draft_latex=problem.draft_latex,
                chat_history=recent_chat_history(),
                student_reply=user_text,
                final_answer=problem.final_answer,
                correction_note=correction_note,
                **persona_kwargs(),
            )
    except Exception as e:
        return {
            "role": "assistant",
            "content": "我想先聽聽你的推導：如果照你的想法往下做，下一步會寫出哪一個式子？",
            "debug": f"💬 蘇格拉底追問 | ⚠️ 回覆失敗，改用預設引導：{e}",
        }

    guard_status = "⛔ 已攔截劇透" if response.contains_spoiler else "✅ 通過"
    return {
        "role": "assistant",
        "content": f"{response.feedback}\n\n❓ **想一想**：{response.next_question}",
        "debug": f"💬 蘇格拉底追問 | 🛡️ Guardrail：{guard_status}",
    }


def run_free_chat(user_text: str, debug: str) -> dict[str, object]:
    """尚無討論中的題目時的一般對話：有 API Key 就交給 LLM 自然引導回覆。

    僅在完全沒有 API Key（離線保底），或所有備援模型皆失敗時，才退回預設打招呼文字。
    """
    fallback: dict[str, object] = {
        "role": "assistant",
        "content": DEFAULT_RESPONSES[WorkflowIntent.GENERAL_CHAT],
        "debug": debug,
    }
    if not has_api_key():
        logger.warning("一般對話未呼叫 LLM：未設定 GEMINI_API_KEY / ANTHROPIC_API_KEY")
        fallback["debug"] = f"{debug} | ⚠️ LLM 暫時無法回覆（原因：no_key），改用預設招呼"
        return fallback
    try:
        with st.spinner("正在思考..."):
            outcome = get_socratic_guard().free_chat(recent_chat_history(), user_text, **persona_kwargs())
    except Exception as e:  # noqa: BLE001 — 防禦性保底，正常情況 free_chat 不會拋出
        logger.warning("free_chat 發生未預期錯誤", exc_info=True)
        fallback["debug"] = f"{debug} | ⚠️ LLM 暫時無法回覆（原因：unexpected: {type(e).__name__}），改用預設招呼"
        return fallback
    if outcome.response is None:
        fallback["debug"] = f"{debug} | ⚠️ LLM 暫時無法回覆（原因：{outcome.failure_reason}），改用預設招呼"
        return fallback
    return {"role": "assistant", "content": outcome.response.reply, "debug": f"{debug} | 💬 LLM 自由對話"}


def correct_problem(problem: ActiveProblem, correction: DraftCorrection) -> ActiveProblem | None:
    """把更正套用到討論中的題目；找不到要改的片段時回傳 None。

    圖片題的題目與草稿是同一段 OCR 文字，一起更新；其餘題目優先改草稿，草稿中找不到才改題目。
    """
    if problem.question_latex == problem.draft_latex:
        corrected = apply_correction(problem.question_latex, correction)
        if corrected is None:
            return None
        return problem.model_copy(update={"question_latex": corrected, "draft_latex": corrected})
    if (draft := apply_correction(problem.draft_latex, correction)) is not None:
        return problem.model_copy(update={"draft_latex": draft})
    if correction.old_text and (question := apply_correction(problem.question_latex, correction)) is not None:
        return problem.model_copy(update={"question_latex": question})
    return None


@dataclass
class CorrectionOutcome:
    """對話訊息的更正判斷結果（僅在本檔內傳遞）。

    使用 dataclass 而非 Pydantic：Streamlit 每次互動都會重新執行 app.py 而重新定義 ActiveProblem 類別，
    session_state 中保存的是上一輪類別的實例，Pydantic 的型別驗證會因此誤判。
    """

    status: str  # "applied"：已套用；"unclear"：是更正但無法確定改哪裡；"none"：不是更正
    corrected: ActiveProblem | None = None
    summary: str = ""


def resolve_correction(user_text: str, target: ActiveProblem) -> CorrectionOutcome:
    """判斷學生訊息是否在更正題目／草稿，並算出更正後的內容。

    1. 規則解析（「把 A 改成 B」「不是 A，是 B」）；
    2. 規則無法套用時，交給 Claude 解讀口語更正（如「我寫的不是 1/6x 的平方，是三次方」）；
    3. 仍無法套用：明確指出辨識有誤者請學生說明（不可拿舊內容繼續診斷），其餘照一般分流。
    """
    if not looks_like_correction(user_text):
        return CorrectionOutcome(status="none")

    rule = parse_correction(user_text)
    if rule is not None and (corrected := correct_problem(target, rule)) is not None:
        if rule.old_text:
            summary = f"已把「${rule.old_text}$」改成「${rule.new_text}$」"
        else:
            summary = f"已把草稿更新為「${rule.new_text}$」"
        return CorrectionOutcome(status="applied", corrected=corrected, summary=summary)

    source = target.draft_latex or target.question_latex
    interpreted = get_correction_interpreter().interpret(user_text, source)
    if interpreted is not None and interpreted.is_correction and interpreted.corrected_text:
        if target.question_latex == target.draft_latex:
            update = {"question_latex": interpreted.corrected_text, "draft_latex": interpreted.corrected_text}
        else:
            update = {"draft_latex": interpreted.corrected_text}
        summary = interpreted.change_summary or "已依你的說明更新草稿"
        exempt = f"{source}\n{user_text}"
        if leaks_final_answer(summary, target.final_answer, exempt):
            summary = "已依你的說明更新草稿"
        return CorrectionOutcome(status="applied", corrected=target.model_copy(update=update), summary=summary)

    if interpreted is not None:
        # Claude 判定是更正但無法確定改哪裡 → 請學生說明；判定不是更正 → 照一般分流
        return CorrectionOutcome(status="unclear" if interpreted.is_correction or rule is not None else "none")
    # 無法使用 Claude：規則已認出更正、或明確指出辨識有誤時，請學生說明
    return CorrectionOutcome(status="unclear" if rule is not None or mentions_recognition_error(user_text) else "none")


def run_correction(
    user_text: str, outcome: CorrectionOutcome, problem: ActiveProblem, ocr_result: OCRResult | None
) -> dict[str, object]:
    """學生在對話中更正算式：更新討論中的題目／草稿，再針對更正後的內容繼續追問。

    若更正的是目前圖片的題目，同步更新側欄辨識結果，讓之後的診斷與歸檔都採用更正後的文字；
    追問時附上更正說明，避免模型沿用先前依舊內容所做的指正。
    """
    if outcome.status != "applied" or outcome.corrected is None:
        return {"role": "assistant", "content": CORRECTION_HELP, "debug": "✏️ 更正未套用｜找不到要修改的片段"}

    corrected = outcome.corrected
    st.session_state.active_problem = corrected
    if ocr_result is not None and problem.question_latex == ocr_result.latex_text:
        st.session_state[CORRECTED_OCR_KEY] = (st.session_state.ocr_image_hash, corrected.question_latex)
        st.session_state[OCR_REFRESH_KEY] = True

    reply = run_followup(user_text, corrected, correction_note=outcome.summary)
    reply["content"] = f"✏️ 收到你的更正：{outcome.summary}。\n\n{reply['content']}"
    reply["debug"] = f"✏️ 已採用學生更正｜{reply['debug']}"
    return reply


def handle_action(action: StudentAction, ocr_result: OCRResult | None, query: ConceptQuery | None = None) -> None:
    """處理學生意圖快捷按鈕與追問按鈕。"""
    st.session_state.messages.append({"role": "user", "content": ACTION_LABELS[action]})

    if action == StudentAction.DIAGNOSE:
        reply, diagnosis = run_diagnosis(
            "🧭 快捷按鈕：直接觸發 DiagnosisWorkflow", ocr_concept_query(ocr_result), ocr_result=ocr_result
        )
        remember_image_diagnosis(diagnosis)
        st.session_state.messages.append(reply)
        if archive_reply := maybe_auto_archive(ocr_result, diagnosis):
            st.session_state.messages.append(archive_reply)
        return
    elif action == StudentAction.REPORT:
        reply = run_archive(ocr_result)
    else:
        # 入口 A（圖片按鈕）：以當前 OCR 結果為題目；入口 B（診斷追問）：使用該次診斷記下的題目
        reply = run_concept(query or ocr_concept_query(ocr_result))

    st.session_state.messages.append(reply)


def handle_test_case(case: DiagnosisTestCase) -> None:
    parts = [f"🧪 **{case.label}**"]
    if case.question:
        parts.append(f"**題目**：{case.question}")
    parts.append(f"**草稿**：{case.draft}")

    concept_query = ConceptQuery(
        query_text=case.question or case.draft,
        final_answer=case.final_answer,
        draft_latex=case.draft,
    )
    reply, _ = run_diagnosis(
        "🧭 測試案例：直接觸發 DiagnosisWorkflow",
        concept_query,
        question_text=case.question,
        draft_text=case.draft,
        final_answer=case.final_answer,
    )
    st.session_state.messages.append({"role": "user", "content": "\n\n".join(parts)})
    st.session_state.messages.append(reply)


def render_history() -> None:
    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            # 顯示前統一淨化：修復 JSON 吃掉的反斜線、包裹裸露算式、行內公式補空格（不改動原始訊息內容）
            st.markdown(normalize_math_display(msg["content"]))
            if msg.get("debug"):
                st.caption(msg["debug"])
            if msg.get("goto_report"):
                st.button(GOTO_REPORT_LABEL, key=f"goto_report_{i}", on_click=set_view, args=(VIEW_REPORT,))
            if followup := msg.get("followup"):
                st.button(
                    ACTION_LABELS[followup],
                    key=f"followup_{i}",
                    on_click=queue_action,
                    args=(followup, msg.get("concept_query")),
                )


def handle_input(user_text: str, ocr_result: OCRResult | None) -> None:
    """對話框輸入的分流。

    - REPORT：切換至錯題病歷庫儀表板。
    - 有討論中的題目時，學生更正算式／步驟：更新題目與草稿後接續追問。
    - 有討論中的題目（active_problem）時，接續性的語句（一般對話，或對已診斷圖片的再次追問）
      進入蘇格拉底多輪追問，不重新診斷。
    - 其餘依意圖進入診斷／觀念聯想／一般對話。
    """
    # 圖片已診斷過後，草稿不再強制把每句話導向診斷，改依文字內容判斷意圖
    image_diagnosed = current_image_diagnosis(ocr_result) is not None
    has_draft = ocr_result.has_handwritten_draft if ocr_result and not image_diagnosed else False
    problem: ActiveProblem | None = st.session_state.active_problem
    # 已有討論中的題目（或正在作答相似題）時，後續路徑不看意圖細分：只有 REPORT（硬規則）與
    # 新草稿圖片（硬規則）會改變去向，其餘一律追問／作答檢核。因此跳過 LLM 意圖分類，省下一次呼叫。
    # 更正流程由 resolve_correction() 獨立判斷，不受影響。
    context_locked = problem is not None or st.session_state.practice_session is not None
    decision: RouterDecision = get_router().route(user_text, has_draft=has_draft, allow_llm=not context_locked)
    # 已有討論中的題目：除了查看報告，一律接續多輪追問（含「這個公式怎麼來的」等觀念類追問），
    # 讓 LLM 依題目與對話歷史展開，不被關鍵字分流搶走上下文。
    # 唯一例外：剛上傳、尚未診斷的新草稿圖片（has_draft）是新題目，仍進入診斷。
    is_followup = (
        problem is not None
        and decision.intent != WorkflowIntent.REPORT
        and not (decision.intent == WorkflowIntent.DIAGNOSIS and has_draft)
    )

    debug = f"🧭 分流：{decision.intent.value}（{decision.confidence:.0%}）— {decision.reason}"
    content = DEFAULT_RESPONSES[decision.intent]

    reply: dict[str, object] = {"role": "assistant", "content": content, "debug": debug}
    archive_reply: dict[str, object] | None = None
    # 有圖片但尚未診斷時，更正對象就是這張圖片的辨識結果（避免以辨識錯誤的內容進入診斷與歸檔）
    correction_target = problem
    if correction_target is None and ocr_result is not None:
        correction_target = ActiveProblem.from_query(ocr_concept_query(ocr_result))
    correction = (
        resolve_correction(user_text, correction_target)
        if correction_target is not None
        and decision.intent != WorkflowIntent.REPORT
        and st.session_state.practice_session is None
        else CorrectionOutcome(status="none")
    )
    if decision.intent == WorkflowIntent.REPORT:
        # 對話框查詢弱點報告：切換至儀表板（只查詢，不新增紀錄）
        reply = open_report_view()
    elif st.session_state.practice_session is not None:
        # 正在作答相似題：文字（與上傳的草稿）一律當作答檢核
        reply, archive_reply = run_practice_check(user_text, ocr_result)
    elif correction.status != "none":
        # 更正優先於診斷：避免拿辨識錯誤的舊內容進入診斷、反過來指正學生
        reply = run_correction(user_text, correction, correction_target, ocr_result)
    elif is_followup:
        reply = run_followup(user_text, problem)
    elif decision.intent == WorkflowIntent.DIAGNOSIS:
        # 有上傳圖片時沿用側欄的 OCR 結果；否則以學生的文字描述作為草稿
        concept_query = (
            ocr_concept_query(ocr_result)
            if ocr_result is not None
            else ConceptQuery(query_text=user_text, draft_latex=user_text)
        )
        reply, diagnosis = run_diagnosis(debug, concept_query, ocr_result=ocr_result, draft_text=user_text)
        if ocr_result is not None:
            remember_image_diagnosis(diagnosis)
            archive_reply = maybe_auto_archive(ocr_result, diagnosis)
    elif decision.intent == WorkflowIntent.CONCEPT_RAG:
        # 對話框直接詢問觀念：以學生的提問作為題目（非草稿）
        reply = run_concept(ConceptQuery(query_text=user_text))
    elif decision.intent == WorkflowIntent.GENERAL_CHAT:
        # 尚無討論中的題目：有 API Key 時由 LLM 針對輸入引導，否則退回預設招呼
        reply = run_free_chat(user_text, debug)

    turn = 0
    if decision.intent != WorkflowIntent.REPORT:
        turn = next_dialogue_turn()
        # 軌道 B：每一輪學生發言都檢查偏好（不論分流到追問、觀念、診斷或一般對話），
        # 例如「講一下公式怎麼來的」會被分到觀念聯想，但同樣帶有引導偏好；結果附在狀態列方便排查
        if status := learn_preferences(user_text, turn):
            append_status(reply, status)

    st.session_state.messages.append({"role": "user", "content": user_text})
    st.session_state.messages.append(reply)
    if archive_reply is not None:
        st.session_state.messages.append(archive_reply)

    # 滾動式學習摘要：每累積滿 3 輪對話濃縮一次（本輪問答已寫入對話紀錄後再濃縮）
    if turn and turn % SUMMARY_TURN_INTERVAL == 0 and (status := refresh_session_summary()):
        append_status(reply, status)


def append_status(reply: dict[str, object], status: str) -> None:
    """把畫像／摘要狀態附在回覆的狀態列（debug caption）之後。"""
    reply["debug"] = f"{reply['debug']}｜{status}" if reply.get("debug") else status


def main() -> None:
    init_session()
    st.title("🧮 MathMind Assistant")
    st.caption("高中數學 AI 家教｜蘇格拉底式引導，不直接給答案")

    # 側欄在兩個視圖都要繪製：file_uploader 若有一輪沒畫出，上傳的圖片就會遺失
    ocr_result = render_sidebar()
    # 病歷庫區塊先佔位、處理完本輪動作後再填入，累計題數才會是歸檔後的最新值
    records_panel = st.sidebar.container()
    test_case = render_test_cases()
    if test_case is not None:
        st.session_state.current_view = VIEW_TUTOR  # 在儀表板點 DEMO 題時回到對話

    if st.session_state.current_view == VIEW_REPORT:
        render_records_panel(records_panel)
        render_report_dashboard()
        return

    if not st.session_state[IDENTITY_CHOSEN_KEY]:
        # 進場「二選一」身分選擇卡（只在糾錯對話視圖顯示；不阻擋對話，未選擇前以 guest 身分使用）
        render_identity_selector()

    user_text = st.chat_input("說說你卡在哪裡，或問一個數學觀念...")

    if st.session_state.pending_generation is not None:
        run_pending_generation()
    elif action := st.session_state.pending_action:
        query = st.session_state.pending_query
        st.session_state.pending_action = None
        st.session_state.pending_query = None
        handle_action(action, ocr_result, query)
    elif test_case is not None:
        handle_test_case(test_case)
    elif user_text:
        handle_input(user_text, ocr_result)

    if st.session_state.current_view == VIEW_REPORT or st.session_state.pop(OCR_REFRESH_KEY, False):
        # 查看報告：重跑以隱藏對話與輸入框；更正圖片題目：重跑讓側欄顯示更正後的辨識結果
        st.rerun()

    render_records_panel(records_panel)
    render_history()

    # 有圖片時浮出意圖快捷按鈕；無圖片時僅使用底部文字對話框
    if ocr_result is not None:
        render_action_buttons()
    # 作答相似題時，在輸入區上方顯示作答標示與操作
    render_practice_banner()


if __name__ == "__main__":
    main()
