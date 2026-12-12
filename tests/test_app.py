import io
from pathlib import Path
from typing import Any

import pytest
import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest

from app import (
    ACTION_LABELS,
    ARCHIVE_PRACTICE_LABEL,
    BACK_TO_TUTOR_LABEL,
    DASHBOARD_TITLE,
    DEFAULT_RESPONSES,
    GOTO_REPORT_LABEL,
    TEST_CASES,
    StudentAction,
    format_ocr_markdown,
    format_ocr_summary,
)
from src.core.intent_router import WorkflowIntent
from src.core.ocr_engine import OCREngine, OCRResult
from src.workflows.concept_rag.workflow import ConceptRAGWorkflow
from src.workflows.diagnosis import socratic_guard
from src.workflows.diagnosis.draft_correction import CorrectionInterpreter, InterpretedCorrection
from src.workflows.diagnosis.math_text import normalize_math_display, space_inline_math
from src.workflows.diagnosis.socratic_guard import FollowupResponse, SocraticGuard, leaks_final_answer
from src.workflows.report.analytics import EMPTY_RECOMMENDATION
from src.workflows.diagnosis.workflow import DiagnosisWorkflow
from src.workflows.report.db_client import MistakeDBClient
from src.workflows.report.workflow import ReportWorkflow

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"
_report_db_path: Path | None = None


@pytest.fixture(autouse=True)
def report_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """每個測試使用獨立的 SQLite 病歷庫，避免寫入正式的 data/mathmind_mistakes.db。"""
    path = tmp_path / "mistakes.db"
    monkeypatch.setitem(globals(), "_report_db_path", path)
    return path


@pytest.fixture
def uploaded_image(monkeypatch: pytest.MonkeyPatch) -> None:
    """AppTest 無法模擬檔案上傳，改以假的 file_uploader 回傳一張小 PNG。"""
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "white").save(buffer, format="PNG")
    fake = io.BytesIO(buffer.getvalue())
    fake.name = "draft.png"
    monkeypatch.setattr(st, "file_uploader", lambda *_args, **_kw: fake)


def start_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["report_db_path"] = str(_report_db_path)
    return at.run()


def markdown_values(at: AppTest) -> list[str]:
    return [m.value for m in at.markdown]


def button_keys(at: AppTest) -> set[str]:
    return {b.key for b in at.button if b.key}  # 「清除對話」按鈕沒有 key


# ---------- 開發者 DEMO 測試區 ----------


@pytest.mark.parametrize("index", range(len(TEST_CASES)))
def test_test_case_button_triggers_diagnosis(index: int) -> None:
    case = TEST_CASES[index]
    at = start_app()

    at.sidebar.button(key=f"test_case_{index}").click().run()

    assert not at.exception
    markdown = markdown_values(at)
    # 顯示前會正規化行內公式（情境 2 的草稿 $...$ 緊貼全形逗號，會補上空格）
    assert any(case.label in m and space_inline_math(case.draft) in m for m in markdown)
    assert any("錯因：" in m and "切入點：" in m for m in markdown)
    assert any("Guardrail" in c.value for c in at.caption)
    assert len(at.chat_input) == 1  # 點擊按鈕後聊天輸入框仍存在


def test_all_test_case_buttons_stay_visible_after_click() -> None:
    at = start_app()
    at.sidebar.button(key="test_case_0").click().run()
    assert {f"test_case_{i}" for i in range(len(TEST_CASES))} <= button_keys(at)


def test_test_cases_are_collapsed_in_dev_expander() -> None:
    at = start_app()
    expander = next(e for e in at.sidebar.expander if e.label == "🛠️ 開發者 DEMO 測試區")
    assert {b.key for b in expander.button} == {f"test_case_{i}" for i in range(len(TEST_CASES))}
    assert not expander.proto.expanded


# ---------- 無圖片：文字對話 ----------


def test_no_image_hides_action_buttons_but_keeps_chat() -> None:
    at = start_app()
    assert not any(k.startswith("action_") for k in button_keys(at))
    assert len(at.chat_input) == 1


def test_text_chat_diagnosis_without_image() -> None:
    at = start_app()
    at.chat_input[0].set_value("我算到一半卡住了").run()

    assert not at.exception
    assert any("錯因：" in m for m in markdown_values(at))
    assert any(k.startswith("followup_") for k in button_keys(at))


# ---------- 上傳圖片：3 大意圖快捷按鈕 ----------


@pytest.mark.usefixtures("uploaded_image")
def test_ocr_runs_once_per_image_across_reruns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Streamlit 每次互動都會重跑腳本；同一張圖片不得重複呼叫 Vision API。"""
    calls: list[bytes] = []
    original = OCREngine.recognize

    def counting_recognize(self: OCREngine, image_bytes: bytes | None) -> OCRResult:
        calls.append(image_bytes)
        return original(self, image_bytes)

    monkeypatch.setattr(OCREngine, "recognize", counting_recognize)

    at = start_app()
    at.button(key="action_concept").click().run()
    at.chat_input[0].set_value("我算到一半卡住了").run()

    assert not at.exception
    assert len(calls) == 1


@pytest.mark.usefixtures("uploaded_image")
def test_ocr_failure_shows_error_without_crashing(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_recognize(self: OCREngine, image_bytes: bytes | None) -> OCRResult:
        raise RuntimeError("API 暫時無法使用")

    monkeypatch.setattr(OCREngine, "recognize", failing_recognize)

    at = start_app()
    assert not at.exception
    assert any("圖片辨識失敗" in e.value for e in at.sidebar.error)
    assert not any(k.startswith("action_") for k in button_keys(at))
    assert len(at.chat_input) == 1


@pytest.mark.usefixtures("uploaded_image")
def test_ocr_expander_shows_mock_mode_without_key() -> None:
    at = start_app()
    assert any(e.label == "🔍 OCR 辨識結果 (Mock)" for e in at.sidebar.expander)


@pytest.mark.usefixtures("uploaded_image")
def test_image_upload_shows_three_action_buttons() -> None:
    at = start_app()
    assert not at.exception
    labels = {b.label for b in at.button if (b.key or "").startswith("action_")}
    assert labels == {ACTION_LABELS[a] for a in (StudentAction.DIAGNOSE, StudentAction.CONCEPT, StudentAction.REPORT)}


@pytest.mark.usefixtures("uploaded_image")
def test_diagnose_button_renders_guidance_with_followup() -> None:
    at = start_app()
    at.button(key="action_diagnose").click().run()

    assert not at.exception
    markdown = markdown_values(at)
    assert ACTION_LABELS[StudentAction.DIAGNOSE] in markdown
    guidance = next(m for m in markdown if "錯因：" in m)
    for section in ("切入點：", "點撥", "思考方向", "想一想"):
        assert section in guidance

    followup = next(b for b in at.button if (b.key or "").startswith("followup_"))
    assert followup.label == ACTION_LABELS[StudentAction.CONCEPT_FOLLOWUP]

    # 點擊追問按鈕 → 針對同一張圖片展開觀念聯想（Mock OCR 為拋物線題）
    followup.click().run()
    assert not at.exception
    assert_concept_reply(at, "二次曲線：拋物線定義與標準式")


# ---------- 錯題歸檔與弱點報告 ----------


@pytest.fixture
def diagnosis_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """記錄 DiagnosisWorkflow.run 的呼叫（仍執行原本邏輯）。"""
    calls: list[dict[str, Any]] = []
    original = DiagnosisWorkflow.run

    def spy(self: DiagnosisWorkflow, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return original(self, **kwargs)

    monkeypatch.setattr(DiagnosisWorkflow, "run", spy)
    return calls


def seed_records(db_path: Path, count: int) -> None:
    workflow = ReportWorkflow(db_path=str(db_path))
    for _ in range(count):
        workflow.archive_and_report("求拋物線的焦點", "calculation_error", "definition_driven")


def all_text(at: AppTest) -> str:
    return "\n".join([*markdown_values(at), *(c.value for c in at.caption)])


def bar_charts(at: AppTest) -> list[Any]:
    return at.main.get("vega_lite_chart")  # st.bar_chart 在 AppTest 中的元素類型


def in_report_view(at: AppTest) -> bool:
    return any(h.value == DASHBOARD_TITLE for h in at.main.header)


def assert_dashboard(at: AppTest, total: int) -> None:
    assert in_report_view(at)
    assert len(at.chat_input) == 0  # 儀表板隱藏對話與輸入框
    assert len(at.main.chat_message) == 0
    assert at.main.button(key="back_to_tutor").label == BACK_TO_TUTOR_LABEL
    metrics = {m.label: m.value for m in at.main.metric}
    assert metrics["累計錯題數"] == f"{total} 題"
    assert len(bar_charts(at)) == 2


@pytest.mark.usefixtures("uploaded_image")
def test_report_button_archives_to_sqlite(report_db: Path, diagnosis_calls: list[dict[str, Any]]) -> None:
    """尚未診斷就直接按 📊：先在背景診斷，再寫入 SQLite，於對話中顯示精簡收據。"""
    at = start_app()
    at.button(key="action_report").click().run()

    assert not at.exception
    assert MistakeDBClient(report_db).count_records() == 1
    assert len(diagnosis_calls) == 1
    assert diagnosis_calls[0]["ocr_result"] == OCREngine._mock_result()

    receipt = last_assistant_text(at)
    assert receipt.startswith("### ✅ 錯題已成功歸檔至數甲病歷庫")
    assert "**所屬單元**：`二次曲線`" in receipt
    assert "#### 1." not in receipt  # 精簡收據，完整分析在儀表板
    assert "預留入口" not in all_text(at)
    assert at.main.caption[-1].value == "📊 錯題已歸檔至病歷庫 | 🗄️ 累計 1 題"
    assert len(bar_charts(at)) == 0
    assert at.sidebar.metric[0].value == "1 題"  # 側欄累計題數即時更新

    # 收據下方的按鈕 → 前往儀表板
    goto = next(b for b in at.main.button if (b.key or "").startswith("goto_report_"))
    assert goto.label == GOTO_REPORT_LABEL
    goto.click().run()

    assert not at.exception
    assert_dashboard(at, total=1)
    metrics = {m.label: m.value for m in at.main.metric}
    assert metrics == {"累計錯題數": "1 題", "頭號盲點": "計算錯誤", "重點補強單元": "二次曲線"}


@pytest.mark.usefixtures("uploaded_image")
def test_report_button_reuses_existing_diagnosis(report_db: Path, diagnosis_calls: list[dict[str, Any]]) -> None:
    at = start_app()
    at.button(key="action_diagnose").click().run()
    at.button(key="action_report").click().run()

    assert not at.exception
    assert len(diagnosis_calls) == 1  # 歸檔沿用按鈕 1 的診斷結果，不重新診斷
    assert MistakeDBClient(report_db).count_records() == 1


@pytest.mark.usefixtures("uploaded_image")
def test_report_button_twice_does_not_duplicate(report_db: Path) -> None:
    at = start_app()
    at.button(key="action_report").click().run()
    at.button(key="action_report").click().run()

    assert not at.exception
    assert MistakeDBClient(report_db).count_records() == 1
    assert at.main.caption[-1].value == "📊 此題已歸檔過，未重複寫入 | 🗄️ 累計 1 題"


@pytest.mark.usefixtures("uploaded_image")
def test_archive_failure_does_not_write(report_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = ReportWorkflow.archive_diagnosis
    broken = {"value": True}

    def flaky_archive(self: ReportWorkflow, *args: Any, **kwargs: Any) -> Any:
        if broken["value"]:
            raise RuntimeError("磁碟已滿")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ReportWorkflow, "archive_diagnosis", flaky_archive)
    at = start_app()
    at.button(key="action_report").click().run()

    assert not at.exception
    assert MistakeDBClient(report_db).count_records() == 0
    assert "磁碟已滿" in at.main.caption[-1].value

    # 失敗不會被記為「已歸檔」，恢復後再按一次即可寫入
    broken["value"] = False
    at.button(key="action_report").click().run()
    assert MistakeDBClient(report_db).count_records() == 1
    assert at.main.caption[-1].value == "📊 錯題已歸檔至病歷庫 | 🗄️ 累計 1 題"


# ---------- OCR 辨識結果排版顯示 ----------


def png_bytes(color: str) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def switchable_image(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    """可在測試中途更換上傳圖片的假 file_uploader。"""
    holder = {"bytes": png_bytes("white")}

    def uploader(*_args: Any, **_kw: Any) -> io.BytesIO:
        fake = io.BytesIO(holder["bytes"])
        fake.name = "draft.png"
        return fake

    monkeypatch.setattr(st, "file_uploader", uploader)
    return holder


def ocr_panel(at: AppTest) -> Any:
    return next(e for e in at.sidebar.expander if e.label.startswith("🔍 OCR 辨識結果"))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "題目：已知 $(y-1)^2 = 4(x-2)$\n學生草稿：$4x = y^2 - 2y + 9$",
            "**題目：**已知 $(y-1)^2 = 4(x-2)$\n\n**學生草稿：**$4x = y^2 - 2y + 9$",
        ),
        ("$x^2 = 4$\n\n\n  $x = \\pm 2$  ", "$x^2 = 4$\n\n$x = \\pm 2$"),  # 去除空行與前後空白
        ("草稿： $y = 2x$", "**草稿：**$y = 2x$"),
        ("只有一行的算式 $a+b$", "只有一行的算式 $a+b$"),
        ("", ""),
    ],
)
def test_format_ocr_markdown(text: str, expected: str) -> None:
    assert format_ocr_markdown(text) == expected


@pytest.mark.parametrize(
    ("has_draft", "confidence", "expected"),
    [(True, 0.85, "含手寫草稿：是｜信心：85%"), (False, 0.5, "含手寫草稿：否｜信心：50%")],
)
def test_format_ocr_summary(has_draft: bool, confidence: float, expected: str) -> None:
    result = OCRResult(latex_text="x", has_handwritten_draft=has_draft, confidence=confidence)
    assert format_ocr_summary(result) == expected


@pytest.mark.usefixtures("uploaded_image")
def test_sidebar_shows_ocr_result_line_by_line_with_summary() -> None:
    at = start_app()
    panel = ocr_panel(at)

    assert panel.proto.expanded  # 預設展開，上傳後直接看到排版結果
    assert [m.value for m in panel.markdown] == [normalize_math_display(format_ocr_markdown(MOCK_OCR))]
    assert "**題目：**" in panel.markdown[0].value
    assert "\n\n**學生草稿：**" in panel.markdown[0].value  # 題目與草稿分行，不擠在一起
    assert [c.value for c in panel.caption] == ["含手寫草稿：是｜信心：85%"]


@pytest.mark.usefixtures("uploaded_image")
def test_sidebar_has_no_edit_box_or_preview() -> None:
    """已移除「✏️ 核對／微調辨識結果」輸入框與「👀 即時算式預覽」。"""
    at = start_app()
    assert len(at.sidebar.text_area) == 0
    assert all("即時算式預覽" not in c.value for c in at.sidebar.caption)
    assert all(not t.value for t in at.sidebar.text)


# ---------- 對話中更正算式／步驟 ----------

MOCK_OCR = OCREngine._mock_result().latex_text


def test_correction_updates_demo_draft_and_followup(followup_calls: list[dict[str, Any]]) -> None:
    at = start_app()
    at.sidebar.button(key="test_case_0").click().run()  # 草稿 $4x = y^2 - 2y + 9$
    at.chat_input[0].set_value("我寫錯了，把 4x = y^2 - 2y + 9 改成 4x = y^2 - 2y + 7").run()

    assert not at.exception
    problem = at.session_state["active_problem"]
    assert problem.draft_latex == "$4x = y^2 - 2y + 7$"
    assert problem.question_latex == TEST_CASES[0].question  # 題目不受影響
    assert followup_calls[-1]["draft_latex"] == "$4x = y^2 - 2y + 7$"
    assert at.main.caption[-1].value.startswith("✏️ 已採用學生更正｜💬 蘇格拉底追問")
    assert last_assistant_text(at).startswith("✏️ 收到你的更正")

    # 後續追問沿用更正後的草稿
    at.chat_input[0].set_value(FOLLOWUP_TEXT).run()
    assert followup_calls[-1]["draft_latex"] == "$4x = y^2 - 2y + 7$"


def test_correction_without_old_part_replaces_single_formula_draft() -> None:
    at = start_app()
    at.sidebar.button(key="test_case_0").click().run()
    at.chat_input[0].set_value("更正：4x = y^2 - 2y + 7").run()

    assert at.session_state["active_problem"].draft_latex == "$4x = y^2 - 2y + 7$"


def test_unlocatable_correction_asks_for_clarification() -> None:
    at = start_app()
    at.sidebar.button(key="test_case_1").click().run()  # 多段算式的草稿
    before = at.session_state["active_problem"]
    at.chat_input[0].set_value("我寫錯了，應該是 $x = 3$").run()

    assert not at.exception
    assert at.session_state["active_problem"] == before  # 不猜測、不修改
    assert "把 A 改成 B" in last_assistant_text(at)
    assert at.main.caption[-1].value == "✏️ 更正未套用｜找不到要修改的片段"


def test_question_is_not_treated_as_correction(followup_calls: list[dict[str, Any]]) -> None:
    at = start_app()
    at.sidebar.button(key="test_case_0").click().run()
    before = at.session_state["active_problem"]
    at.chat_input[0].set_value("答案應該是 (3, 1) 嗎？").run()

    assert at.session_state["active_problem"] == before
    assert at.main.caption[-1].value.startswith("💬 蘇格拉底追問")


def test_correction_without_active_problem_uses_normal_routing() -> None:
    at = start_app()
    at.chat_input[0].set_value("把 x = 2 改成 x = 3").run()

    assert not at.exception
    assert at.session_state["active_problem"] is None
    assert last_assistant_text(at) == DEFAULT_RESPONSES[WorkflowIntent.GENERAL_CHAT]


@pytest.mark.usefixtures("uploaded_image")
def test_image_correction_updates_ocr_and_archive(
    report_db: Path, diagnosis_calls: list[dict[str, Any]]
) -> None:
    """圖片辨識錯誤：在對話中更正後，側欄辨識結果、後續診斷與歸檔都採用更正後的內容。"""
    at = start_app()
    at.button(key="action_diagnose").click().run()
    at.chat_input[0].set_value("辨識錯了，把 4x - 8 改成 4x - 7").run()

    assert not at.exception
    corrected = MOCK_OCR.replace("4x - 8", "4x - 7")
    panel = ocr_panel(at)
    assert [m.value for m in panel.markdown] == [normalize_math_display(format_ocr_markdown(corrected))]  # 側欄改顯示更正後內容
    assert "✏️ 已套用你在對話中的更正" in [c.value for c in panel.caption]
    assert at.session_state["active_problem"].question_latex == corrected

    at.button(key="action_report").click().run()

    record = MistakeDBClient(report_db).list_records()[0]
    assert record.question_text == corrected
    assert "4x - 8" not in record.question_text  # 原本辨識錯誤的內容不寫入病歷庫
    assert len(diagnosis_calls) == 2  # 更正後以新內容重新診斷，不沿用舊診斷
    assert diagnosis_calls[1]["ocr_result"].latex_text == corrected


def test_image_correction_does_not_carry_over_to_new_image(switchable_image: dict[str, bytes]) -> None:
    """更正只屬於當時那張圖片；換新圖片時顯示新的辨識結果（即使 Mock 辨識文字相同）。"""
    at = start_app()
    at.chat_input[0].set_value("辨識錯了，把 4x - 8 改成 4x - 7").run()
    assert "4x - 7" in ocr_panel(at).markdown[0].value

    switchable_image["bytes"] = png_bytes("black")
    at.run()

    assert ocr_panel(at).markdown[0].value == normalize_math_display(format_ocr_markdown(MOCK_OCR))
    assert "✏️ 已套用你在對話中的更正" not in [c.value for c in ocr_panel(at).caption]


@pytest.mark.usefixtures("uploaded_image")
def test_image_correction_then_chat_rediagnoses_with_corrected_text(diagnosis_calls: list[dict[str, Any]]) -> None:
    at = start_app()
    at.button(key="action_diagnose").click().run()
    at.chat_input[0].set_value("不是 4x - 8，是 4x - 7").run()
    at.chat_input[0].set_value("我卡住了").run()

    assert not at.exception
    assert diagnosis_calls[-1]["ocr_result"].latex_text == MOCK_OCR.replace("4x - 8", "4x - 7")


@pytest.mark.usefixtures("uploaded_image")
def test_image_correction_before_diagnosis_with_auto_archive(
    report_db: Path, diagnosis_calls: list[dict[str, Any]]
) -> None:
    """上傳後尚未診斷就先更正：更正不會被當成診斷請求，之後診斷與自動歸檔都採用更正後內容。"""
    at = start_app()
    at.checkbox(key="auto_archive_checkbox").check().run()
    at.chat_input[0].set_value("辨識錯了，把 4x - 8 改成 4x - 7").run()

    assert not at.exception
    assert diagnosis_calls == []  # 更正本身不觸發以錯誤內容進行的診斷
    assert MistakeDBClient(report_db).count_records() == 0

    at.button(key="action_diagnose").click().run()

    corrected = MOCK_OCR.replace("4x - 8", "4x - 7")
    assert diagnosis_calls[0]["ocr_result"].latex_text == corrected
    records = MistakeDBClient(report_db).list_records()
    assert [r.question_text for r in records] == [corrected]


# ---------- 口語更正 OCR 辨識錯誤（附圖情境） ----------

SCREENSHOT_MESSAGE = "我那個其實寫的不是1/6x的平方 是三次方 識別有錯哦 話說我這樣這題是對的吧"
CALC_OCR = OCRResult(
    latex_text=(
        "題目：計算 $\\int_0^1 \\int_{x^2}^{x} (2x + y)\\,dy\\,dx$\n"
        "學生草稿：$\\frac{2}{3}x^3 + \\frac{1}{6}x^2 - \\frac{1}{2}x^4 - \\frac{1}{10}x^5$"
    ),
    has_handwritten_draft=True,
    confidence=0.8,
)
WRONG_TERM = r"\frac{1}{6}x^2"
RIGHT_TERM = r"\frac{1}{6}x^3"
CALC_CORRECTED = CALC_OCR.latex_text.replace(WRONG_TERM, RIGHT_TERM)
CHANGE_SUMMARY = rf"把 ${WRONG_TERM}$ 改為 ${RIGHT_TERM}$"


@pytest.fixture
def calc_image(uploaded_image: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Mock OCR 改為附圖中的二重積分草稿，其中 1/6 x³ 被誤辨識為 1/6 x²。"""
    monkeypatch.setattr(OCREngine, "_mock_result", staticmethod(lambda: CALC_OCR))


@pytest.fixture
def claude_interprets(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """模擬有 API Key 時 Claude 正確解讀口語更正；記錄 (學生訊息, 轉錄內容)。"""
    calls: list[tuple[str, str]] = []

    def interpret(self: CorrectionInterpreter, message: str, transcription: str) -> InterpretedCorrection:
        calls.append((message, transcription))
        if WRONG_TERM not in transcription:
            return InterpretedCorrection(is_correction=False)
        return InterpretedCorrection(
            is_correction=True,
            corrected_text=transcription.replace(WRONG_TERM, RIGHT_TERM),
            change_summary=CHANGE_SUMMARY,
        )

    monkeypatch.setattr(CorrectionInterpreter, "interpret", interpret)
    return calls


@pytest.mark.usefixtures("calc_image")
def test_colloquial_correction_after_diagnosis_uses_corrected_draft(
    report_db: Path,
    claude_interprets: list[tuple[str, str]],
    diagnosis_calls: list[dict[str, Any]],
    followup_calls: list[dict[str, Any]],
) -> None:
    """附圖情境：診斷後學生口語更正辨識錯誤 → 不再以舊內容診斷，追問與歸檔都採用更正後內容。"""
    at = start_app()
    at.button(key="action_diagnose").click().run()
    assert diagnosis_calls[0]["ocr_result"].latex_text == CALC_OCR.latex_text

    at.chat_input[0].set_value(SCREENSHOT_MESSAGE).run()

    assert not at.exception
    assert claude_interprets == [(SCREENSHOT_MESSAGE, CALC_OCR.latex_text)]
    assert len(diagnosis_calls) == 1  # 更正不會觸發以舊辨識內容進行的診斷
    reply = last_assistant_text(at)
    assert reply.startswith(f"✏️ 收到你的更正：{CHANGE_SUMMARY}")
    assert at.main.caption[-1].value.startswith("✏️ 已採用學生更正｜💬 蘇格拉底追問")

    # 追問以更正後的草稿為準，並附上更正說明
    followup = followup_calls[-1]
    assert followup["draft_latex"] == CALC_CORRECTED
    assert WRONG_TERM not in followup["draft_latex"]
    assert followup["correction_note"] == CHANGE_SUMMARY

    # 側欄顯示更正後內容
    assert ocr_panel(at).markdown[0].value == normalize_math_display(format_ocr_markdown(CALC_CORRECTED))

    # 歸檔以更正後內容重新診斷並寫入，不含原本辨識錯的項
    at.button(key="action_report").click().run()
    assert diagnosis_calls[-1]["ocr_result"].latex_text == CALC_CORRECTED
    record = MistakeDBClient(report_db).list_records()[0]
    assert record.question_text == CALC_CORRECTED
    assert WRONG_TERM not in record.question_text


@pytest.mark.usefixtures("calc_image", "claude_interprets")
def test_colloquial_correction_before_diagnosis(diagnosis_calls: list[dict[str, Any]]) -> None:
    """上傳後直接口語更正（附圖的第一則訊息）：不以舊內容診斷；之後的診斷採用更正後內容。"""
    at = start_app()
    at.chat_input[0].set_value(SCREENSHOT_MESSAGE).run()

    assert not at.exception
    assert diagnosis_calls == []
    assert at.session_state["active_problem"].draft_latex == CALC_CORRECTED

    at.chat_input[0].set_value("我卡住了").run()
    assert diagnosis_calls[0]["ocr_result"].latex_text == CALC_CORRECTED


@pytest.mark.usefixtures("calc_image")
def test_colloquial_correction_without_key_asks_instead_of_diagnosing(
    diagnosis_calls: list[dict[str, Any]],
) -> None:
    """無 API Key 無法解讀口語更正：請學生說明，不可拿辨識錯的舊內容去診斷並指正學生。"""
    at = start_app()
    at.button(key="action_diagnose").click().run()
    at.chat_input[0].set_value(SCREENSHOT_MESSAGE).run()

    assert not at.exception
    assert len(diagnosis_calls) == 1
    assert "把 A 改成 B" in last_assistant_text(at)
    assert at.main.caption[-1].value == "✏️ 更正未套用｜找不到要修改的片段"
    assert ocr_panel(at).markdown[0].value == normalize_math_display(format_ocr_markdown(CALC_OCR.latex_text))


@pytest.mark.usefixtures("calc_image")
def test_claude_unsure_where_to_correct_asks_for_clarification(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        CorrectionInterpreter, "interpret", lambda self, message, transcription: InterpretedCorrection(is_correction=True)
    )
    at = start_app()
    at.button(key="action_diagnose").click().run()
    at.chat_input[0].set_value("識別有錯，跟我寫的不一樣").run()

    assert "把 A 改成 B" in last_assistant_text(at)
    assert at.session_state["active_problem"].draft_latex == CALC_OCR.latex_text


@pytest.mark.usefixtures("calc_image", "claude_interprets")
def test_non_correction_with_bu_shi_routes_normally(followup_calls: list[dict[str, Any]]) -> None:
    """含「不是」但不是更正（Claude 判定）：照一般多輪追問處理，草稿不變。"""
    at = start_app()
    at.button(key="action_diagnose").click().run()
    at.session_state["active_problem"] = at.session_state["active_problem"].model_copy(
        update={"question_latex": "q", "draft_latex": "d"}
    )
    at.chat_input[0].set_value("我不是很懂，是要先微分嗎").run()

    assert at.main.caption[-1].value.startswith("💬 蘇格拉底追問")
    assert followup_calls[-1]["correction_note"] is None


def test_correction_summary_never_leaks_final_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Claude 的更正摘要若含學生未說出的最終解答，改用通用摘要。"""
    monkeypatch.setattr(
        CorrectionInterpreter,
        "interpret",
        lambda self, message, transcription: InterpretedCorrection(
            is_correction=True, corrected_text="$4x = y^2 - 2y + 7$", change_summary="改完後焦點就是 (3, 1)"
        ),
    )
    at = start_app()
    at.sidebar.button(key="test_case_0").click().run()  # final_answer = (3, 1)
    at.chat_input[0].set_value("那個 9 其實寫的是 7 喔").run()

    assert not at.exception
    assert last_assistant_text(at).startswith("✏️ 收到你的更正：已依你的說明更新草稿")
    assert "(3, 1)" not in last_assistant_text(at)
    assert at.session_state["active_problem"].draft_latex == "$4x = y^2 - 2y + 7$"


# ---------- 診斷完成後自動歸檔 ----------

AUTO_ARCHIVE_CAPTION = "🤖 自動歸檔｜📊 錯題已歸檔至病歷庫 | 🗄️ 累計 1 題"


def enable_auto_archive(at: AppTest) -> None:
    at.checkbox(key="auto_archive_checkbox").check().run()
    assert at.session_state["auto_archive_enabled"] is True


@pytest.mark.usefixtures("uploaded_image")
def test_auto_archive_checkbox_defaults_off(report_db: Path) -> None:
    at = start_app()
    checkbox = at.checkbox(key="auto_archive_checkbox")
    assert checkbox.label == "診斷完成後自動歸檔"
    assert checkbox.value is False

    at.button(key="action_diagnose").click().run()
    assert MistakeDBClient(report_db).count_records() == 0  # 預設只有手動歸檔
    assert not at.main.caption[-1].value.startswith("🤖")


@pytest.mark.usefixtures("uploaded_image")
def test_auto_archive_after_diagnose_button(report_db: Path, diagnosis_calls: list[dict[str, Any]]) -> None:
    at = start_app()
    enable_auto_archive(at)
    at.button(key="action_diagnose").click().run()

    assert not at.exception
    assert MistakeDBClient(report_db).count_records() == 1
    assert len(diagnosis_calls) == 1  # 歸檔沿用剛完成的診斷
    # 診斷回覆在前、自動歸檔收據在後
    replies = [m.markdown[0].value for m in at.main.chat_message if m.name == "assistant"]
    assert "錯因：" in replies[-2]
    assert replies[-1].startswith("### ✅ 錯題已成功歸檔至數甲病歷庫")
    assert at.main.caption[-1].value == AUTO_ARCHIVE_CAPTION


@pytest.mark.usefixtures("uploaded_image")
def test_auto_archive_only_once_per_image(report_db: Path) -> None:
    at = start_app()
    enable_auto_archive(at)
    at.button(key="action_diagnose").click().run()
    at.button(key="action_diagnose").click().run()  # 再診斷一次同一張圖片
    at.button(key="action_report").click().run()  # 再手動按歸檔

    assert MistakeDBClient(report_db).count_records() == 1
    assert at.main.caption[-1].value == "📊 此題已歸檔過，未重複寫入 | 🗄️ 累計 1 題"
    # 已歸檔後再次診斷不會產生自動歸檔訊息
    assert sum(c.value.startswith("🤖 自動歸檔") for c in at.main.caption) == 1


@pytest.mark.usefixtures("uploaded_image")
def test_auto_archive_skipped_when_already_archived_manually(report_db: Path) -> None:
    at = start_app()
    at.button(key="action_report").click().run()  # 先手動歸檔（背景診斷）
    enable_auto_archive(at)
    at.button(key="action_diagnose").click().run()

    assert MistakeDBClient(report_db).count_records() == 1
    assert not at.main.caption[-1].value.startswith("🤖")


@pytest.mark.usefixtures("uploaded_image")
def test_auto_archive_after_chat_diagnosis(report_db: Path) -> None:
    """有圖片時在對話框描述卡關，觸發診斷後同樣自動歸檔。"""
    at = start_app()
    enable_auto_archive(at)
    at.chat_input[0].set_value("我卡住了").run()

    assert MistakeDBClient(report_db).count_records() == 1
    assert at.main.caption[-1].value == AUTO_ARCHIVE_CAPTION


@pytest.mark.usefixtures("uploaded_image")
def test_auto_archive_failure_not_marked_and_retry_works(report_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = ReportWorkflow.archive_diagnosis
    broken = {"value": True}

    def flaky_archive(self: ReportWorkflow, *args: Any, **kwargs: Any) -> Any:
        if broken["value"]:
            raise RuntimeError("database is locked")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ReportWorkflow, "archive_diagnosis", flaky_archive)
    at = start_app()
    enable_auto_archive(at)
    at.button(key="action_diagnose").click().run()

    assert not at.exception
    assert MistakeDBClient(report_db).count_records() == 0
    assert at.main.caption[-1].value == "🤖 自動歸檔｜📊 錯題歸檔 | ⚠️ 歸檔失敗：database is locked"
    assert at.session_state["archived_image_hashes"] == set()

    # 失敗未被標記為已歸檔：恢復後再次診斷會重新嘗試自動歸檔
    broken["value"] = False
    at.button(key="action_diagnose").click().run()
    assert MistakeDBClient(report_db).count_records() == 1
    assert at.main.caption[-1].value == AUTO_ARCHIVE_CAPTION


@pytest.mark.usefixtures("uploaded_image")
def test_auto_archive_preference_survives_dashboard_visit(report_db: Path) -> None:
    at = start_app()
    enable_auto_archive(at)
    at.sidebar.button(key="view_report").click().run()
    at.main.button(key="back_to_tutor").click().run()

    assert at.checkbox(key="auto_archive_checkbox").value is True
    at.button(key="action_diagnose").click().run()
    assert MistakeDBClient(report_db).count_records() == 1


def test_auto_archive_ignores_demo_cases(report_db: Path) -> None:
    """DEMO 題沒有圖片，不會自動歸檔。"""
    at = start_app()
    at.session_state["auto_archive_enabled"] = True
    at.sidebar.button(key="test_case_0").click().run()

    assert not at.exception
    assert MistakeDBClient(report_db).count_records() == 0


@pytest.mark.parametrize("query", ["查看錯題報告", "弱點分析", "查看病歷庫"])
def test_chat_report_query_switches_to_dashboard(report_db: Path, query: str) -> None:
    seed_records(report_db, 2)
    at = start_app()
    at.chat_input[0].set_value(query).run()

    assert not at.exception
    assert_dashboard(at, total=2)
    assert "✅ 錯題已成功歸檔" not in all_text(at)
    assert MistakeDBClient(report_db).count_records() == 2  # 只查詢，不新增

    # 返回後，對話中留有這次查詢與開啟儀表板的紀錄
    at.main.button(key="back_to_tutor").click().run()
    assert query in markdown_values(at)
    assert "已為你開啟錯題病歷庫" in last_assistant_text(at)


def test_sidebar_view_report_button_opens_dashboard(report_db: Path) -> None:
    seed_records(report_db, 3)
    at = start_app()

    assert at.sidebar.subheader[0].value == "📚 我的錯題病歷庫"
    assert at.sidebar.metric[0].value == "3 題"

    at.sidebar.button(key="view_report").click().run()

    assert not at.exception
    assert_dashboard(at, total=3)
    assert at.sidebar.button(key="view_report").disabled  # 已在儀表板
    assert MistakeDBClient(report_db).count_records() == 3


def test_empty_dashboard_has_no_charts() -> None:
    at = start_app()
    at.chat_input[0].set_value("查看報告").run()

    assert not at.exception
    assert in_report_view(at)
    assert EMPTY_RECOMMENDATION in at.main.info[0].value
    assert len(at.main.metric) == 0
    assert len(bar_charts(at)) == 0


def test_dashboard_recommendations_and_layout(report_db: Path) -> None:
    seed_records(report_db, 2)
    at = start_app()
    at.sidebar.button(key="view_report").click().run()

    assert "💡 個人化補強建議" in [s.value for s in at.main.subheader]
    assert any("頭號盲點（計算錯誤，累計 2 次）" in m for m in markdown_values(at))
    # 兩張長條圖左右並排於同一列
    chart_row = next(block for block in at.main.columns if block.get("vega_lite_chart"))
    assert len(chart_row.get("vega_lite_chart")) == 1


# ---------- 整體學習建議、相似題組合與優化標示 ----------


def open_dashboard_with(report_db: Path, rows: list[tuple[str, str, str]]) -> AppTest:
    """rows：(題目, 錯因 Enum 值, 切入點 Enum 值)，依歸檔先後順序。"""
    workflow = ReportWorkflow(db_path=str(report_db))
    for question, error, strategy in rows:
        workflow.archive_and_report(question, error, strategy)
    at = start_app()
    at.sidebar.button(key="view_report").click().run()
    return at


THREE_PARABOLA = [("求拋物線的焦點", "calculation_error", "definition_driven")] * 3


def subheaders(at: AppTest) -> list[str]:
    return [s.value for s in at.main.subheader]


def badges(at: AppTest) -> list[str]:
    """各子區塊的優化標示（格式「✅ 已優化｜說明」；不含排列組合表格的圖例）。"""
    return [c.value for c in at.main.caption if c.value.startswith(("✅ 已優化｜", "⬜ 待優化｜"))]


def last_reply_caption(at: AppTest) -> str:
    return at.main.chat_message[-1].caption[0].value


def test_dashboard_shows_plan_practice_and_combo_grid(report_db: Path) -> None:
    at = open_dashboard_with(report_db, THREE_PARABOLA)

    assert not at.exception
    assert subheaders(at)[:4] == [
        "💡 個人化補強建議",
        "🧭 整體學習建議與優先著手策略",
        "🎯 相似題組合練習（3 題）",
        "🧩 錯因 × 單元 優化狀態",
    ]
    md = "\n".join(markdown_values(at))
    assert "**💪 相對優勢**" in md and "**🚧 主要卡點**" in md
    assert "1. **動筆計算與化簡時**" in md
    for title in ("第 1 題｜最高頻錯因陷阱題（計算錯誤）", "第 2 題｜最弱單元變形題（二次曲線）", "第 3 題｜錯因 × 單元判斷題"):
        assert f"**{title}**" in md
    assert {"practice_start_all", "practice_start_1", "practice_start_2", "practice_start_3"} <= button_keys(at)
    # 錯因 × 單元表格：計算錯誤 × 二次曲線 已優化，繞遠路 × 二次曲線 待優化留白
    assert "| 計算錯誤 | ✅ 已優化 |" in md
    assert "| 繞遠路 | ⬜ |" in md


def test_dashboard_status_badges_per_section(report_db: Path) -> None:
    at = open_dashboard_with(report_db, THREE_PARABOLA)
    # 指標卡、分布圖、補強建議、整體建議、3 題相似題：各自獨立標示
    assert len(badges(at)) == 7
    assert all(b.startswith("✅ 已優化") for b in badges(at))


def test_small_sample_has_two_questions_and_pending_marks(report_db: Path) -> None:
    at = open_dashboard_with(report_db, THREE_PARABOLA[:2])

    assert "🎯 相似題組合練習（2 題）" in subheaders(at)
    assert "practice_start_3" not in button_keys(at)
    pending = [b for b in badges(at) if b.startswith("⬜ 待優化")]
    assert any("建議僅供參考" in b for b in pending)  # 整體建議資料不足
    assert any("後開放" in b for b in pending)  # 第 3 題尚未開放


def test_dashboard_never_shows_practice_answers(report_db: Path) -> None:
    from src.workflows.report.practice import TRAP_BY_COMBO, UNIT_VARIANTS

    at = open_dashboard_with(report_db, THREE_PARABOLA)
    shown = "\n".join([*markdown_values(at), *(c.value for c in at.main.caption)])
    for template in (TRAP_BY_COMBO[("計算錯誤", "二次曲線")], UNIT_VARIANTS["二次曲線"]):
        assert not leaks_final_answer(shown, template.final_answer)


# ---------- 相似題作答（回到對話頁） ----------


def practice_banner_text(at: AppTest) -> str:
    return "\n".join(m.value for m in at.main.markdown if m.value.startswith("**📝 目前正在作答相似題"))


def test_start_practice_switches_to_tutor_with_banner(report_db: Path) -> None:
    at = open_dashboard_with(report_db, THREE_PARABOLA)
    at.main.button(key="practice_start_1").click().run()

    assert not at.exception
    assert not in_report_view(at)
    assert len(at.chat_input) == 1
    assert "目前正在作答相似題（1/3）｜第 1 題" in practice_banner_text(at)
    assert last_assistant_text(at).startswith("📝 **開始作答相似題（1/3）")
    assert any("正在作答相似題" in i.value for i in at.sidebar.info)
    assert at.session_state["practice_session"].index == 0


def test_practice_answer_is_checked_without_spoiler(report_db: Path, followup_calls: list[dict[str, Any]]) -> None:
    from src.workflows.report.practice import TRAP_BY_COMBO

    at = open_dashboard_with(report_db, THREE_PARABOLA)
    at.main.button(key="practice_start_1").click().run()
    at.chat_input[0].set_value("我先注意括號裡的正負號，算完把焦點代回定義驗算").run()

    assert not at.exception
    reply = last_assistant_text(at)
    assert reply.startswith("📝 **相似題檢核｜第 1 題")
    assert "✅ 你的做法有依建議調整" in reply
    assert last_reply_caption(at).startswith("📝 相似題作答檢核｜💬 蘇格拉底追問")
    template = TRAP_BY_COMBO[("計算錯誤", "二次曲線")]
    assert followup_calls[-1]["final_answer"] == template.final_answer  # Guardrail 有比對答案
    assert not leaks_final_answer(reply, template.final_answer)
    assert at.session_state["practice_session"].attempts == 1


def test_practice_answer_without_strategy_gets_reminder(report_db: Path) -> None:
    at = open_dashboard_with(report_db, THREE_PARABOLA)
    at.main.button(key="practice_start_1").click().run()
    at.chat_input[0].set_value("開口向右").run()

    assert "📝 這次的做法還看不出有依建議調整" in last_assistant_text(at)


def test_combo_question_choose_error_then_unit(report_db: Path) -> None:
    at = open_dashboard_with(report_db, THREE_PARABOLA)
    at.main.button(key="practice_start_3").click().run()

    unit_box = at.main.selectbox(key="practice_unit_choice")
    assert unit_box.disabled  # 先選錯因才能選單元

    at.main.selectbox(key="practice_error_choice").set_value("計算錯誤").run()
    assert not at.main.selectbox(key="practice_unit_choice").disabled
    at.main.selectbox(key="practice_unit_choice").set_value("微積分").run()
    at.chat_input[0].set_value("4×2 應該是 8，他展開時乘錯了").run()

    reply = last_assistant_text(at)
    assert "✅ 錯因判斷正確" in reply
    assert "🤔 單元再想想" in reply
    assert "✅ 你的理由有點出修正方向" in reply


def test_next_and_stop_practice(report_db: Path) -> None:
    at = open_dashboard_with(report_db, THREE_PARABOLA)
    at.main.button(key="practice_start_all").click().run()
    assert "（1/3）" in practice_banner_text(at)

    at.main.button(key="practice_next").click().run()
    assert "（2/3）｜第 2 題" in practice_banner_text(at)
    assert last_assistant_text(at).startswith("📝 **開始作答相似題（2/3）")

    at.main.button(key="practice_stop").click().run()
    assert practice_banner_text(at) == ""
    assert at.session_state["practice_session"] is None
    assert last_assistant_text(at) == "⏹️ 已結束相似題練習，回到一般糾錯對話。"

    # 結束後恢復一般對話路由
    at.chat_input[0].set_value("今天天氣如何").run()
    assert last_assistant_text(at) == DEFAULT_RESPONSES[WorkflowIntent.GENERAL_CHAT]


def test_report_query_during_practice_keeps_session(report_db: Path) -> None:
    at = open_dashboard_with(report_db, THREE_PARABOLA)
    at.main.button(key="practice_start_2").click().run()
    at.chat_input[0].set_value("查看錯題報告").run()

    assert in_report_view(at)  # 查看報告不被當作答
    at.main.button(key="back_to_tutor").click().run()
    assert "第 2 題" in practice_banner_text(at)


def test_switch_button_returns_to_dashboard(report_db: Path) -> None:
    at = open_dashboard_with(report_db, THREE_PARABOLA)
    at.main.button(key="practice_start_1").click().run()
    at.main.button(key="practice_switch").click().run()

    assert in_report_view(at)
    at.main.button(key="practice_start_3").click().run()
    assert "第 3 題" in practice_banner_text(at)


def test_clear_conversation_ends_practice(report_db: Path) -> None:
    at = open_dashboard_with(report_db, THREE_PARABOLA)
    at.main.button(key="practice_start_1").click().run()
    next(b for b in at.sidebar.button if b.label == "清除對話").click().run()

    assert at.session_state["practice_session"] is None
    assert practice_banner_text(at) == ""


# ---------- 自選錯因 × 單元生成練習 ----------

VECTOR_COMBO = ("少用條件", "空間向量")  # 保底題庫：答案 -23
WRONG_VECTOR_ANSWER = r"我算出 $\vec{a} \cdot \vec{b} = \frac{23}{2}$"


def generate_from_dashboard(at: AppTest, error: str, unit: str) -> None:
    at.main.selectbox(key="generate_error_choice").set_value(error).run()
    at.main.selectbox(key="generate_unit_choice").set_value(unit).run()
    at.main.button(key="generate_dashboard").click().run()
    assert not at.exception


def open_generator(report_db: Path) -> AppTest:
    """開啟病歷庫儀表板（即使沒有錯題紀錄也有自選生成區）。"""
    at = start_app()
    at.sidebar.button(key="view_report").click().run()
    return at


def practice_banner_markdowns(at: AppTest) -> list[str]:
    container = next(
        block for block in at.main.children.values()
        if any(m.value.startswith("**📝 目前正在作答相似題") for m in getattr(block, "markdown", []))
    )
    return [m.value for m in container.markdown]


def test_dashboard_generator_requires_error_then_unit(report_db: Path) -> None:
    at = open_generator(report_db)

    assert "✨ 自選錯因 × 單元生成練習" in subheaders(at)
    assert at.main.selectbox(key="generate_unit_choice").disabled
    assert at.main.button(key="generate_dashboard").disabled

    at.main.selectbox(key="generate_error_choice").set_value("少用條件").run()
    assert not at.main.selectbox(key="generate_unit_choice").disabled
    assert at.main.button(key="generate_dashboard").disabled

    at.main.selectbox(key="generate_unit_choice").set_value("空間向量").run()
    assert not at.main.button(key="generate_dashboard").disabled


def test_generated_problem_shown_in_banner_after_returning_to_chat(report_db: Path) -> None:
    from src.workflows.report.custom_practice import fallback_problem

    at = open_generator(report_db)
    generate_from_dashboard(at, *VECTOR_COMBO)
    problem = fallback_problem(*VECTOR_COMBO)

    assert not in_report_view(at)
    banner = "\n".join(practice_banner_markdowns(at))
    assert "自選組合練習｜少用條件 × 空間向量" in banner
    assert space_inline_math(problem.question_text) in banner  # 完整題目與算式（已正規化行內公式）
    captions = [c.value for c in at.main.caption]
    assert space_inline_math(f"💡 提示：{problem.trap_hint}") in captions
    assert any(c.startswith("🧭 建議策略：從條件出發") for c in captions)
    assert not leaks_final_answer(banner + "\n".join(captions), problem.reference_answer)
    assert at.main.chat_message[-1].caption[0].value == "📝 相似題練習模式｜保底題庫：此組合的專屬題"


def test_generate_from_banner_switches_problem(report_db: Path) -> None:
    at = open_generator(report_db)
    generate_from_dashboard(at, *VECTOR_COMBO)

    at.main.selectbox(key="practice_error_choice").set_value("繞遠路").run()
    at.main.selectbox(key="practice_unit_choice").set_value("三角函數").run()
    at.main.button(key="generate_banner").click().run()

    assert not at.exception
    assert "自選組合練習｜繞遠路 × 三角函數" in practice_banner_text(at)


def test_generated_problem_uses_socratic_guardrail(report_db: Path, followup_calls: list[dict[str, Any]]) -> None:
    at = open_generator(report_db)
    generate_from_dashboard(at, *VECTOR_COMBO)
    at.chat_input[0].set_value("直接給我答案").run()

    assert not at.exception
    assert followup_calls[-1]["final_answer"] == "-23"  # Guardrail 比對該題答案
    assert not leaks_final_answer(last_assistant_text(at), "-23")
    assert ARCHIVE_PRACTICE_LABEL not in [b.label for b in at.main.button]  # 要答案不算答錯


def test_wrong_answer_can_be_archived_manually_once(report_db: Path) -> None:
    at = open_generator(report_db)
    generate_from_dashboard(at, *VECTOR_COMBO)
    at.chat_input[0].set_value(WRONG_VECTOR_ANSWER).run()

    assert "🔍 這次的結果和題目要求的不一致" in last_assistant_text(at)
    assert MistakeDBClient(report_db).count_records() == 0  # 未勾選自動歸檔

    at.main.button(key="practice_archive").click().run()

    records = MistakeDBClient(report_db).list_records()
    assert len(records) == 1
    assert records[0].question_text.startswith("[練習題] ")
    assert records[0].draft_latex == WRONG_VECTOR_ANSWER
    assert (records[0].error_type, records[0].concept_category) == VECTOR_COMBO
    assert last_assistant_text(at).startswith("### ✅ 錯題已成功歸檔至數甲病歷庫")
    assert "📥 這題已歸檔至錯題病歷庫" in [c.value for c in at.main.caption]
    assert "practice_archive" not in button_keys(at)

    # 重新生成同一組合（保底題相同）再答錯，也不會重複歸檔
    at.sidebar.button(key="view_report").click().run()
    generate_from_dashboard(at, *VECTOR_COMBO)
    at.chat_input[0].set_value(WRONG_VECTOR_ANSWER).run()
    assert "practice_archive" not in button_keys(at)
    assert MistakeDBClient(report_db).count_records() == 1


def test_wrong_answer_auto_archived_once(report_db: Path) -> None:
    at = open_generator(report_db)
    at.session_state["auto_archive_enabled"] = True
    generate_from_dashboard(at, *VECTOR_COMBO)

    at.chat_input[0].set_value(WRONG_VECTOR_ANSWER).run()
    assert MistakeDBClient(report_db).count_records() == 1
    assert last_reply_caption(at).startswith("🤖 自動歸檔｜📊 練習題已歸檔至病歷庫")

    at.chat_input[0].set_value("改算成 23").run()  # 再答錯一次
    assert MistakeDBClient(report_db).count_records() == 1


def test_correct_answer_is_not_archived(report_db: Path) -> None:
    at = open_generator(report_db)
    at.session_state["auto_archive_enabled"] = True
    generate_from_dashboard(at, *VECTOR_COMBO)
    at.chat_input[0].set_value(r"$\vec{a} \cdot \vec{b} = -23$").run()

    assert MistakeDBClient(report_db).count_records() == 0
    assert "practice_archive" not in button_keys(at)
    assert "答對了" in last_assistant_text(at)


def test_generation_failure_shows_message(report_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.workflows.report.custom_practice import ComboProblemGenerator

    def boom(self: ComboProblemGenerator, error_type: str, unit: str) -> Any:
        raise RuntimeError("出題失敗")

    monkeypatch.setattr(ComboProblemGenerator, "generate", boom)
    at = open_generator(report_db)
    generate_from_dashboard(at, *VECTOR_COMBO)

    assert last_assistant_text(at) == "練習題生成失敗，請稍後再試一次。"
    assert at.session_state["practice_session"] is None


# ---------- 雙視圖切換 ----------


@pytest.mark.usefixtures("uploaded_image")
def test_back_to_tutor_preserves_conversation_and_image(
    diagnosis_calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_calls: list[bytes | None] = []
    original = OCREngine.recognize
    monkeypatch.setattr(OCREngine, "recognize", lambda self, b: ocr_calls.append(b) or original(self, b))

    at = start_app()
    at.button(key="action_diagnose").click().run()
    messages_before = markdown_values(at)

    at.sidebar.button(key="view_report").click().run()
    assert in_report_view(at)
    assert not any((b.key or "").startswith("action_") for b in at.main.button)

    at.main.button(key="back_to_tutor").click().run()

    assert not at.exception
    assert not in_report_view(at)
    assert markdown_values(at) == messages_before  # 對話完整保留
    assert len(at.chat_input) == 1
    assert {"action_diagnose", "action_concept", "action_report"} <= button_keys(at)  # 圖片仍在
    assert len(ocr_calls) == 1 and len(diagnosis_calls) == 1  # 不重新辨識、不重新診斷

    # 返回後仍可接續多輪追問
    at.chat_input[0].set_value(FOLLOWUP_TEXT).run()
    assert at.main.caption[-1].value.startswith("💬 蘇格拉底追問")


def test_demo_case_from_dashboard_returns_to_tutor() -> None:
    at = start_app()
    at.sidebar.button(key="view_report").click().run()
    at.sidebar.button(key="test_case_0").click().run()

    assert not at.exception
    assert not in_report_view(at)
    assert any("錯因：" in m for m in markdown_values(at))


# ---------- 歷史錯題病歷明細 ----------


def seed_mixed_records(db_path: Path) -> None:
    workflow = ReportWorkflow(db_path=str(db_path))
    workflow.archive_and_report("求拋物線 $(y-1)^2 = 4(x-2)$ 的焦點", "calculation_error", "definition_driven", draft_latex="$4x = y^2 - 2y + 9$")
    workflow.archive_and_report("已知 dp/dt = 2，求 dx/dt", "missing_condition", "condition_driven")
    workflow.archive_and_report("求橢圓的焦點", "suboptimal_path", "goal_driven")


def history_labels(at: AppTest) -> list[str]:
    # 只取病歷明細（標籤以 #編號 開頭），排除畫像卡片的「調整教學風格」說明折疊區
    return [e.label for e in at.main.expander if e.label.startswith("#")]


def test_history_lists_all_records_newest_first(report_db: Path) -> None:
    seed_mixed_records(report_db)
    at = start_app()
    at.sidebar.button(key="view_report").click().run()

    assert "📚 歷史錯題病歷明細" in [s.value for s in at.main.subheader]
    labels = history_labels(at)
    assert [label.split("｜")[0] for label in labels] == ["#3", "#2", "#1"]
    assert labels[1].startswith("#2｜微積分｜少用條件｜")


def test_history_expander_shows_question_and_draft(report_db: Path) -> None:
    seed_mixed_records(report_db)
    at = start_app()
    at.sidebar.button(key="view_report").click().run()

    first = next(e for e in at.main.expander if e.label.startswith("#1"))
    contents = [m.value for m in first.markdown]
    assert "**題目**：求拋物線 $(y-1)^2 = 4(x-2)$ 的焦點" in contents
    assert "**草稿算式**： $4x = y^2 - 2y + 9$" in contents  # 顯示時行內公式與全形標點留空格


BROKEN_OCR_TEXT = r"題目：化簡\n(1) A - 2B\n$$= 3x - 1 + 4x\n7. 求值"


def assert_no_red_math(text: str) -> None:
    """字面 \\n 或不成對的 $$ 會讓 KaTeX 把整段渲染成紅字。"""
    assert "\\n(" not in text and "\\n$" not in text and "\\n7" not in text, text
    for line in text.split("\n"):
        assert line.count("$$") % 2 == 0, line
    assert text.count("$") % 2 == 0, text


def test_sidebar_ocr_preview_fixes_literal_newlines_and_unclosed_block(
    uploaded_image: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = OCRResult(latex_text=BROKEN_OCR_TEXT, has_handwritten_draft=True, confidence=0.8)
    monkeypatch.setattr(OCREngine, "_mock_result", staticmethod(lambda: broken))
    at = start_app()

    preview = ocr_panel(at).markdown[0].value
    assert_no_red_math(preview)
    assert preview == "**題目：**化簡\n\n(1) A - 2B\n\n$= 3x - 1 + 4x$\n\n7. 求值"


def test_history_shows_ocr_text_without_red_math(report_db: Path) -> None:
    ReportWorkflow(db_path=str(report_db)).archive_and_report(
        BROKEN_OCR_TEXT, "calculation_error", "definition_driven", draft_latex=BROKEN_OCR_TEXT
    )
    at = start_app()
    at.sidebar.button(key="view_report").click().run()

    (label,) = history_labels(at)
    assert_no_red_math(label)
    record = next(e for e in at.main.expander if e.label.startswith("#1"))
    for markdown in record.markdown[:2]:
        assert_no_red_math(markdown.value)
        assert "$= 3x - 1 + 4x$" in markdown.value


def test_history_filters(report_db: Path) -> None:
    seed_mixed_records(report_db)
    at = start_app()
    at.sidebar.button(key="view_report").click().run()

    category = at.main.selectbox(key="filter_category")
    error_type = at.main.selectbox(key="filter_error_type")
    assert category.options == ["全部單元", "二次曲線", "微積分"]
    assert error_type.options == ["全部錯因", "少用條件", "繞遠路", "計算錯誤"]

    category.set_value("二次曲線").run()
    assert [label.split("｜")[0] for label in history_labels(at)] == ["#3", "#1"]

    at.main.selectbox(key="filter_error_type").set_value("計算錯誤").run()
    assert [label.split("｜")[0] for label in history_labels(at)] == ["#1"]
    assert any(c.value.startswith("共 1 筆符合條件") for c in at.main.caption)

    at.main.selectbox(key="filter_category").set_value("微積分").run()
    assert history_labels(at) == []


def test_app_tests_use_isolated_db(report_db: Path) -> None:
    at = start_app()
    assert at.session_state["report_db_path"] == str(report_db)
    assert report_db.exists()  # 側欄讀取病歷庫時在 tmp_path 建立資料庫


# ---------- 蘇格拉底多輪追問 ----------

FOLLOWUP_TEXT = "所以是先把兩邊對 t 微分嗎？"


@pytest.fixture
def followup_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """記錄 SocraticGuard.reply_followup 的參數（仍執行原本邏輯）。"""
    calls: list[dict[str, Any]] = []
    original = SocraticGuard.reply_followup

    def spy(self: SocraticGuard, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return original(self, **kwargs)

    monkeypatch.setattr(SocraticGuard, "reply_followup", spy)
    return calls


def last_assistant_text(at: AppTest) -> str:
    return at.main.chat_message[-1].markdown[0].value


def test_followup_after_demo_case_keeps_context(followup_calls: list[dict[str, Any]]) -> None:
    case = TEST_CASES[0]
    at = start_app()
    at.sidebar.button(key="test_case_0").click().run()
    at.chat_input[0].set_value(FOLLOWUP_TEXT).run()

    assert not at.exception
    assert at.main.caption[-1].value == "💬 蘇格拉底追問 | 🛡️ Guardrail：✅ 通過"
    assert "❓ **想一想**" in last_assistant_text(at)
    assert case.final_answer not in last_assistant_text(at)

    call = followup_calls[0]
    assert call["question_latex"] == case.question
    assert call["draft_latex"] == case.draft
    assert call["final_answer"] == case.final_answer
    assert call["student_reply"] == FOLLOWUP_TEXT
    # 上下文包含先前的 DEMO 題與診斷回覆，不含本次輸入
    history = call["chat_history"]
    assert [turn.role for turn in history][-2:] == ["user", "assistant"]
    assert "錯因：" in history[-1].content
    assert all(turn.content != FOLLOWUP_TEXT for turn in history)


def test_multi_turn_followup_accumulates_history(followup_calls: list[dict[str, Any]]) -> None:
    at = start_app()
    at.sidebar.button(key="test_case_0").click().run()
    at.chat_input[0].set_value(FOLLOWUP_TEXT).run()
    at.chat_input[0].set_value("那微分之後要代什麼值？").run()

    assert not at.exception
    assert len(followup_calls) == 2
    assert FOLLOWUP_TEXT in [turn.content for turn in followup_calls[1]["chat_history"]]


def test_followup_confirms_answer_student_worked_out() -> None:
    """學生自己算出並說出正確答案時，獲得正面確認（不視為劇透）。"""
    at = start_app()
    at.sidebar.button(key="test_case_0").click().run()
    at.chat_input[0].set_value("焦點是 (3, 1) 對嗎").run()

    assert not at.exception
    assert at.main.caption[-1].value == "💬 蘇格拉底追問 | 🛡️ Guardrail：✅ 通過"
    assert last_assistant_text(at).startswith("答對了！")


def test_followup_blocks_leak_when_student_did_not_say_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """學生沒說出答案時，回覆若偷講 final_answer 仍會被 ⛔ 攔截。"""
    monkeypatch.setattr(
        socratic_guard,
        "_mock_followup",
        lambda *_args: FollowupResponse(feedback="其實焦點就是 (3, 1)。", next_question="懂了嗎？"),
    )
    at = start_app()
    at.sidebar.button(key="test_case_0").click().run()
    at.chat_input[0].set_value(FOLLOWUP_TEXT).run()

    assert not at.exception
    assert at.main.caption[-1].value == "💬 蘇格拉底追問 | 🛡️ Guardrail：⛔ 已攔截劇透"
    assert "(3, 1)" not in last_assistant_text(at)


def test_followup_reply_inline_latex_is_spaced_for_rendering(monkeypatch: pytest.MonkeyPatch) -> None:
    """回覆中緊貼中文與全形括號的 $\\frac{dp}{dt}$ 顯示前補空格；原始訊息內容不改動。"""
    tight = r"題目給的是$\frac{dp}{dt}$（不是$\frac{dx}{dt}$）。"
    monkeypatch.setattr(
        socratic_guard,
        "_mock_followup",
        lambda *_args: FollowupResponse(feedback=tight, next_question="要求的是$\\frac{dx}{dt}$嗎？"),
    )
    at = start_app()
    at.sidebar.button(key="test_case_0").click().run()
    at.chat_input[0].set_value(FOLLOWUP_TEXT).run()

    assert not at.exception
    rendered = last_assistant_text(at)
    assert r"題目給的是 $\frac{dp}{dt}$ （不是 $\frac{dx}{dt}$ ）。" in rendered
    assert r"要求的是 $\frac{dx}{dt}$ 嗎？" in rendered
    assert at.session_state["messages"][-1]["content"].startswith(tight)  # 只在顯示時處理


def test_diagnosis_reply_is_spaced_for_rendering() -> None:
    """診斷回覆（含 DEMO 題目訊息）同樣經過顯示前正規化。"""
    at = start_app()
    at.sidebar.button(key="test_case_0").click().run()
    for message in at.main.chat_message:
        text = message.markdown[0].value
        assert space_inline_math(text) == text  # 已正規化，再套用不會改變


@pytest.mark.usefixtures("uploaded_image")
def test_followup_on_diagnosed_image_does_not_rediagnose(
    diagnosis_calls: list[dict[str, Any]], followup_calls: list[dict[str, Any]]
) -> None:
    at = start_app()
    at.button(key="action_diagnose").click().run()
    at.chat_input[0].set_value(FOLLOWUP_TEXT).run()

    assert not at.exception
    assert len(diagnosis_calls) == 1  # 同一張圖片不重新診斷
    assert followup_calls[0]["question_latex"] == OCREngine._mock_result().latex_text
    assert at.main.caption[-1].value.startswith("💬 蘇格拉底追問")


@pytest.mark.usefixtures("uploaded_image")
def test_concept_question_on_diagnosed_image_goes_to_followup(followup_calls: list[dict[str, Any]]) -> None:
    """已診斷圖片後的觀念類追問（命中 CONCEPT_KEYWORDS）也接續多輪追問，不被分流到觀念模板。"""
    at = start_app()
    at.button(key="action_diagnose").click().run()
    at.chat_input[0].set_value("什麼是判別式？").run()

    assert not at.exception
    assert len(followup_calls) == 1
    assert followup_calls[0]["student_reply"] == "什麼是判別式？"
    assert at.main.caption[-1].value.startswith("💬 蘇格拉底追問")


FORMULA_FOLLOWUP = "可以詳細展開說說這個公式怎麼來的嗎"


def test_formula_derivation_question_with_active_problem_goes_to_followup(
    followup_calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """有討論中的題目時，含「公式」的推導追問走 run_followup 並帶上題目上下文，不呼叫 ConceptRAGWorkflow。"""
    concept_runs: list[str] = []
    original_run = ConceptRAGWorkflow.run

    def spy_run(self: ConceptRAGWorkflow, query_text: str, **kwargs: Any) -> Any:
        concept_runs.append(query_text)
        return original_run(self, query_text, **kwargs)

    monkeypatch.setattr(ConceptRAGWorkflow, "run", spy_run)
    case = TEST_CASES[0]
    at = start_app()
    at.sidebar.button(key="test_case_0").click().run()
    at.chat_input[0].set_value(FORMULA_FOLLOWUP).run()

    assert not at.exception
    assert concept_runs == []
    assert len(followup_calls) == 1
    call = followup_calls[0]
    assert call["student_reply"] == FORMULA_FOLLOWUP
    assert call["question_latex"] == case.question
    assert call["draft_latex"] == case.draft
    assert call["final_answer"] == case.final_answer
    assert any(turn.role == "assistant" for turn in call["chat_history"])  # 帶上先前的診斷對話
    assert at.main.caption[-1].value.startswith("💬 蘇格拉底追問")


def test_formula_question_without_active_problem_still_goes_to_concept(followup_calls: list[dict[str, Any]]) -> None:
    at = start_app()
    at.chat_input[0].set_value(FORMULA_FOLLOWUP).run()

    assert not at.exception
    assert followup_calls == []
    assert at.main.caption[-1].value.startswith("🧠 觀念聯想導引")


def test_concept_question_with_api_key_uses_llm_generation(
    monkeypatch: pytest.MonkeyPatch, followup_calls: list[dict[str, Any]]
) -> None:
    """無 active_problem、有 API Key、題庫未命中：由 LLM 針對提問生成自然觀念拆解，而非通用罐頭模板。"""
    from src.workflows.concept_rag import workflow as concept_module
    from src.workflows.concept_rag.workflow import GENERIC_THOUGHT_PATH, GeneratedConcept

    generated = GeneratedConcept(
        concept_title="矩陣：特徵方程式的由來",
        category="矩陣",
        explanation=r"特徵值的定義是 $A\vec{v} = \lambda\vec{v}$ 有非零解，移項後就和行列式連上關係。",
        thought_path=[
            r"1. 從定義出發：$A\vec{v} = \lambda\vec{v}$ 可以移項成什麼形式？",
            "2. 關鍵轉折：齊次方程組什麼時候會有非零解？",
            "3. 連到行列式：不可逆矩陣的行列式是多少？",
        ],
        related_concepts=["行列式：判斷矩陣是否可逆", "常見陷阱：$\\lambda I$ 只減在主對角線上"],
    )
    prompts: list[str] = []

    def fake_parse(client: Any, *, system: str, content: Any, output_model: type) -> Any:
        prompts.append(content)
        assert output_model is GeneratedConcept
        return generated

    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setattr(concept_module, "parse_structured", fake_parse)
    st.cache_resource.clear()  # 讓 get_concept_workflow() 以有金鑰的環境重新建立
    try:
        question = "特徵值的公式是怎麼來的？"
        at = start_app()
        at.chat_input[0].set_value(question).run()
    finally:
        st.cache_resource.clear()

    assert not at.exception
    assert followup_calls == []
    assert prompts == [f"<question>\n{question}\n</question>"]
    md = last_assistant_text(at)
    assert space_inline_math(generated.explanation) in md
    assert "由 AI 依題目整理" in md
    assert not any(step in md for step in GENERIC_THOUGHT_PATH)
    # 提問含偏好訊號詞且有（假）金鑰：軌道 B 也會分析，狀態附在原本的狀態列之後
    caption = at.main.caption[-1].value
    assert caption.startswith("🧠 觀念聯想導引 | 🛡️ Guardrail：✅ 通過")
    assert caption.endswith("）") and "｜👤 畫像略過（" in caption  # conftest 停用了畫像的 LLM 呼叫


def test_followup_after_concept_query(followup_calls: list[dict[str, Any]]) -> None:
    at = start_app()
    at.chat_input[0].set_value("拋物線焦點怎麼找").run()
    at.chat_input[0].set_value("所以要先配方嗎").run()

    assert not at.exception
    assert followup_calls[0]["question_latex"] == "拋物線焦點怎麼找"
    assert "配方" in last_assistant_text(at)


def test_report_query_with_active_problem_still_shows_report(followup_calls: list[dict[str, Any]]) -> None:
    at = start_app()
    at.sidebar.button(key="test_case_0").click().run()
    at.chat_input[0].set_value("查看錯題報告").run()

    assert not at.exception
    assert followup_calls == []
    assert in_report_view(at)


def test_general_chat_without_active_problem(followup_calls: list[dict[str, Any]]) -> None:
    at = start_app()
    at.chat_input[0].set_value("今天天氣如何").run()

    assert not at.exception
    assert followup_calls == []
    assert last_assistant_text(at) == DEFAULT_RESPONSES[WorkflowIntent.GENERAL_CHAT]
    assert at.session_state["active_problem"] is None


def test_clear_conversation_resets_active_problem(followup_calls: list[dict[str, Any]]) -> None:
    at = start_app()
    at.sidebar.button(key="test_case_0").click().run()
    assert at.session_state["active_problem"] is not None

    next(b for b in at.sidebar.button if b.label == "清除對話").click().run()
    at.chat_input[0].set_value("今天天氣如何").run()

    assert at.session_state["active_problem"] is None
    assert followup_calls == []
    assert last_assistant_text(at) == DEFAULT_RESPONSES[WorkflowIntent.GENERAL_CHAT]


def test_followup_failure_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(self: SocraticGuard, **kwargs: Any) -> Any:
        raise RuntimeError("API 逾時")

    monkeypatch.setattr(SocraticGuard, "reply_followup", failing)
    at = start_app()
    at.sidebar.button(key="test_case_0").click().run()
    at.chat_input[0].set_value(FOLLOWUP_TEXT).run()

    assert not at.exception
    assert "API 逾時" in at.main.caption[-1].value


# ---------- 觀念聯想入口 ----------


@pytest.fixture
def concept_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """記錄 ConceptRAGWorkflow.run 收到的參數（仍執行原本邏輯）。"""
    calls: list[dict[str, Any]] = []
    original = ConceptRAGWorkflow.run

    def spy(self: ConceptRAGWorkflow, query_text: str, **kwargs: Any) -> Any:
        calls.append({"query_text": query_text, **kwargs})
        return original(self, query_text, **kwargs)

    monkeypatch.setattr(ConceptRAGWorkflow, "run", spy)
    return calls


def assert_concept_reply(at: AppTest, title: str) -> None:
    concept_md = next(m for m in markdown_values(at) if m.startswith("### 🧠"))
    assert concept_md.startswith(f"### 🧠 {title}")
    assert "**📍 結構化思考路徑**" in concept_md
    assert "**🔗 相關觀念聯想**" in concept_md
    assert "影片" not in concept_md
    assert at.main.caption[-1].value == "🧠 觀念聯想導引 | 🛡️ Guardrail：✅ 通過"


@pytest.mark.usefixtures("uploaded_image")
def test_entry_a_image_concept_button(concept_calls: list[dict[str, Any]]) -> None:
    """入口 A：以當前圖片的 OCR 結果作為 query_text。"""
    at = start_app()
    at.button(key="action_concept").click().run()

    assert not at.exception
    assert ACTION_LABELS[StudentAction.CONCEPT] in markdown_values(at)
    assert_concept_reply(at, "二次曲線：拋物線定義與標準式")
    mock_ocr = OCREngine._mock_result().latex_text
    assert concept_calls == [{"query_text": mock_ocr, "final_answer": None, "draft_latex": mock_ocr}]


def test_entry_b_followup_uses_demo_case_context(concept_calls: list[dict[str, Any]]) -> None:
    """入口 B：DEMO 案例的追問帶入該題題目、草稿與已知 final_answer。"""
    case = TEST_CASES[0]
    at = start_app()
    at.sidebar.button(key="test_case_0").click().run()
    at.button(key="followup_2").click().run()

    assert not at.exception
    assert ACTION_LABELS[StudentAction.CONCEPT_FOLLOWUP] in markdown_values(at)
    assert_concept_reply(at, "二次曲線：拋物線定義與標準式")
    assert concept_calls == [
        {"query_text": case.question, "final_answer": case.final_answer, "draft_latex": case.draft}
    ]


def test_entry_b_followup_targets_its_own_diagnosis(concept_calls: list[dict[str, Any]]) -> None:
    """有多則診斷時，點擊較早那則的追問，仍針對該則的題目。"""
    at = start_app()
    at.sidebar.button(key="test_case_0").click().run()
    at.sidebar.button(key="test_case_2").click().run()
    at.button(key="followup_2").click().run()

    assert not at.exception
    assert concept_calls[0]["query_text"] == TEST_CASES[0].question


def test_entry_b_followup_from_text_chat(concept_calls: list[dict[str, Any]]) -> None:
    """一般文字提問的診斷：以學生輸入為題目；題庫未命中且無 API Key 時退回通用思考路徑。"""
    at = start_app()
    at.chat_input[0].set_value("我算到一半卡住了").run()
    at.button(key="followup_2").click().run()

    assert not at.exception
    assert_concept_reply(at, "通用解題思考路徑")
    assert concept_calls == [{"query_text": "我算到一半卡住了", "final_answer": None, "draft_latex": "我算到一半卡住了"}]


def test_chat_concept_question_without_image(concept_calls: list[dict[str, Any]]) -> None:
    """未上傳圖片時，對話框詢問觀念 → 分流為 CONCEPT_RAG → ConceptRAGWorkflow（以提問為題目，非草稿）。"""
    at = start_app()
    at.chat_input[0].set_value("拋物線焦點怎麼找").run()

    assert not at.exception
    assert "拋物線焦點怎麼找" in markdown_values(at)
    assert_concept_reply(at, "二次曲線：拋物線定義與標準式")
    assert DEFAULT_RESPONSES[WorkflowIntent.CONCEPT_RAG] not in markdown_values(at)
    assert concept_calls == [{"query_text": "拋物線焦點怎麼找", "final_answer": None, "draft_latex": None}]
    assert not any(k.startswith("followup_") for k in button_keys(at))  # 觀念回覆不附追問按鈕


def test_chat_concept_question_unmatched_unit_uses_generic_path(concept_calls: list[dict[str, Any]]) -> None:
    at = start_app()
    at.chat_input[0].set_value("什麼是判別式？").run()

    assert not at.exception
    assert_concept_reply(at, "通用解題思考路徑")
    assert concept_calls[0]["query_text"] == "什麼是判別式？"


def test_chat_concept_caption_shows_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    original = ConceptRAGWorkflow.run

    def blocked_run(self: ConceptRAGWorkflow, query_text: str, **kwargs: Any) -> Any:
        return original(self, query_text, **kwargs).model_copy(update={"guardrail_passed": False})

    monkeypatch.setattr(ConceptRAGWorkflow, "run", blocked_run)
    at = start_app()
    at.chat_input[0].set_value("拋物線焦點怎麼找").run()

    assert at.main.caption[-1].value == "🧠 觀念聯想導引 | 🛡️ Guardrail：⛔ 已攔截劇透"


def test_concept_failure_falls_back_to_default(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_run(self: ConceptRAGWorkflow, query_text: str, **kwargs: Any) -> Any:
        raise RuntimeError("檢索失敗")

    monkeypatch.setattr(ConceptRAGWorkflow, "run", failing_run)
    at = start_app()
    at.sidebar.button(key="test_case_0").click().run()
    at.button(key="followup_2").click().run()

    assert not at.exception
    assert DEFAULT_RESPONSES[WorkflowIntent.CONCEPT_RAG] in markdown_values(at)
    assert "檢索失敗" in at.main.caption[-1].value


# ---------- 進場「二選一」身分選擇卡 ----------

from app import (  # noqa: E402
    GUEST_MODE_LABEL,
    IDENTITY_EMPTY_ERROR,
    IDENTITY_INPUT_KEY,
    IDENTITY_START_LABEL,
    IDENTITY_TITLE,
    NICKNAME_HINT,
    NICKNAME_KEY,
)


def identity_card_shown(at: AppTest) -> bool:
    return any(IDENTITY_TITLE in m.value for m in at.main.markdown)


def test_identity_card_shown_on_first_visit_with_hints() -> None:
    at = start_app()

    assert not at.exception
    assert at.session_state["identity_chosen"] is False
    assert identity_card_shown(at)
    assert at.text_input(key=IDENTITY_INPUT_KEY).label == "輸入你的專屬暱稱"
    assert at.button(key="identity_start").label == IDENTITY_START_LABEL
    assert at.button(key="identity_guest").label == GUEST_MODE_LABEL
    assert NICKNAME_HINT in [c.value for c in at.main.caption]  # 卡片內保留暱稱記憶提醒
    assert NICKNAME_HINT in [c.value for c in at.sidebar.caption]  # 側欄提醒也仍在
    assert len(at.chat_input) == 1  # 不阻擋對話


def test_guest_mode_button_enters_main_screen() -> None:
    at = start_app()
    at.button(key="identity_guest").click().run()

    assert not at.exception
    assert at.session_state["identity_chosen"] is True
    assert at.session_state["user_id"] == "guest"
    assert not identity_card_shown(at)
    assert at.sidebar.text_input(key=NICKNAME_KEY).value == ""  # 側欄仍可隨時設定暱稱


@pytest.mark.parametrize("nickname", ["", "   ", "guest"])
def test_identity_start_rejects_empty_or_guest(nickname: str) -> None:
    at = start_app()
    at.text_input(key=IDENTITY_INPUT_KEY).set_value(nickname).run()
    at.button(key="identity_start").click().run()

    assert at.session_state["identity_chosen"] is False
    assert IDENTITY_EMPTY_ERROR in [e.value for e in at.main.error]
    assert identity_card_shown(at)


def test_identity_start_with_new_nickname() -> None:
    at = start_app()
    at.text_input(key=IDENTITY_INPUT_KEY).set_value(" 小美 ").run()
    at.button(key="identity_start").click().run()

    assert not at.exception
    assert at.session_state["user_id"] == "小美"
    assert "小美" in str(at.query_params.get("user"))
    assert not identity_card_shown(at)
    assert "已為『小美』建立全新專屬檔案！" in at.sidebar.success[0].value


def test_url_user_param_skips_identity_card() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["report_db_path"] = str(_report_db_path)
    at.query_params["user"] = "小明"
    at.run()

    assert at.session_state["identity_chosen"] is True
    assert not identity_card_shown(at)


def test_identity_card_hidden_on_dashboard() -> None:
    at = start_app()
    at.sidebar.button(key="view_report").click().run()
    assert not identity_card_shown(at)
