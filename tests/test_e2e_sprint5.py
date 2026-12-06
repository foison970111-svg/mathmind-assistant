"""Sprint 5.1：全流程端到端（E2E）測試。

以 Streamlit AppTest 模擬學生的完整操作路徑（上傳 → 診斷 → 觀念聯想 → 多輪追問 → 歸檔 → 病歷庫），
驗證各 Workflow 串接後的行為。全程不呼叫真實 API（conftest 移除 ANTHROPIC_API_KEY），
SQLite 病歷庫一律使用 tmp_path，且不得建立或修改專案根目錄 data/ 下的正式資料庫。
"""

import hashlib
import io
from pathlib import Path
from typing import Any

import pytest
import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest

from app import ACTION_LABELS, DASHBOARD_TITLE, TEST_CASES, StudentAction
from src.core.intent_router import IntentRouter, WorkflowIntent
from src.core.ocr_engine import OCREngine
from src.workflows.diagnosis.workflow import DiagnosisWorkflow
from src.workflows.report import db_client
from src.workflows.report.db_client import MistakeDBClient
from src.workflows.report.workflow import ReportWorkflow

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"
PROD_DB_PATH = db_client.DEFAULT_DB_PATH

# Mock OCR 的拋物線題 $(y-1)^2 = 4(x-2)$：焦點 (3, 1)、準線 x = 1
PARABOLA_ANSWER_FORMS = ("(3, 1)", "(3,1)")


def _file_digest(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


@pytest.fixture(autouse=True)
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """每個測試使用 tmp_path 的病歷庫，並雙重確認正式資料庫未被動到。

    - 將預設路徑導向 tmp 內的哨兵檔：若有程式路徑漏掉隔離而退回預設資料庫，哨兵檔會被建立。
    - 比對正式資料庫測試前後的雜湊（正式庫可能已有學生的真實紀錄，因此不能假設它不存在）。
    """
    sentinel = tmp_path / "default_db_should_not_be_used.db"
    monkeypatch.setattr(db_client, "DEFAULT_DB_PATH", sentinel)
    prod_before = _file_digest(PROD_DB_PATH)

    yield tmp_path / "e2e_mistakes.db"

    assert not sentinel.exists(), "有程式路徑未使用隔離的病歷庫，退回了預設資料庫"
    assert _file_digest(PROD_DB_PATH) == prod_before, "正式資料庫 data/mathmind_mistakes.db 被修改"


@pytest.fixture
def uploaded_image(monkeypatch: pytest.MonkeyPatch) -> None:
    """AppTest 無法模擬檔案上傳，改以假的 file_uploader 回傳一張小 PNG（OCR 走 Mock：拋物線題）。"""
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "white").save(buffer, format="PNG")
    fake = io.BytesIO(buffer.getvalue())
    fake.name = "draft.png"
    monkeypatch.setattr(st, "file_uploader", lambda *_args, **_kw: fake)


def spy_on(monkeypatch: pytest.MonkeyPatch, cls: type, method: str) -> list[dict[str, Any]]:
    """記錄指定方法的呼叫參數（仍執行原本邏輯）。"""
    calls: list[dict[str, Any]] = []
    original = getattr(cls, method)

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append({"args": args, **kwargs})
        return original(self, *args, **kwargs)

    monkeypatch.setattr(cls, method, spy)
    return calls


def start_app(db_path: Path) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["report_db_path"] = str(db_path)
    return at.run()


def say(at: AppTest, text: str) -> AppTest:
    at.chat_input[0].set_value(text).run()
    assert not at.exception
    return at


def click(at: AppTest, key: str) -> AppTest:
    next(b for b in at.button if b.key == key).click().run()
    assert not at.exception
    return at


def last_reply(at: AppTest) -> str:
    return at.main.chat_message[-1].markdown[0].value


def last_caption(at: AppTest) -> str:
    return at.main.caption[-1].value


def latest_followup_key(at: AppTest) -> str:
    return [b.key for b in at.main.button if (b.key or "").startswith("followup_")][-1]


def record_count(db_path: Path) -> int:
    return MistakeDBClient(db_path).count_records()


def in_dashboard(at: AppTest) -> bool:
    return any(h.value == DASHBOARD_TITLE for h in at.main.header)


def assert_no_parabola_answer(text: str) -> None:
    for answer in PARABOLA_ANSWER_FORMS:
        assert answer not in text


# ---------- 旅程 1：上傳草稿 → 診斷 → 觀念聯想 → 追問 → 歸檔 → 病歷庫 ----------


@pytest.mark.usefixtures("uploaded_image")
def test_image_journey_diagnose_concept_archive(isolated_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ocr_calls = spy_on(monkeypatch, OCREngine, "recognize")
    diagnosis_calls = spy_on(monkeypatch, DiagnosisWorkflow, "run")
    at = start_app(isolated_db)

    # 1. 上傳後浮出 3 大意圖按鈕
    assert {"action_diagnose", "action_concept", "action_report"} <= {b.key for b in at.main.button}

    # 2. 診斷：輸出錯因標籤與蘇格拉底引導提問，不直接給答案
    click(at, "action_diagnose")
    guidance = last_reply(at)
    assert "錯因：" in guidance and "切入點：" in guidance
    assert "❓ **想一想**" in guidance
    assert_no_parabola_answer(guidance)
    assert "Guardrail：✅ 通過" in last_caption(at)

    # 3. 診斷下方的追問按鈕 → 針對同一張圖片展開觀念聯想
    click(at, latest_followup_key(at))
    concept = last_reply(at)
    assert concept.startswith("### 🧠 二次曲線：拋物線定義與標準式")
    assert "**📍 結構化思考路徑**" in concept and "**🔗 相關觀念聯想**" in concept
    assert_no_parabola_answer(concept)

    # 4. 對話框接續追問：多輪對話，不重新診斷
    say(at, "所以要先配方嗎？")
    assert last_caption(at).startswith("💬 蘇格拉底追問")
    assert_no_parabola_answer(last_reply(at))

    # 5. 歸檔：沿用既有診斷寫入 SQLite，顯示精簡收據
    assert record_count(isolated_db) == 0
    click(at, "action_report")
    assert record_count(isolated_db) == 1
    assert last_reply(at).startswith("### ✅ 錯題已成功歸檔至數甲病歷庫")
    assert last_caption(at) == "📊 錯題已歸檔至病歷庫 | 🗄️ 累計 1 題"

    # 6. 前往病歷庫儀表板，再返回對話
    click(at, [b.key for b in at.main.button if (b.key or "").startswith("goto_report_")][-1])
    assert in_dashboard(at)
    assert {m.label: m.value for m in at.main.metric}["累計錯題數"] == "1 題"
    click(at, "back_to_tutor")
    assert not in_dashboard(at)

    # 整趟旅程：同一張圖片只 OCR 一次、只診斷一次
    assert len(ocr_calls) == 1
    assert len(diagnosis_calls) == 1

    saved = MistakeDBClient(isolated_db).list_records()[0]
    assert saved.question_text == OCREngine._mock_result().latex_text
    assert saved.concept_category == "二次曲線"


@pytest.mark.usefixtures("uploaded_image")
def test_archive_without_prior_diagnosis_runs_diagnosis_in_background(
    isolated_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    diagnosis_calls = spy_on(monkeypatch, DiagnosisWorkflow, "run")
    at = start_app(isolated_db)

    click(at, "action_report")

    assert record_count(isolated_db) == 1
    assert len(diagnosis_calls) == 1
    assert diagnosis_calls[0]["ocr_result"] == OCREngine._mock_result()


# ---------- 旅程 2：歸檔的冪等性與失敗重試 ----------


@pytest.mark.usefixtures("uploaded_image")
def test_repeated_archive_clicks_write_once(isolated_db: Path) -> None:
    at = start_app(isolated_db)

    for _ in range(3):
        click(at, "action_report")

    assert record_count(isolated_db) == 1
    assert last_caption(at) == "📊 此題已歸檔過，未重複寫入 | 🗄️ 累計 1 題"
    assert at.sidebar.metric[0].value == "1 題"


@pytest.mark.usefixtures("uploaded_image")
def test_archive_failure_is_not_marked_archived_and_retry_succeeds(
    isolated_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = ReportWorkflow.archive_diagnosis
    state = {"fail": True}

    def flaky(self: ReportWorkflow, *args: Any, **kwargs: Any) -> Any:
        if state["fail"]:
            raise RuntimeError("database is locked")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ReportWorkflow, "archive_diagnosis", flaky)
    at = start_app(isolated_db)

    click(at, "action_report")
    assert record_count(isolated_db) == 0
    assert "⚠️ 歸檔失敗：database is locked" in last_caption(at)
    assert at.session_state["archived_image_hashes"] == set()

    state["fail"] = False
    click(at, "action_report")
    assert record_count(isolated_db) == 1
    assert last_caption(at) == "📊 錯題已歸檔至病歷庫 | 🗄️ 累計 1 題"

    # 成功之後才會被標記為已歸檔，再按不會重複寫入
    click(at, "action_report")
    assert record_count(isolated_db) == 1


# ---------- 旅程 3：純文字對話（觀念提問 → 追問 → 查詢報告） ----------


def test_chat_journey_concept_followup_and_report(isolated_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 預先存在一筆紀錄，確認查詢報告只讀不寫
    ReportWorkflow(db_path=str(isolated_db)).archive_and_report("求拋物線焦點", "calculation_error", "definition_driven")
    diagnosis_calls = spy_on(monkeypatch, DiagnosisWorkflow, "run")
    at = start_app(isolated_db)

    # 觀念提問 → ConceptRAGWorkflow
    say(at, "拋物線焦點怎麼找")
    assert last_reply(at).startswith("### 🧠 二次曲線：拋物線定義與標準式")
    assert last_caption(at) == "🧠 觀念聯想導引 | 🛡️ Guardrail：✅ 通過"

    # 接續確認想法 → 多輪追問（以剛才的觀念提問為題目）
    say(at, "所以要先配方嗎")
    assert last_caption(at).startswith("💬 蘇格拉底追問")
    assert "配方" in last_reply(at)

    # 查詢報告 → 切換至儀表板，不新增紀錄
    say(at, "查看錯題報告")
    assert in_dashboard(at)
    assert len(at.chat_input) == 0
    assert record_count(isolated_db) == 1
    assert diagnosis_calls == []  # 全程沒有觸發診斷

    # 返回後對話完整保留
    click(at, "back_to_tutor")
    contents = [m.markdown[0].value for m in at.main.chat_message]
    assert "拋物線焦點怎麼找" in contents
    assert "所以要先配方嗎" in contents
    assert "查看錯題報告" in contents


# ---------- 旅程 4：已知解答的題目（DEMO）全程防劇透 ----------


def test_demo_case_journey_never_leaks_final_answer(isolated_db: Path) -> None:
    case = TEST_CASES[0]  # final_answer = (3, 1)
    at = start_app(isolated_db)

    click(at, "test_case_0")
    assert_no_parabola_answer(last_reply(at))

    say(at, "所以是先把兩邊對 t 微分嗎？")
    assert_no_parabola_answer(last_reply(at))

    click(at, latest_followup_key(at))  # 診斷訊息下方的觀念聯想追問
    assert ACTION_LABELS[StudentAction.CONCEPT_FOLLOWUP] in [m.markdown[0].value for m in at.main.chat_message]
    assert_no_parabola_answer(last_reply(at))

    # 學生自己算出正確答案 → 正面肯定；這是整趟唯一可出現答案的回覆
    say(at, f"焦點是 {case.final_answer} 對嗎")
    assert last_reply(at).startswith("答對了！")
    assert record_count(isolated_db) == 0  # DEMO 與追問都不會自動歸檔


# ---------- 路由一致性 ----------


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("拋物線焦點怎麼找", WorkflowIntent.CONCEPT_RAG),
        ("什麼是判別式？", WorkflowIntent.CONCEPT_RAG),
        ("查看錯題報告", WorkflowIntent.REPORT),
        ("查看病歷庫", WorkflowIntent.REPORT),
        ("我算到一半卡住了", WorkflowIntent.DIAGNOSIS),
        ("所以是先把兩邊對 t 微分嗎？", WorkflowIntent.GENERAL_CHAT),
    ],
)
def test_router_intents_used_by_journeys(text: str, intent: WorkflowIntent) -> None:
    assert IntentRouter().route(text).intent == intent


def test_report_intent_wins_even_with_draft_image() -> None:
    assert IntentRouter().route("查看錯題報告", has_draft=True).intent == WorkflowIntent.REPORT
