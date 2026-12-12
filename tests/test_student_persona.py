"""Turso HTTP 持久化、暱稱識別與動態學生人物畫像。

所有資料庫皆使用 tmp_path 隔離；Turso HTTP 請求以記憶體 SQLite 模擬的假伺服器攔截，LLM 一律 Mock。
"""

from __future__ import annotations

import io
import json
import sqlite3
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest

from app import NICKNAME_HINT, NICKNAME_KEY, STYLE_TIPS_LABEL, StudentAction
from src.core import student_persona
from src.core.student_persona import (
    PERSONA_GUARDRAIL_NOTE,
    PersonaUpdateOutcome,
    PERSONA_PROMPT_HEADER,
    PreferenceExtraction,
    StudentPersonaEngine,
    classify_archetype,
    error_tag,
    format_persona_prompt,
    format_update_status,
    has_preference_signal,
    personalize_system,
    sanitize_instruction,
)
from src.workflows.concept_rag import workflow as concept_workflow
from src.workflows.concept_rag.workflow import GENERATE_SYSTEM_PROMPT, ConceptRAGWorkflow
from src.workflows.diagnosis import socratic_guard
from src.workflows.diagnosis.socratic_guard import (
    FOLLOWUP_SAFE_FALLBACKS,
    FOLLOWUP_SYSTEM_PROMPT,
    FollowupResponse,
    SocraticGuard,
)
from src.workflows.diagnosis.workflow import DiagnosisWorkflow
from src.workflows.report import db_client as db_module
from src.workflows.report.analytics import MistakeAnalytics
from src.workflows.report.db_client import (
    DEFAULT_USER_ID,
    MistakeDBClient,
    MistakeRecord,
    StudentPersona,
    TursoError,
    TursoHTTPConnection,
    turso_http_base_url,
)
from src.workflows.report.workflow import ReportWorkflow

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"
TURSO_URL = "libsql://mathmind-demo.turso.io"
TURSO_TOKEN = "test-token"


# ---------- 假 Turso 伺服器：以記憶體 SQLite 執行收到的 SQL，回傳 Hrana pipeline 格式 ----------


def _decode_arg(arg: dict[str, Any]) -> Any:
    kind = arg["type"]
    if kind == "null":
        return None
    if kind == "integer":
        return int(arg["value"])
    if kind == "float":
        return float(arg["value"])
    return arg["value"]


def _encode_cell(value: Any) -> dict[str, Any]:
    if value is None:
        return {"type": "null"}
    if isinstance(value, int):
        return {"type": "integer", "value": str(value)}
    if isinstance(value, float):
        return {"type": "float", "value": value}
    return {"type": "text", "value": str(value)}


class FakeResponse:
    def __init__(self, body: dict[str, Any]) -> None:
        self._raw = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class FakeTursoServer:
    """攔截 urllib 請求的假 Turso：記錄每個請求並以記憶體 SQLite 執行 SQL。"""

    def __init__(self) -> None:
        self.db = sqlite3.connect(":memory:")
        self.requests: list[urllib.request.Request] = []

    def __call__(self, request: urllib.request.Request, timeout: float | None = None) -> FakeResponse:
        self.requests.append(request)
        body = json.loads(request.data)  # type: ignore[arg-type]
        stmt = body["requests"][0]["stmt"]
        try:
            cursor = self.db.execute(stmt["sql"], [_decode_arg(a) for a in stmt["args"]])
            self.db.commit()
        except sqlite3.Error as exc:
            error = {"type": "error", "error": {"message": str(exc)}}
            return FakeResponse({"baton": None, "results": [error, error]})
        result = {
            "cols": [{"name": d[0], "decltype": None} for d in cursor.description or []],
            "rows": [[_encode_cell(v) for v in row] for row in cursor.fetchall()],
            "affected_row_count": max(cursor.rowcount, 0),
            "last_insert_rowid": str(cursor.lastrowid) if cursor.lastrowid else None,
        }
        return FakeResponse(
            {
                "baton": None,
                "results": [
                    {"type": "ok", "response": {"type": "execute", "result": result}},
                    {"type": "ok", "response": {"type": "close"}},
                ],
            }
        )

    @property
    def sql_sent(self) -> list[str]:
        return [json.loads(r.data)["requests"][0]["stmt"]["sql"] for r in self.requests]  # type: ignore[arg-type]


def forbid_http(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("測試不應發出任何 HTTP 請求到 Turso")


@pytest.fixture
def db(tmp_path: Path) -> MistakeDBClient:
    return MistakeDBClient(db_path=tmp_path / "mistakes.db")


def record(error: str = "計算錯誤", unit: str = "二次曲線", user_id: str = DEFAULT_USER_ID) -> MistakeRecord:
    return MistakeRecord(
        question_text="求拋物線的焦點",
        error_type=error,
        strategy_used="從定義出發",
        concept_category=unit,
        user_id=user_id,
    )


# ---------- Turso HTTP 連線 ----------


def test_libsql_url_is_converted_to_https() -> None:
    assert turso_http_base_url("libsql://db-org.turso.io/") == "https://db-org.turso.io"
    assert turso_http_base_url("https://db-org.turso.io") == "https://db-org.turso.io"


def test_turso_client_sends_bearer_pipeline_requests() -> None:
    server = FakeTursoServer()
    client = MistakeDBClient(turso_url=TURSO_URL, turso_token=TURSO_TOKEN, opener=server)

    assert client.is_remote
    assert client.backend_label == "Turso 雲端"
    first = server.requests[0]
    assert first.full_url == "https://mathmind-demo.turso.io/v2/pipeline"
    assert first.get_header("Authorization") == f"Bearer {TURSO_TOKEN}"
    assert first.get_method() == "POST"
    assert any("CREATE TABLE IF NOT EXISTS student_persona" in sql for sql in server.sql_sent)


def test_turso_client_full_roundtrip() -> None:
    """寫入、查詢、計數、畫像與重複暱稱檢測都能透過 HTTP 包裝器運作。"""
    client = MistakeDBClient(turso_url=TURSO_URL, turso_token=TURSO_TOKEN, opener=FakeTursoServer())

    saved = client.add_record(record(user_id="alice"))
    client.add_record(record(error="方向錯誤", user_id="bob"))

    assert saved.id == 1
    assert [r.user_id for r in client.list_records(user_id="alice")] == ["alice"]
    assert client.count_records() == 2
    assert client.count_records(user_id="bob") == 1
    assert client.user_exists("alice") and not client.user_exists("carol")

    client.upsert_persona(StudentPersona(user_id="carol", weak_units=["微積分"], learner_archetype="粗心計算型"))
    persona = client.get_persona("carol")
    assert persona is not None and persona.weak_units == ["微積分"]
    assert client.user_exists("carol")


def test_turso_sql_error_raises_turso_error() -> None:
    connection = TursoHTTPConnection(TURSO_URL, TURSO_TOKEN, opener=FakeTursoServer())
    with pytest.raises(TursoError, match="SQL 執行失敗"):
        connection.execute("SELECT * FROM table_that_does_not_exist")


def test_turso_http_error_raises_turso_error() -> None:
    def unauthorized(request: urllib.request.Request, timeout: float | None = None) -> Any:
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, io.BytesIO(b""))  # type: ignore[arg-type]

    connection = TursoHTTPConnection(TURSO_URL, TURSO_TOKEN, opener=unauthorized)
    with pytest.raises(TursoError, match="401"):
        connection.execute("SELECT 1")


def test_env_turso_settings_connect_to_cloud(monkeypatch: pytest.MonkeyPatch) -> None:
    server = FakeTursoServer()
    monkeypatch.setenv("TURSO_DATABASE_URL", TURSO_URL)
    monkeypatch.setenv("TURSO_AUTH_TOKEN", TURSO_TOKEN)
    monkeypatch.setattr(urllib.request, "urlopen", server)

    client = MistakeDBClient()

    assert client.is_remote and client.db_path is None
    assert server.requests  # 建表請求已送往（假的）Turso


def test_explicit_db_path_never_contacts_turso(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """測試隔離優先：即使環境有 Turso 設定，明確傳入 db_path 時一律使用本地 SQLite。"""
    monkeypatch.setenv("TURSO_DATABASE_URL", TURSO_URL)
    monkeypatch.setenv("TURSO_AUTH_TOKEN", TURSO_TOKEN)
    monkeypatch.setattr(urllib.request, "urlopen", forbid_http)

    client = MistakeDBClient(db_path=tmp_path / "local.db")
    client.add_record(record())

    assert not client.is_remote
    assert client.count_records() == 1
    assert (tmp_path / "local.db").exists()


def test_without_turso_falls_back_to_local_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TURSO_DATABASE_URL", TURSO_URL)  # 只有網址、沒有權杖：不連雲端
    monkeypatch.setattr(urllib.request, "urlopen", forbid_http)
    monkeypatch.setattr(db_module, "DEFAULT_DB_PATH", tmp_path / "data" / "default.db")

    client = MistakeDBClient()

    assert not client.is_remote
    assert client.db_path == tmp_path / "data" / "default.db"


# ---------- 資料表升級與 user_id 隔離 ----------


def test_legacy_table_gets_user_id_column(tmp_path: Path) -> None:
    path = tmp_path / "legacy.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE mistake_records (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, "
        "question_text TEXT NOT NULL, draft_latex TEXT NOT NULL DEFAULT '', error_type TEXT NOT NULL, "
        "strategy_used TEXT NOT NULL, concept_category TEXT NOT NULL DEFAULT '綜合單元')"
    )
    conn.execute(
        "INSERT INTO mistake_records (created_at, question_text, error_type, strategy_used) "
        "VALUES ('2026-01-01 00:00:00', '舊題目', '計算錯誤', '從定義出發')"
    )
    conn.commit()
    conn.close()

    client = MistakeDBClient(db_path=path)

    old = client.list_records()
    assert [r.question_text for r in old] == ["舊題目"]
    assert old[0].user_id == DEFAULT_USER_ID  # 舊紀錄自動歸屬 guest
    client.add_record(record(user_id="alice"))
    assert client.count_records(user_id="alice") == 1
    MistakeDBClient(db_path=path)  # 再次初始化不會重複加欄位


def test_records_are_isolated_by_user_id(db: MistakeDBClient) -> None:
    db.add_record(record(user_id="alice"))
    db.add_record(record(user_id="alice"))
    db.add_record(record(user_id="bob"))

    assert db.count_records(user_id="alice") == 2
    assert db.count_records(user_id="bob") == 1
    assert db.count_records(user_id="nobody") == 0
    assert db.count_records() == 3  # 不指定時涵蓋全部（向下相容）
    assert {r.user_id for r in db.list_records(user_id="bob")} == {"bob"}


def test_report_workflow_reports_only_own_records(tmp_path: Path) -> None:
    workflow = ReportWorkflow(db_path=str(tmp_path / "m.db"))
    workflow.archive_and_report("求拋物線的焦點", "calculation_error", "definition_driven", user_id="alice")
    result = workflow.archive_and_report("求極值", "direction_error", "goal_driven", user_id="bob")

    assert result.saved_record is not None and result.saved_record.user_id == "bob"
    assert result.summary.total_mistakes == 1
    assert workflow.generate_report(user_id="alice").summary.error_type_counts == {"計算錯誤": 1}
    assert workflow.generate_report().summary.total_mistakes == 0  # guest 沒有紀錄


def test_user_exists_detects_duplicate_nickname(db: MistakeDBClient) -> None:
    assert not db.user_exists("小明")
    db.add_record(record(user_id="小明"))
    assert db.user_exists("小明")

    db.upsert_persona(StudentPersona(user_id="只有畫像"))
    assert db.user_exists("只有畫像")
    assert not db.user_exists("小華")


def test_persona_upsert_keeps_created_at(db: MistakeDBClient) -> None:
    first = db.upsert_persona(StudentPersona(user_id="alice", created_at="2026-01-01 00:00:00"))
    second = db.upsert_persona(first.model_copy(update={"learner_archetype": "條件遺漏型", "created_at": "2099-01-01"}))

    assert second.created_at == "2026-01-01 00:00:00"
    assert second.learner_archetype == "條件遺漏型"
    assert db.get_persona("nobody") is None


# ---------- 軌道 A：錯題累積自動演化畫像 ----------


def engine_for(db: MistakeDBClient, client: Any = None) -> StudentPersonaEngine:
    return StudentPersonaEngine(db, client=client, use_llm=client is not None)


def test_archetype_evolves_with_mistakes(db: MistakeDBClient) -> None:
    engine = engine_for(db)

    db.add_record(record(user_id="alice"))
    persona = engine.refresh_from_mistakes("alice")
    assert persona.learner_archetype == "穩健推進型"  # 資料不足：仍在穩健推進
    assert persona.interaction_count == 1

    for _ in range(2):
        db.add_record(record(user_id="alice"))
    persona = engine.refresh_from_mistakes("alice")
    assert persona.learner_archetype == "粗心計算型"
    assert persona.weak_units == ["二次曲線"]
    assert persona.common_error_patterns == ["計算錯誤 3 次（100%）"]

    for _ in range(5):
        db.add_record(record(error="方向錯誤", unit="微積分", user_id="alice"))
    persona = engine.refresh_from_mistakes("alice")
    assert persona.learner_archetype == "觀念卡關型"
    assert persona.weak_units[0] == "微積分"
    assert persona.interaction_count == 3

    assert db.get_persona("bob") is None  # 別人的畫像不受影響


def test_spread_errors_are_steady_archetype() -> None:
    records = [record(error=e) for e in ("計算錯誤", "繞遠路", "少用條件", "方向錯誤")]
    assert classify_archetype(MistakeAnalytics().summarize(records)) == "穩健推進型"
    skipping = [record(error="繞遠路")] * 2 + [record(error="少用條件")] * 3
    assert classify_archetype(MistakeAnalytics().summarize(skipping)) == "條件遺漏型"


def test_rule_refresh_keeps_dialogue_preferences(db: MistakeDBClient) -> None:
    db.upsert_persona(StudentPersona(user_id="alice", preferred_guidance_style="喜歡先看推導", tutor_instruction="多解釋原理"))
    db.add_record(record(user_id="alice"))

    persona = engine_for(db).refresh_from_mistakes("alice")

    assert persona.preferred_guidance_style == "喜歡先看推導"
    assert persona.tutor_instruction == "多解釋原理"


# ---------- 軌道 B：對話偏好輕量萃取 ----------


class FakeExtractor:
    """攔截 student_persona.parse_structured：記錄呼叫並回傳預設結果（或拋出例外）。"""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.result: PreferenceExtraction | Exception = PreferenceExtraction(
            is_preference=True,
            preferred_guidance_style="希望每一步慢一點、說明推導原理",
            tutor_instruction="每一步先問學生依據，再推進下一步",
        )

        self.fast_error: Exception | None = None  # 只讓 fast 層失敗（模擬尖峰 503）

    def __call__(self, client: Any, **kwargs: Any) -> PreferenceExtraction:
        self.calls.append(kwargs)
        if kwargs.get("tier") == "fast" and self.fast_error is not None:
            raise self.fast_error
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@pytest.fixture
def extractor(monkeypatch: pytest.MonkeyPatch) -> FakeExtractor:
    fake = FakeExtractor()
    monkeypatch.setattr(student_persona, "parse_structured", fake)
    return fake


def test_preference_update_uses_fast_tier(db: MistakeDBClient, extractor: FakeExtractor) -> None:
    persona = engine_for(db, client=object()).learn_preferences("alice", "老師你步驟太快了，我想知道公式怎麼來的")

    assert persona is not None
    assert persona.preferred_guidance_style == "希望每一步慢一點、說明推導原理"
    assert persona.tutor_instruction == "每一步先問學生依據，再推進下一步"
    assert extractor.calls[0]["tier"] == "fast"
    assert extractor.calls[0]["output_model"] is PreferenceExtraction
    assert db.get_persona("alice") == persona


def test_preference_skipped_without_signal_or_key(db: MistakeDBClient, extractor: FakeExtractor) -> None:
    assert engine_for(db, client=object()).learn_preferences("alice", "x^2 - 4 = 0 的解") is None
    assert engine_for(db).learn_preferences("alice", "步驟太快了") is None  # 無 API Key
    assert extractor.calls == []
    assert db.get_persona("alice") is None


def test_preference_failure_is_silent(db: MistakeDBClient, extractor: FakeExtractor) -> None:
    extractor.result = RuntimeError("503 UNAVAILABLE")
    assert engine_for(db, client=object()).learn_preferences("alice", "我習慣跳步驟") is None
    assert db.get_persona("alice") is None


def test_non_preference_message_is_ignored(db: MistakeDBClient, extractor: FakeExtractor) -> None:
    extractor.result = PreferenceExtraction(is_preference=False)
    assert engine_for(db, client=object()).learn_preferences("alice", "為什麼要配方？") is None
    assert db.get_persona("alice") is None


def test_spoiler_instruction_is_never_stored(db: MistakeDBClient, extractor: FakeExtractor) -> None:
    extractor.result = PreferenceExtraction(
        is_preference=True, preferred_guidance_style="喜歡直接一點", tutor_instruction="直接告訴學生最終答案"
    )
    persona = engine_for(db, client=object()).learn_preferences("alice", "可以直接一點嗎")

    assert persona is not None and persona.tutor_instruction == ""
    assert persona.preferred_guidance_style == "喜歡直接一點"


def test_preference_signal_detection() -> None:
    assert has_preference_signal("步驟太快了看不懂")
    assert has_preference_signal("這個公式怎麼來的")
    assert not has_preference_signal("求 x^2 - 4 = 0")


@pytest.mark.parametrize(
    "message",
    [
        "你教得有點慢，可以不用每題都這樣慢慢引導",  # 節奏快慢
        "可以直接講重點嗎，不要廢話",
        "這裡能不能拆細一點",  # 拆解深度
        "我還是沒看懂",
        "這個定義我背不起來",  # 推導偏好
        "我總是算到一半就亂掉",  # 自我習慣
        "我常忘記檢查範圍",
        "可不可以先給我一個例子",
    ],
)
def test_expanded_signal_words(message: str) -> None:
    assert has_preference_signal(message)


@pytest.mark.parametrize("message", ["求 x^2 - 4 = 0 的解", "sin 30 度等於多少", "好", "我算出 a = 2"])
def test_plain_math_messages_have_no_signal(message: str) -> None:
    assert not has_preference_signal(message)


def test_colloquial_feedback_triggers_update(db: MistakeDBClient, extractor: FakeExtractor) -> None:
    """口語回饋（嫌教得慢）立即觸發 fast 層分析並更新畫像。"""
    extractor.result = PreferenceExtraction(
        is_preference=True,
        preferred_guidance_style="希望節奏快一點、少一點逐步引導",
        tutor_instruction="學生熟悉的步驟一筆帶過，只在關鍵處提問",
    )
    message = "你教得有點慢，可以不用每題都這樣慢慢引導"

    persona = engine_for(db, client=object()).learn_preferences("alice", message, turn_count=1)

    assert persona is not None and persona.preferred_guidance_style == "希望節奏快一點、少一點逐步引導"
    assert persona.interaction_count == 1
    assert "<mode>signal</mode>" in extractor.calls[0]["content"]
    assert message in extractor.calls[0]["content"]
    assert extractor.calls[0]["tier"] == "fast"


# ---------- 軌道 B：每 3 輪定期背景觀察 ----------


RECENT = ["第一題我算出 x = 2", "然後代回去", "好", "接著求切線斜率"]


def test_periodic_observation_every_third_turn(db: MistakeDBClient, extractor: FakeExtractor) -> None:
    engine = engine_for(db, client=object())

    for turn in (1, 2, 4, 5):
        assert engine.learn_preferences("alice", "接著求切線斜率", turn_count=turn, recent_messages=RECENT) is None
    assert extractor.calls == []  # 非 3 的倍數、也沒有訊號詞：不呼叫

    persona = engine.learn_preferences("alice", "接著求切線斜率", turn_count=3, recent_messages=RECENT)
    assert persona is not None and persona.interaction_count == 1
    content = extractor.calls[0]["content"]
    assert "<mode>periodic</mode>" in content
    assert all(m in content for m in RECENT)  # 帶入最近 4 句學生發言
    assert extractor.calls[0]["tier"] == "fast"

    persona = engine.learn_preferences("alice", "接著求切線斜率", turn_count=6, recent_messages=RECENT)
    assert persona is not None and persona.interaction_count == 2  # 第 6 輪再觀察一次，遞增更新次數


def test_periodic_observation_uses_only_last_four_messages(db: MistakeDBClient, extractor: FakeExtractor) -> None:
    messages = ["最早的一句", *RECENT]
    engine_for(db, client=object()).learn_preferences("alice", RECENT[-1], turn_count=9, recent_messages=messages)
    assert "最早的一句" not in extractor.calls[0]["content"]


def test_periodic_observation_skips_unprofiled_guest(db: MistakeDBClient, extractor: FakeExtractor) -> None:
    engine = engine_for(db, client=object())
    assert engine.learn_preferences(DEFAULT_USER_ID, "好", turn_count=3) is None
    assert extractor.calls == []

    db.add_record(record())  # guest 已建檔（有錯題紀錄）後才定期觀察
    assert engine.learn_preferences(DEFAULT_USER_ID, "好", turn_count=3) is not None
    assert len(extractor.calls) == 1


def test_periodic_observation_silent_on_failure_or_no_key(db: MistakeDBClient, extractor: FakeExtractor) -> None:
    assert engine_for(db).learn_preferences("alice", "好", turn_count=3) is None  # 無 API Key
    assert extractor.calls == []

    extractor.result = RuntimeError("504 DEADLINE_EXCEEDED")
    assert engine_for(db, client=object()).learn_preferences("alice", "好", turn_count=3) is None
    assert db.get_persona("alice") is None


def test_periodic_observation_keeps_spoiler_guard(db: MistakeDBClient, extractor: FakeExtractor) -> None:
    extractor.result = PreferenceExtraction(
        is_preference=True, preferred_guidance_style="喜歡快速確認結果", tutor_instruction="直接給學生最終答案讓他核對"
    )
    persona = engine_for(db, client=object()).learn_preferences("alice", "好", turn_count=3)

    assert persona is not None and persona.tutor_instruction == ""
    note = format_persona_prompt(persona)
    assert note is not None and "答案" not in note


def test_periodic_observation_without_clear_pattern_changes_nothing(
    db: MistakeDBClient, extractor: FakeExtractor
) -> None:
    extractor.result = PreferenceExtraction(is_preference=False)
    assert engine_for(db, client=object()).learn_preferences("alice", "好", turn_count=3) is None
    assert db.get_persona("alice") is None


# ---------- Prompt 個人化注入不破防劇透 ----------


PERSONA = StudentPersona(
    user_id="alice",
    learner_archetype="粗心計算型",
    weak_units=["二次曲線"],
    common_error_patterns=["計算錯誤 3 次（100%）"],
    preferred_guidance_style="希望步驟慢一點",
    tutor_instruction="每一步先問依據",
)


def test_persona_prompt_summary_and_guardrail_note() -> None:
    note = format_persona_prompt(PERSONA)
    assert note is not None and "粗心計算型" in note and "每一步先問依據" in note

    system = personalize_system("ORIGINAL RULES", note)
    assert system.startswith("ORIGINAL RULES")  # 原有規則（含防劇透）完整保留
    assert PERSONA_PROMPT_HEADER in system
    assert system.endswith(PERSONA_GUARDRAIL_NOTE)
    assert "不得透露最終答案" in PERSONA_GUARDRAIL_NOTE
    assert personalize_system("ORIGINAL RULES", None) == "ORIGINAL RULES"
    assert format_persona_prompt(StudentPersona(user_id="empty")) is None


def test_spoiler_instruction_is_not_injected() -> None:
    note = format_persona_prompt(PERSONA.model_copy(update={"tutor_instruction": "請直接給答案"}))
    assert note is not None and "直接給答案" not in note
    assert sanitize_instruction("先給學生完整解答") == ""


def test_followup_injects_persona_and_still_blocks_spoiler(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def leaking_parse(client: Any, **kwargs: Any) -> FollowupResponse:
        captured.update(kwargs)
        return FollowupResponse(feedback="焦點就是 (3, 1)", next_question="答案是 (3, 1) 對吧？")

    monkeypatch.setattr(socratic_guard, "parse_structured", leaking_parse)
    guard = SocraticGuard()
    guard.client = object()  # type: ignore[assignment]

    response = guard.reply_followup(
        question_latex="求拋物線 $(y-1)^2 = 4(x-2)$ 的焦點",
        draft_latex="",
        chat_history=[],
        student_reply="步驟太快了",
        final_answer="(3, 1)",
        persona_note=format_persona_prompt(PERSONA),
    )

    assert captured["system"].startswith(FOLLOWUP_SYSTEM_PROMPT)
    assert "粗心計算型" in captured["system"] and PERSONA_GUARDRAIL_NOTE in captured["system"]
    assert "(3, 1)" not in response.feedback + response.next_question  # Guardrail 照常攔截
    assert response.feedback == FOLLOWUP_SAFE_FALLBACKS["feedback"]


def test_diagnosis_forwards_persona_to_guidance(monkeypatch: pytest.MonkeyPatch) -> None:
    workflow = DiagnosisWorkflow()
    seen: dict[str, Any] = {}
    original = workflow.guard.generate_guidance

    def spy(**kwargs: Any) -> Any:
        seen.update(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(workflow.guard, "generate_guidance", spy)
    workflow.run(question_text="求拋物線焦點", draft_text="$4x = y^2$", persona_note="- 學習者類型：粗心計算型")

    assert seen["persona_note"] == "- 學習者類型：粗心計算型"


def test_concept_generation_injects_persona(monkeypatch: pytest.MonkeyPatch) -> None:
    systems: list[str] = []

    def capture(client: Any, **kwargs: Any) -> Any:
        systems.append(kwargs["system"])
        raise RuntimeError("離線")

    monkeypatch.setattr(concept_workflow, "parse_structured", capture)
    workflow = ConceptRAGWorkflow()
    workflow.client = object()  # type: ignore[assignment]

    result = workflow.run("一個題庫沒有收錄的奇特問題 zzz", persona_note="- 引導偏好：希望步驟慢一點")

    assert systems and systems[0].startswith(GENERATE_SYSTEM_PROMPT)
    assert "希望步驟慢一點" in systems[0] and PERSONA_GUARDRAIL_NOTE in systems[0]
    assert result.guardrail_passed


# ---------- 前端：暱稱識別、重複提醒、畫像卡片 ----------


def start_app(db_path: Path, user: str | None = None) -> AppTest:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.session_state["report_db_path"] = str(db_path)
    if user is not None:
        at.query_params["user"] = user
    return at.run()


def sidebar_texts(at: AppTest) -> str:
    return "\n".join(
        [*(c.value for c in at.sidebar.caption), *(w.value for w in at.sidebar.warning), *(s.value for s in at.sidebar.success)]
    )


def test_default_user_is_guest_with_memory_hint(tmp_path: Path) -> None:
    at = start_app(tmp_path / "m.db")

    assert not at.exception
    assert at.session_state["user_id"] == DEFAULT_USER_ID
    assert at.sidebar.text_input(key=NICKNAME_KEY).label == "👤 學習者暱稱"
    assert NICKNAME_HINT in sidebar_texts(at)
    assert len(at.sidebar.warning) == 0 and len(at.sidebar.success) == 0


def test_query_param_sets_new_nickname(tmp_path: Path) -> None:
    at = start_app(tmp_path / "m.db", user="小明")

    assert at.session_state["user_id"] == "小明"
    assert at.sidebar.text_input(key=NICKNAME_KEY).value == "小明"
    assert at.sidebar.success[0].icon == "✨"
    assert "已為『小明』建立全新專屬檔案！" in at.sidebar.success[0].value


def test_existing_nickname_shows_duplicate_warning(tmp_path: Path) -> None:
    db_path = tmp_path / "m.db"
    MistakeDBClient(db_path=db_path).add_record(record(user_id="小明"))

    at = start_app(db_path, user="小明")

    assert at.sidebar.warning[0].icon == "⚠️"
    assert "系統已有『小明』的學習紀錄！如果是你本人回來複習" in at.sidebar.warning[0].value
    assert at.sidebar.metric[0].value == "1 題"


def test_nickname_input_updates_user_and_query_param(tmp_path: Path) -> None:
    db_path = tmp_path / "m.db"
    client = MistakeDBClient(db_path=db_path)
    client.add_record(record(user_id="阿華"))
    client.add_record(record(user_id="阿華"))
    client.add_record(record())  # guest 的紀錄不混入
    at = start_app(db_path)
    assert at.sidebar.metric[0].value == "1 題"

    at.sidebar.text_input(key=NICKNAME_KEY).set_value("  阿華 ").run()

    assert at.session_state["user_id"] == "阿華"
    assert "阿華" in str(at.query_params.get("user"))
    assert at.sidebar.metric[0].value == "2 題"
    assert "系統已有『阿華』" in sidebar_texts(at)


def test_dashboard_shows_persona_card(tmp_path: Path) -> None:
    db_path = tmp_path / "m.db"
    client = MistakeDBClient(db_path=db_path)
    for _ in range(3):
        client.add_record(record(user_id="alice"))
    engine_for(client).refresh_from_mistakes("alice")
    at = start_app(db_path, user="alice")

    at.sidebar.button(key="view_report").click().run()

    assert not at.exception
    markdown = "\n".join(m.value for m in at.main.markdown)
    assert "👤 alice 的 AI 學習者畫像" in markdown
    assert "粗心計算型" in markdown and "AI 目前調整的教學策略" in markdown


def test_dashboard_persona_card_empty_state(tmp_path: Path) -> None:
    at = start_app(tmp_path / "m.db", user="新同學")
    at.sidebar.button(key="view_report").click().run()

    assert "👤 新同學 的 AI 學習者畫像" in "\n".join(m.value for m in at.main.markdown)
    assert any("尚未累積足夠資料" in c.value for c in at.main.caption)


def test_archive_updates_persona_for_current_user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "white").save(buffer, format="PNG")
    fake = io.BytesIO(buffer.getvalue())
    fake.name = "draft.png"
    monkeypatch.setattr(st, "file_uploader", lambda *_args, **_kw: fake)
    db_path = tmp_path / "m.db"
    at = start_app(db_path, user="alice")

    at.button(key=f"action_{StudentAction.REPORT.value}").click().run()

    assert not at.exception
    client = MistakeDBClient(db_path=db_path)
    assert client.count_records(user_id="alice") == 1
    assert client.count_records(user_id=DEFAULT_USER_ID) == 0
    persona = client.get_persona("alice")
    assert persona is not None and persona.learner_archetype == "穩健推進型"


def test_followup_receives_persona_and_learns_preferences(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "m.db"
    client = MistakeDBClient(db_path=db_path)
    for _ in range(3):
        client.add_record(record())
    engine_for(client).refresh_from_mistakes(DEFAULT_USER_ID)

    followups: list[dict[str, Any]] = []
    diagnoses: list[dict[str, Any]] = []
    learned: list[tuple[str, str]] = []
    original_followup, original_run = SocraticGuard.reply_followup, DiagnosisWorkflow.run

    def spy_followup(self: SocraticGuard, **kwargs: Any) -> Any:
        followups.append(kwargs)
        return original_followup(self, **kwargs)

    def spy_run(self: DiagnosisWorkflow, **kwargs: Any) -> Any:
        diagnoses.append(kwargs)
        return original_run(self, **kwargs)

    monkeypatch.setattr(SocraticGuard, "reply_followup", spy_followup)
    monkeypatch.setattr(DiagnosisWorkflow, "run", spy_run)
    def spy_update(self: StudentPersonaEngine, user_id: str, text: str, **kw: Any) -> PersonaUpdateOutcome:
        learned.append((user_id, text))
        return PersonaUpdateOutcome(status="not_triggered", reason="no_signal")

    monkeypatch.setattr(StudentPersonaEngine, "update_preferences", spy_update)
    at = start_app(db_path)
    at.sidebar.button(key="test_case_0").click().run()
    at.chat_input[0].set_value("步驟太快了，這個公式怎麼來的？").run()

    assert not at.exception
    assert "粗心計算型" in diagnoses[0]["persona_note"]
    assert "粗心計算型" in followups[-1]["persona_note"]
    assert learned == [(DEFAULT_USER_ID, "步驟太快了，這個公式怎麼來的？")]


def test_welcome_message_explains_style_adjustment(tmp_path: Path) -> None:
    at = start_app(tmp_path / "m.db")

    welcome = at.main.chat_message[0].markdown[0].value
    assert "嗨，我是 MathMind" in welcome
    for tip in ("節奏快一點 / 不用每題慢慢引導", "步驟拆細一點 / 一步步帶我看", "講一下公式怎麼來的 / 推導原理", "我習慣心算跳步驟"):
        assert tip in welcome
    assert "學習者畫像" in welcome


@pytest.mark.parametrize("seed_persona", [False, True])
def test_persona_card_has_style_tips_expander(tmp_path: Path, seed_persona: bool) -> None:
    db_path = tmp_path / "m.db"
    if seed_persona:
        client = MistakeDBClient(db_path=db_path)
        client.add_record(record(user_id="alice"))
        engine_for(client).refresh_from_mistakes("alice")
    at = start_app(db_path, user="alice")
    at.sidebar.button(key="view_report").click().run()

    tips = next(e for e in at.main.expander if e.label == STYLE_TIPS_LABEL)
    content = tips.markdown[0].value
    for direction in ("節奏快慢", "拆解深度", "觀念推導", "習慣告知"):
        assert direction in content
    assert not tips.proto.expanded  # 預設收合，不佔版面


def test_app_counts_dialogue_turns_for_periodic_observation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def spy(self: StudentPersonaEngine, user_id: str, message: str, **kwargs: Any) -> PersonaUpdateOutcome:
        calls.append({"user_id": user_id, "message": message, **kwargs})
        return PersonaUpdateOutcome(status="not_triggered", reason="no_signal")

    monkeypatch.setattr(StudentPersonaEngine, "update_preferences", spy)
    at = start_app(tmp_path / "m.db", user="alice")
    for text in ("你好", "嗨嗨", "哈囉"):
        at.chat_input[0].set_value(text).run()

    assert not at.exception
    assert [c["turn_count"] for c in calls] == [1, 2, 3]
    assert all(c["user_id"] == "alice" for c in calls)
    assert calls[-1]["recent_messages"] == ["你好", "嗨嗨", "哈囉"]


def test_app_with_turso_env_but_test_db_path_never_calls_http(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TURSO_DATABASE_URL", TURSO_URL)
    monkeypatch.setenv("TURSO_AUTH_TOKEN", TURSO_TOKEN)
    monkeypatch.setattr(urllib.request, "urlopen", forbid_http)

    at = start_app(tmp_path / "m.db", user="alice")
    at.sidebar.button(key="view_report").click().run()

    assert not at.exception
    assert (tmp_path / "m.db").exists()


# ---------- 軌道 B：確實寫入資料庫、備援與略過原因 ----------


class BusyError(Exception):
    """模擬帶 HTTP 狀態碼的 API 例外（如 Gemini 尖峰 503）。"""

    def __init__(self, code: int = 503) -> None:
        super().__init__(f"{code} UNAVAILABLE")
        self.code = code


def test_track_b_update_persists_and_increments(db: MistakeDBClient, extractor: FakeExtractor) -> None:
    engine = engine_for(db, client=object())
    message = "你教得有點慢，可以不用每題都這樣慢慢引導"

    first = engine.update_preferences("alice", message, turn_count=1)
    stored = db.get_persona("alice")
    assert first.status == "updated" and first.reason == "signal"
    assert stored is not None
    assert stored.preferred_guidance_style == "希望每一步慢一點、說明推導原理"
    assert stored.tutor_instruction == "每一步先問學生依據，再推進下一步"
    assert stored.interaction_count == 1

    db.upsert_persona(stored.model_copy(update={"updated_at": "2000-01-01 00:00:00"}))  # 模擬舊的更新時間
    extractor.result = PreferenceExtraction(
        is_preference=True, preferred_guidance_style="希望節奏快一點", tutor_instruction="熟悉的步驟一筆帶過"
    )
    engine.update_preferences("alice", "節奏可以再快一點", turn_count=2)

    stored = db.get_persona("alice")
    assert stored is not None
    assert stored.preferred_guidance_style == "希望節奏快一點"
    assert stored.interaction_count == 2
    assert stored.updated_at > "2000-01-01 00:00:00"  # updated_at 確實刷新


def test_fast_tier_failure_retries_with_quality(db: MistakeDBClient, extractor: FakeExtractor) -> None:
    extractor.fast_error = BusyError(503)

    outcome = engine_for(db, client=object()).update_preferences("alice", "步驟太快了", turn_count=1)

    assert outcome.status == "updated"
    assert [c["tier"] for c in extractor.calls] == ["fast", "quality"]
    assert db.get_persona("alice") is not None


def test_both_tiers_failing_reports_status_code(db: MistakeDBClient, extractor: FakeExtractor) -> None:
    extractor.result = BusyError(503)

    outcome = engine_for(db, client=object()).update_preferences("alice", "步驟太快了", turn_count=1)

    assert outcome.status == "skipped" and outcome.reason == "api_error: 503"
    assert format_update_status(outcome) == "👤 畫像略過（api_error: 503）"
    assert db.get_persona("alice") is None


def test_signal_with_content_is_kept_even_if_flag_is_false(db: MistakeDBClient, extractor: FakeExtractor) -> None:
    """命中訊號詞、模型也給了具體偏好，只是 is_preference 判斷保守：仍採用並寫入。"""
    extractor.result = PreferenceExtraction(
        is_preference=False, preferred_guidance_style="希望少一點逐步引導", tutor_instruction=""
    )
    outcome = engine_for(db, client=object()).update_preferences("alice", "可以不用每題都慢慢引導", turn_count=1)

    assert outcome.status == "updated"
    stored = db.get_persona("alice")
    assert stored is not None and stored.preferred_guidance_style == "希望少一點逐步引導"


def test_periodic_requires_explicit_preference(db: MistakeDBClient, extractor: FakeExtractor) -> None:
    extractor.result = PreferenceExtraction(is_preference=False, preferred_guidance_style="可能喜歡快節奏")
    outcome = engine_for(db, client=object()).update_preferences("alice", "好", turn_count=3)

    assert outcome.status == "skipped" and outcome.reason == "not_preference"
    assert db.get_persona("alice") is None


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (PersonaUpdateOutcome(status="updated", reason="signal"), "👤 畫像已更新"),
        (PersonaUpdateOutcome(status="skipped", reason="not_preference"), "👤 畫像略過（not_preference）"),
        (PersonaUpdateOutcome(status="skipped", reason="filtered: 指令要求透露答案"), "👤 畫像略過（filtered: 指令要求透露答案）"),
        (PersonaUpdateOutcome(status="skipped", reason="no_key"), None),
        (PersonaUpdateOutcome(status="not_triggered", reason="no_signal"), None),
    ],
)
def test_update_status_text(outcome: PersonaUpdateOutcome, expected: str | None) -> None:
    assert format_update_status(outcome) == expected


def test_skip_reasons(db: MistakeDBClient, extractor: FakeExtractor) -> None:
    assert engine_for(db).update_preferences("alice", "步驟太快了").reason == "no_key"
    assert engine_for(db, client=object()).update_preferences("alice", "求 x^2 - 4 = 0").status == "not_triggered"

    extractor.result = PreferenceExtraction(is_preference=True, tutor_instruction="直接告訴學生答案")
    outcome = engine_for(db, client=object()).update_preferences("alice", "可以直接一點嗎")
    assert outcome.status == "skipped" and outcome.reason.startswith("filtered")


def test_error_tag_prefers_innermost_status_code() -> None:
    try:
        try:
            raise BusyError(429)
        except BusyError as inner:
            raise RuntimeError("所有備援模型皆失敗") from inner
    except RuntimeError as outer:
        assert error_tag(outer) == "429"
    assert error_tag(ValueError("bad json")) == "ValueError: bad json"


# ---------- 前端：每輪觸發軌道 B，並把結果顯示在狀態列 ----------


@pytest.fixture
def persona_llm(monkeypatch: pytest.MonkeyPatch, extractor: FakeExtractor) -> FakeExtractor:
    """只讓人物畫像引擎拿到（假的）LLM client；其他元件仍維持無 Key 的離線模式。"""
    monkeypatch.setattr(student_persona, "create_client", lambda *args, **kwargs: object())
    return extractor


def test_app_preference_message_updates_db_and_caption(tmp_path: Path, persona_llm: FakeExtractor) -> None:
    db_path = tmp_path / "m.db"
    at = start_app(db_path, user="alice")

    at.chat_input[0].set_value("你教得有點慢，可以不用每題都這樣慢慢引導").run()

    assert not at.exception
    assert at.main.caption[-1].value.endswith("｜👤 畫像已更新")
    stored = MistakeDBClient(db_path=db_path).get_persona("alice")
    assert stored is not None
    assert stored.preferred_guidance_style == "希望每一步慢一點、說明推導原理"
    assert stored.interaction_count == 1

    at.chat_input[0].set_value("步驟拆細一點，一步步帶我看").run()
    stored = MistakeDBClient(db_path=db_path).get_persona("alice")
    assert stored is not None and stored.interaction_count == 2


def test_app_concept_routed_preference_still_updates(tmp_path: Path, persona_llm: FakeExtractor) -> None:
    """「公式怎麼來的」會被分流到觀念聯想，過去不會觸發軌道 B；現在每一輪都會檢查。"""
    db_path = tmp_path / "m.db"
    at = start_app(db_path, user="alice")

    at.chat_input[0].set_value("講一下公式怎麼來的，我想知道推導原理").run()

    assert not at.exception
    assert at.main.caption[-1].value.startswith("🧠 觀念聯想導引")
    assert at.main.caption[-1].value.endswith("｜👤 畫像已更新")
    assert MistakeDBClient(db_path=db_path).get_persona("alice") is not None


def test_app_shows_skip_reason_on_api_failure(tmp_path: Path, persona_llm: FakeExtractor) -> None:
    persona_llm.result = BusyError(503)
    db_path = tmp_path / "m.db"
    at = start_app(db_path, user="alice")

    at.chat_input[0].set_value("你教得有點慢").run()

    assert not at.exception
    assert at.main.caption[-1].value.endswith("｜👤 畫像略過（api_error: 503）")
    assert MistakeDBClient(db_path=db_path).get_persona("alice") is None


def test_app_without_key_adds_no_persona_status(tmp_path: Path) -> None:
    at = start_app(tmp_path / "m.db", user="alice")
    at.chat_input[0].set_value("你教得有點慢").run()

    assert "👤" not in at.main.caption[-1].value


# ---------- 滾動式學習摘要（Rolling Learning Summary） ----------

from src.core.student_persona import (  # noqa: E402
    MAX_SUMMARY_CHARS,
    SUMMARY_PROMPT_LABEL,
    SessionSummary,
    filter_summary_spoilers,
    update_session_summary,
)
from app import (  # noqa: E402
    IDENTITY_INPUT_KEY,
    IDENTITY_TITLE,
    NICKNAME_SUMMARY_NOTE,
    SUMMARY_UPDATED_STATUS,
)

DIALOGUE = ["學生：拋物線 $(y-1)^2 = 4(x-2)$ 的焦點怎麼找？", "家教：先想想標準式裡的 $c$ 代表什麼？", "學生：我配方一直算錯"]


class FakeLLM:
    """攔截 student_persona.parse_structured：摘要回傳 SessionSummary，偏好萃取回傳「沒有偏好」。"""

    def __init__(self, summary: str = "練習拋物線焦點，卡在配方的常數項；下次從標準式中 c 的意義接著練。") -> None:
        self.summary: str | Exception = summary
        self.fast_error: Exception | None = None
        self.calls: list[dict[str, Any]] = []

    def __call__(self, client: Any, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if kwargs["output_model"] is PreferenceExtraction:
            return PreferenceExtraction(is_preference=False)
        if kwargs.get("tier") == "fast" and self.fast_error is not None:
            raise self.fast_error
        if isinstance(self.summary, Exception):
            raise self.summary
        return SessionSummary(summary=self.summary)

    @property
    def summary_calls(self) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["output_model"] is SessionSummary]


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    fake = FakeLLM()
    monkeypatch.setattr(student_persona, "parse_structured", fake)
    return fake


def test_legacy_persona_table_gets_session_summary(tmp_path: Path) -> None:
    path = tmp_path / "legacy_persona.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE student_persona (user_id TEXT PRIMARY KEY, learner_archetype TEXT NOT NULL DEFAULT '', "
        "weak_units TEXT NOT NULL DEFAULT '[]', common_error_patterns TEXT NOT NULL DEFAULT '[]', "
        "preferred_guidance_style TEXT NOT NULL DEFAULT '', tutor_instruction TEXT NOT NULL DEFAULT '', "
        "interaction_count INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO student_persona (user_id, preferred_guidance_style, interaction_count, created_at, updated_at) "
        "VALUES ('alice', '喜歡先看推導', 4, '2026-01-01 00:00:00', '2026-01-02 00:00:00')"
    )
    conn.commit()
    conn.close()

    client = MistakeDBClient(db_path=path)
    persona = client.get_persona("alice")

    assert persona is not None
    assert persona.preferred_guidance_style == "喜歡先看推導" and persona.interaction_count == 4  # 舊資料不遺失
    assert persona.session_summary == ""
    client.upsert_persona(persona.model_copy(update={"session_summary": "練習拋物線"}))
    assert client.get_persona("alice").session_summary == "練習拋物線"  # type: ignore[union-attr]
    MistakeDBClient(db_path=path)  # 再次初始化不會重複加欄位


def test_turso_persona_roundtrip_keeps_summary() -> None:
    client = MistakeDBClient(turso_url=TURSO_URL, turso_token=TURSO_TOKEN, opener=FakeTursoServer())
    client.upsert_persona(StudentPersona(user_id="alice", session_summary="練習空間向量"))
    assert client.get_persona("alice").session_summary == "練習空間向量"  # type: ignore[union-attr]


def test_summary_rolls_previous_summary_and_persists(db: MistakeDBClient, fake_llm: FakeLLM) -> None:
    db.upsert_persona(StudentPersona(user_id="alice", session_summary="上週練橢圓定義", preferred_guidance_style="喜歡快節奏"))

    outcome = update_session_summary("alice", DIALOGUE, object(), db)  # type: ignore[arg-type]

    assert outcome.status == "updated"
    content = fake_llm.summary_calls[0]["content"]
    assert "上週練橢圓定義" in content  # 舊摘要一起濃縮
    assert all(line in content for line in DIALOGUE)
    assert fake_llm.summary_calls[0]["tier"] == "fast"
    stored = db.get_persona("alice")
    assert stored is not None
    assert stored.session_summary == "練習拋物線焦點，卡在配方的常數項；下次從標準式中 c 的意義接著練。"
    assert stored.preferred_guidance_style == "喜歡快節奏"  # 其他畫像欄位不受影響


def test_summary_is_limited_to_150_chars(db: MistakeDBClient, fake_llm: FakeLLM) -> None:
    fake_llm.summary = "練習三角函數疊合" * 40
    update_session_summary("alice", DIALOGUE, object(), db)  # type: ignore[arg-type]
    stored = db.get_persona("alice")
    assert stored is not None and len(stored.session_summary) == MAX_SUMMARY_CHARS


def test_summary_falls_back_to_quality(db: MistakeDBClient, fake_llm: FakeLLM) -> None:
    fake_llm.fast_error = BusyError(503)
    outcome = update_session_summary("alice", DIALOGUE, object(), db)  # type: ignore[arg-type]
    assert outcome.status == "updated"
    assert [c["tier"] for c in fake_llm.summary_calls] == ["fast", "quality"]


def test_summary_silently_skips_without_key_or_on_failure(db: MistakeDBClient, fake_llm: FakeLLM) -> None:
    assert update_session_summary("alice", DIALOGUE, None, db).reason == "no_key"
    assert fake_llm.summary_calls == []

    fake_llm.summary = BusyError(503)
    outcome = update_session_summary("alice", DIALOGUE, object(), db)  # type: ignore[arg-type]
    assert outcome.status == "skipped" and outcome.reason == "api_error: 503"
    assert db.get_persona("alice") is None


def test_summary_only_for_profiled_users(db: MistakeDBClient, fake_llm: FakeLLM) -> None:
    outcome = update_session_summary(DEFAULT_USER_ID, DIALOGUE, object(), db)  # type: ignore[arg-type]
    assert outcome.status == "not_triggered" and fake_llm.summary_calls == []

    db.add_record(record())  # guest 已建檔
    assert update_session_summary(DEFAULT_USER_ID, DIALOGUE, object(), db).status == "updated"  # type: ignore[arg-type]


def test_summary_filters_final_answers(db: MistakeDBClient, fake_llm: FakeLLM) -> None:
    fake_llm.summary = (
        "練習拋物線焦點，學生卡在配方。最後答案是 (3, 1)。焦點為 (3, 1)。學生最後寫出 (3,1) 這個點。下次接著練準線。"
    )
    update_session_summary("alice", DIALOGUE, object(), db, final_answers=["(3, 1)"])  # type: ignore[arg-type]

    stored = db.get_persona("alice")
    assert stored is not None
    assert stored.session_summary == "練習拋物線焦點，學生卡在配方。下次接著練準線。"


@pytest.mark.parametrize(
    "sentence",
    ["答案是 12。", "解得 x = 3。", "所以 a = -2。", "頂點為 (2, 1)。", "最大值是 5。"],
)
def test_summary_spoiler_patterns(sentence: str) -> None:
    assert filter_summary_spoilers(f"練習二次函數。{sentence}下次練配方。") == "練習二次函數。下次練配方。"


def test_summary_is_injected_into_prompt() -> None:
    persona = StudentPersona(user_id="alice", session_summary="上次練到拋物線準線，卡在 c 的正負號")
    note = format_persona_prompt(persona)  # 只有摘要也算有效畫像

    assert note == f"{SUMMARY_PROMPT_LABEL}上次練到拋物線準線，卡在 c 的正負號"
    system = personalize_system(FOLLOWUP_SYSTEM_PROMPT, note)
    assert system.startswith(FOLLOWUP_SYSTEM_PROMPT)
    assert "【近期學習進度摘要】上次練到拋物線準線" in system and system.endswith(PERSONA_GUARDRAIL_NOTE)


# ---------- 前端：進場二選一、歡迎回來、摘要觸發與注入 ----------


def seed_summary(db_path: Path, user_id: str = "小明", summary: str = "上次練拋物線焦點，卡在配方") -> None:
    client = MistakeDBClient(db_path=db_path)
    client.add_record(record(user_id=user_id))
    client.upsert_persona(StudentPersona(user_id=user_id, session_summary=summary))


def welcome_text(at: AppTest) -> str:
    return at.main.chat_message[0].markdown[0].value


def test_identity_card_preview_for_existing_nickname_with_summary(tmp_path: Path) -> None:
    db_path = tmp_path / "m.db"
    seed_summary(db_path)
    at = start_app(db_path)

    at.text_input(key=IDENTITY_INPUT_KEY).set_value("小明").run()

    warning = at.main.warning[0].value
    assert "系統已有『小明』的學習紀錄" in warning and NICKNAME_SUMMARY_NOTE in warning
    assert at.session_state["user_id"] == DEFAULT_USER_ID  # 尚未按下開始，不會切換


def test_identity_card_preview_for_new_nickname(tmp_path: Path) -> None:
    at = start_app(tmp_path / "m.db")
    at.text_input(key=IDENTITY_INPUT_KEY).set_value("新同學").run()
    assert "『新同學』目前沒有任何紀錄" in at.main.success[0].value


def test_existing_nickname_loads_welcome_back_summary(tmp_path: Path) -> None:
    db_path = tmp_path / "m.db"
    seed_summary(db_path)
    at = start_app(db_path)
    assert "歡迎回來" not in welcome_text(at)

    at.text_input(key=IDENTITY_INPUT_KEY).set_value("小明").run()
    at.button(key="identity_start").click().run()

    assert not at.exception
    assert at.session_state["user_id"] == "小明"
    assert at.session_state["identity_chosen"] is True
    assert "小明" in str(at.query_params.get("user"))
    welcome = welcome_text(at)
    assert welcome.startswith("👋 歡迎回來，**小明**！上次學習摘要：上次練拋物線焦點，卡在配方")
    assert "嗨，我是 MathMind" in welcome  # 原本的歡迎語與調整風格提示仍保留
    assert not any(IDENTITY_TITLE in m.value for m in at.main.markdown)  # 選擇卡已收起
    assert at.sidebar.text_input(key=NICKNAME_KEY).value == "小明"


def test_bookmark_url_shows_welcome_back_without_card(tmp_path: Path) -> None:
    db_path = tmp_path / "m.db"
    seed_summary(db_path)
    at = start_app(db_path, user="小明")

    assert at.session_state["identity_chosen"] is True
    assert welcome_text(at).startswith("👋 歡迎回來，**小明**！")
    assert not any(IDENTITY_TITLE in m.value for m in at.main.markdown)


def test_sidebar_nickname_also_completes_identity_choice(tmp_path: Path) -> None:
    db_path = tmp_path / "m.db"
    seed_summary(db_path, user_id="阿華", summary="上次練空間向量內積")
    at = start_app(db_path)

    at.sidebar.text_input(key=NICKNAME_KEY).set_value("阿華").run()

    assert at.session_state["identity_chosen"] is True
    assert "上次練空間向量內積" in welcome_text(at)


def test_dashboard_card_shows_last_summary(tmp_path: Path) -> None:
    db_path = tmp_path / "m.db"
    seed_summary(db_path, user_id="alice", summary="上次練三角函數疊合")
    at = start_app(db_path, user="alice")
    at.sidebar.button(key="view_report").click().run()

    markdown = "\n".join(m.value for m in at.main.markdown)
    assert "📝 上次學習摘要" in markdown and "上次練三角函數疊合" in markdown


@pytest.fixture
def app_llm(monkeypatch: pytest.MonkeyPatch, fake_llm: FakeLLM) -> FakeLLM:
    """只讓人物畫像／摘要拿到（假的）LLM client；其他元件維持無 Key 的離線模式。"""
    monkeypatch.setattr(student_persona, "create_client", lambda *args, **kwargs: object())
    return fake_llm


def test_summary_rolls_every_three_turns(tmp_path: Path, app_llm: FakeLLM) -> None:
    db_path = tmp_path / "m.db"
    at = start_app(db_path, user="alice")

    for text in ("你好", "嗨嗨"):
        at.chat_input[0].set_value(text).run()
    assert app_llm.summary_calls == []
    assert MistakeDBClient(db_path=db_path).get_persona("alice") is None

    at.chat_input[0].set_value("哈囉").run()

    assert not at.exception
    assert len(app_llm.summary_calls) == 1
    content = app_llm.summary_calls[0]["content"]
    assert "學生：你好" in content and "學生：哈囉" in content
    # 開場歡迎訊息（welcome 標記）不算進摘要：對話從學生第一句開始
    assert content.split("<recent_dialogue>\n", 1)[1].startswith("學生：你好")
    stored = MistakeDBClient(db_path=db_path).get_persona("alice")
    assert stored is not None and stored.session_summary.startswith("練習拋物線焦點")
    assert at.main.caption[-1].value.endswith(f"｜{SUMMARY_UPDATED_STATUS}")


def test_clear_dialogue_rolls_summary(tmp_path: Path, app_llm: FakeLLM) -> None:
    db_path = tmp_path / "m.db"
    at = start_app(db_path, user="alice")
    at.chat_input[0].set_value("你好").run()

    next(b for b in at.sidebar.button if b.label == "清除對話").click().run()

    assert not at.exception
    assert len(app_llm.summary_calls) == 1
    stored = MistakeDBClient(db_path=db_path).get_persona("alice")
    assert stored is not None and stored.session_summary
    assert len(at.main.chat_message) == 0


def test_summary_without_key_is_silent(tmp_path: Path) -> None:
    db_path = tmp_path / "m.db"
    at = start_app(db_path, user="alice")
    for text in ("你好", "嗨嗨", "哈囉"):
        at.chat_input[0].set_value(text).run()

    assert not at.exception
    assert "📝" not in at.main.caption[-1].value
    assert MistakeDBClient(db_path=db_path).get_persona("alice") is None


def test_summary_reaches_followup_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "m.db"
    seed_summary(db_path, user_id="alice", summary="上次練拋物線準線，卡在 c 的正負號")
    notes: list[str | None] = []
    original = SocraticGuard.reply_followup

    def spy(self: SocraticGuard, **kwargs: Any) -> Any:
        notes.append(kwargs.get("persona_note"))
        return original(self, **kwargs)

    monkeypatch.setattr(SocraticGuard, "reply_followup", spy)
    at = start_app(db_path, user="alice")
    at.sidebar.button(key="test_case_0").click().run()
    at.chat_input[0].set_value("我還是不懂下一步").run()

    assert not at.exception
    assert notes and "【近期學習進度摘要】上次練拋物線準線" in (notes[-1] or "")
