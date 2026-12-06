import sqlite3
from pathlib import Path

import pytest

from src.workflows.diagnosis.workflow import ERROR_TYPE_LABELS, THINKING_ENTRY_LABELS
from src.workflows.report.analytics import (
    DEFAULT_ERROR_ADVICE,
    EMPTY_RECOMMENDATION,
    ERROR_ADVICE_MAP,
    MistakeAnalytics,
)
from src.workflows.report.db_client import DEFAULT_DB_PATH, PROJECT_ROOT, MistakeDBClient, MistakeRecord


@pytest.fixture
def db(tmp_path: Path) -> MistakeDBClient:
    return MistakeDBClient(tmp_path / "test.db")


def make_record(
    error_type: str = "計算錯誤",
    category: str = "二次曲線",
    strategy: str = "從定義出發",
    question: str = r"求拋物線 $(y-1)^2 = 4(x-2)$ 的焦點",
) -> MistakeRecord:
    return MistakeRecord(
        question_text=question,
        draft_latex=r"$4x = y^2 - 2y + 9$",
        error_type=error_type,
        strategy_used=strategy,
        concept_category=category,
    )


# ---------- MistakeDBClient ----------


def test_default_db_path_is_project_data_dir() -> None:
    assert DEFAULT_DB_PATH == PROJECT_ROOT / "data" / "mathmind_mistakes.db"
    assert (PROJECT_ROOT / "app.py").exists()


def test_creates_db_file_and_parent_dirs(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "dir" / "mistakes.db"
    MistakeDBClient(db_path)
    assert db_path.exists()


def test_empty_db(db: MistakeDBClient) -> None:
    assert db.count_records() == 0
    assert db.list_records() == []


def test_add_record_returns_copy_with_id(db: MistakeDBClient) -> None:
    record = make_record()
    saved = db.add_record(record)

    assert saved.id == 1
    assert record.id is None  # 不修改傳入的物件
    assert saved.model_dump(exclude={"id"}) == record.model_dump(exclude={"id"})


def test_round_trip_preserves_fields(db: MistakeDBClient) -> None:
    saved = db.add_record(make_record())
    assert db.list_records() == [saved]


def test_list_records_newest_first(db: MistakeDBClient) -> None:
    saved = [db.add_record(make_record(question=f"第 {i} 題")) for i in range(3)]

    records = db.list_records()

    assert [r.id for r in records] == [3, 2, 1]
    assert [r.question_text for r in records] == ["第 2 題", "第 1 題", "第 0 題"]
    assert records == saved[::-1]


def test_list_records_limit(db: MistakeDBClient) -> None:
    for i in range(5):
        db.add_record(make_record(question=f"第 {i} 題"))
    assert [r.id for r in db.list_records(limit=2)] == [5, 4]


def test_count_records(db: MistakeDBClient) -> None:
    for _ in range(4):
        db.add_record(make_record())
    assert db.count_records() == 4


def test_data_persists_across_clients(tmp_path: Path) -> None:
    db_path = tmp_path / "persist.db"
    MistakeDBClient(db_path).add_record(make_record())
    assert MistakeDBClient(db_path).count_records() == 1


def test_connections_are_closed(tmp_path: Path) -> None:
    """操作後連線必須關閉；Windows 上未關閉的連線會鎖住檔案而無法刪除。"""
    db_path = tmp_path / "closed.db"
    client = MistakeDBClient(db_path)
    client.add_record(make_record())
    client.list_records()
    client.count_records()

    db_path.unlink()
    assert not db_path.exists()


def test_failed_write_is_rolled_back(db: MistakeDBClient) -> None:
    with pytest.raises(sqlite3.Error), db._connect() as conn:
        conn.execute(
            "INSERT INTO mistake_records (created_at, question_text, error_type, strategy_used) VALUES ('t', 'q', 'e', 's')"
        )
        conn.execute("INSERT INTO no_such_table VALUES (1)")
    assert db.count_records() == 0


# ---------- MistakeAnalytics ----------


def test_summarize_empty() -> None:
    summary = MistakeAnalytics().summarize([])

    assert summary.total_mistakes == 0
    assert summary.error_type_counts == {}
    assert summary.category_counts == {}
    assert summary.strategy_counts == {}
    assert summary.top_error_type is None
    assert summary.weakest_category is None
    assert summary.study_recommendations == [EMPTY_RECOMMENDATION]


def test_summarize_counts_and_weaknesses(db: MistakeDBClient) -> None:
    for error_type, category, strategy in [
        ("計算錯誤", "二次曲線", "從定義出發"),
        ("計算錯誤", "微積分", "從目標出發"),
        ("計算錯誤", "二次曲線", "從定義出發"),
        ("繞遠路", "二次曲線", "從條件出發"),
        ("少用條件", "空間向量", "從條件出發"),
    ]:
        db.add_record(make_record(error_type=error_type, category=category, strategy=strategy))

    summary = MistakeAnalytics().summarize(db.list_records())

    assert summary.total_mistakes == 5
    assert summary.error_type_counts == {"計算錯誤": 3, "繞遠路": 1, "少用條件": 1}
    assert summary.category_counts == {"二次曲線": 3, "微積分": 1, "空間向量": 1}
    assert summary.strategy_counts == {"從定義出發": 2, "從目標出發": 1, "從條件出發": 2}
    assert summary.top_error_type == "計算錯誤"
    assert summary.weakest_category == "二次曲線"

    blind_spot, weak_unit = summary.study_recommendations
    assert "頭號盲點（計算錯誤，累計 3 次）" in blind_spot
    assert ERROR_ADVICE_MAP["計算錯誤"] in blind_spot
    assert "重點補強單元（二次曲線，累計 3 題）" in weak_unit


def test_summarize_tie_prefers_most_recent(db: MistakeDBClient) -> None:
    """次數相同時，以 list_records()（新到舊）中最先出現者，也就是最近一次的錯因為準。"""
    db.add_record(make_record(error_type="繞遠路", category="微積分"))
    db.add_record(make_record(error_type="方向錯誤", category="空間向量"))

    summary = MistakeAnalytics().summarize(db.list_records())

    assert summary.top_error_type == "方向錯誤"
    assert summary.weakest_category == "空間向量"


def test_summarize_unknown_error_type_uses_default_advice() -> None:
    summary = MistakeAnalytics().summarize([make_record(error_type="其他")])
    assert DEFAULT_ERROR_ADVICE in summary.study_recommendations[0]


def test_advice_covers_all_diagnosis_error_labels() -> None:
    """病歷庫的錯因建議須涵蓋診斷 Workflow 產生的全部錯因標籤。"""
    assert set(ERROR_ADVICE_MAP) == set(ERROR_TYPE_LABELS.values())
    assert len(THINKING_ENTRY_LABELS) == 3
