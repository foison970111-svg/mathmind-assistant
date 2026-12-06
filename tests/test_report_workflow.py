import sqlite3
from pathlib import Path

import pytest

from src.core.ocr_engine import OCREngine
from src.workflows.diagnosis.path_analyzer import ErrorType, ThinkingEntry
from src.workflows.diagnosis.workflow import DiagnosisWorkflow
from src.workflows.report.analytics import EMPTY_RECOMMENDATION, ERROR_ADVICE_MAP
from src.workflows.report.db_client import MistakeRecord
from src.workflows.report.workflow import (
    DEFAULT_CATEGORY,
    ERROR_TYPE_LABELS,
    MISSING_QUESTION,
    STRATEGY_LABELS,
    ReportWorkflow,
    _snippet,
)

PARABOLA = r"已知拋物線 $(y-1)^2 = 4(x-2)$，求其焦點與準線"


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "report.db"


@pytest.fixture
def workflow(db_path: Path) -> ReportWorkflow:
    return ReportWorkflow(db_path=str(db_path))


def raw_rows(db_path: Path) -> list[tuple[str, str, str]]:
    """直接讀 SQLite，確認實際寫入的內容。"""
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT error_type, strategy_used, concept_category FROM mistake_records ORDER BY id").fetchall()
    conn.close()
    return rows


# ---------- 標籤一致性 ----------


def test_labels_match_diagnosis_and_advice() -> None:
    assert set(ERROR_TYPE_LABELS) == {e.value for e in ErrorType}
    assert set(STRATEGY_LABELS) == {t.value for t in ThinkingEntry}
    assert set(ERROR_TYPE_LABELS.values()) == set(ERROR_ADVICE_MAP)
    assert set(STRATEGY_LABELS.values()) == {"從目標出發", "從條件出發", "從定義出發"}


@pytest.mark.parametrize(
    ("raw", "label"),
    [
        (ErrorType.CALCULATION_ERROR, "計算錯誤"),
        ("suboptimal_path", "繞遠路"),
        (" missing_condition ", "少用條件"),
        ("方向錯誤", "方向錯誤"),
    ],
)
def test_normalize_error_type(raw: ErrorType | str, label: str) -> None:
    assert ReportWorkflow.normalize_error_type(raw) == label


@pytest.mark.parametrize(
    ("raw", "label"),
    [(ThinkingEntry.GOAL_DRIVEN, "從目標出發"), ("condition_driven", "從條件出發"), ("從定義出發", "從定義出發")],
)
def test_normalize_strategy(raw: ThinkingEntry | str, label: str) -> None:
    assert ReportWorkflow.normalize_strategy(raw) == label


@pytest.mark.parametrize("bad", ["", "  ", "typo_error", "粗心"])
def test_unknown_labels_are_rejected(workflow: ReportWorkflow, bad: str) -> None:
    """未知或空白的錯因不可寫入，避免污染弱點統計。"""
    with pytest.raises(ValueError):
        workflow.archive_and_report(PARABOLA, error_type=bad, strategy_used="goal_driven")
    with pytest.raises(ValueError):
        workflow.archive_and_report(PARABOLA, error_type="calculation_error", strategy_used=bad)
    assert workflow.db_client.count_records() == 0


# ---------- 單元推斷 ----------


@pytest.mark.parametrize(
    ("question", "category"),
    [
        (PARABOLA, "二次曲線"),
        ("某商品價格滿足 $x^2 + p^2 = 100$，已知 dp/dt = 2，求 dx/dt", "微積分"),
        ("求 $f(x) = x^3 - 3x$ 的微分", "微積分"),
        ("求兩平面的法向量", "空間向量"),
        ("求矩陣 $A$ 的特徵值", "矩陣與線性變換"),
        (r"化簡 $\sin^2\theta + \cos^2\theta$", "三角函數"),
        ("擲骰子的期望值", "機率與統計"),
        ("今天的作業", DEFAULT_CATEGORY),
    ],
)
def test_infer_concept_category(workflow: ReportWorkflow, question: str, category: str) -> None:
    assert workflow.infer_concept_category(question) == category


# ---------- archive_and_report ----------


def test_archive_converts_enums_and_writes_sqlite(workflow: ReportWorkflow, db_path: Path) -> None:
    result = workflow.archive_and_report(
        PARABOLA, error_type="calculation_error", strategy_used="definition_driven", draft_latex=" $4x = y^2 $ "
    )

    saved = result.saved_record
    assert saved is not None and saved.id == 1
    assert saved.error_type == "計算錯誤"
    assert saved.strategy_used == "從定義出發"
    assert saved.concept_category == "二次曲線"
    assert saved.draft_latex == "$4x = y^2 $"
    assert raw_rows(db_path) == [("計算錯誤", "從定義出發", "二次曲線")]


def test_archive_markdown_contains_receipt_and_cumulative_stats(workflow: ReportWorkflow) -> None:
    workflow.archive_and_report(PARABOLA, "calculation_error", "definition_driven")
    workflow.archive_and_report("求 $x^2$ 的微分", "calculation_error", "goal_driven")
    result = workflow.archive_and_report("求拋物線準線", "suboptimal_path", "definition_driven")

    md = result.formatted_markdown
    assert "### ✅ 錯題已成功歸檔至數甲病歷庫" in md
    assert "**病歷編號**：`#3` ｜ **所屬單元**：`二次曲線`" in md
    assert "**診斷錯因**：`繞遠路` ｜ **建議切入點**：`從定義出發`" in md
    assert "### 📊 數甲個人錯題弱點分析報告（累計 3 題）" in md
    assert "- **計算錯誤**：2 題（67%）" in md
    assert "- **繞遠路**：1 題（33%）" in md
    assert "- **二次曲線**：2 題（67%）" in md
    assert "- **微積分**：1 題（33%）" in md
    assert "頭號盲點（計算錯誤，累計 2 次）" in md
    assert "#### 4. 整體學習建議與優先著手順序" in md
    assert "#### 5. 最近歸檔錯題紀錄" in md

    assert result.summary.total_mistakes == 3
    assert [r.id for r in result.recent_records] == [3, 2, 1]


def test_archive_respects_explicit_category(workflow: ReportWorkflow) -> None:
    result = workflow.archive_and_report(PARABOLA, "direction_error", "goal_driven", concept_category=" 自訂單元 ")
    assert result.saved_record.concept_category == "自訂單元"


def test_archive_blank_question(workflow: ReportWorkflow) -> None:
    result = workflow.archive_and_report("   ", "direction_error", "goal_driven")
    assert result.saved_record.question_text == MISSING_QUESTION
    assert result.saved_record.concept_category == DEFAULT_CATEGORY


# ---------- archive_diagnosis ----------


def test_archive_diagnosis_from_text_input(workflow: ReportWorkflow) -> None:
    diagnosis = DiagnosisWorkflow().run(question_text=PARABOLA, draft_text=r"$4x = y^2 - 2y + 9$")
    result = workflow.archive_diagnosis(diagnosis)

    saved = result.saved_record
    assert saved.question_text == PARABOLA
    assert saved.draft_latex == r"$4x = y^2 - 2y + 9$"
    assert saved.error_type == ERROR_TYPE_LABELS[diagnosis.diagnosis.error_type.value]
    assert saved.strategy_used == STRATEGY_LABELS[diagnosis.diagnosis.thinking_entry.value]
    assert saved.concept_category == "二次曲線"


def test_archive_diagnosis_from_ocr_stores_text_once(workflow: ReportWorkflow) -> None:
    ocr = OCREngine._mock_result()
    result = workflow.archive_diagnosis(DiagnosisWorkflow().run(ocr_result=ocr))

    assert result.saved_record.question_text == ocr.latex_text
    assert result.saved_record.draft_latex == ""


def test_archive_diagnosis_chat_without_question_uses_student_text(workflow: ReportWorkflow) -> None:
    result = workflow.archive_diagnosis(DiagnosisWorkflow().run(draft_text="拋物線焦點我算不出來"))
    assert result.saved_record.question_text == "拋物線焦點我算不出來"
    assert result.saved_record.draft_latex == ""


# ---------- generate_report ----------


def test_generate_report_empty_db(workflow: ReportWorkflow) -> None:
    result = workflow.generate_report()

    assert result.saved_record is None
    assert result.recent_records == []
    assert result.summary.total_mistakes == 0
    assert "累計 0 題" in result.formatted_markdown
    assert EMPTY_RECOMMENDATION in result.formatted_markdown
    assert "✅ 錯題已成功歸檔" not in result.formatted_markdown
    assert workflow.db_client.count_records() == 0


def test_generate_report_with_records_does_not_add(workflow: ReportWorkflow) -> None:
    for _ in range(2):
        workflow.archive_and_report(PARABOLA, "missing_condition", "condition_driven")

    result = workflow.generate_report()

    assert workflow.db_client.count_records() == 2
    assert result.saved_record is None
    assert result.summary.total_mistakes == 2
    assert "累計 2 題" in result.formatted_markdown
    assert "- **少用條件**：2 題（100%）" in result.formatted_markdown
    assert "✅ 錯題已成功歸檔" not in result.formatted_markdown


def test_report_covers_all_records_and_shows_recent_five(workflow: ReportWorkflow) -> None:
    """統計須涵蓋全部紀錄（不受預設查詢筆數限制），最近紀錄只列 5 筆。"""
    for i in range(105):
        workflow.db_client.add_record(
            MistakeRecord(question_text=f"第 {i} 題", error_type="計算錯誤", strategy_used="從目標出發")
        )

    result = workflow.generate_report()

    assert result.summary.total_mistakes == 105
    assert [r.question_text for r in result.recent_records] == [f"第 {i} 題" for i in range(104, 99, -1)]


# ---------- 題目摘要 ----------


def test_snippet_short_text_unchanged() -> None:
    assert _snippet("求 $x$\n的值") == "求 $x$ 的值"


def test_snippet_does_not_cut_inside_latex() -> None:
    """第 45 字落在公式中間時，整段公式捨去，不留下未閉合的 `$`。"""
    text = "已知拋物線方程式的標準式如下，請求出它的焦點坐標與準線方程式：$(y-1)^2 = 4(x-2)$"
    assert text[:45].count("$") == 1  # 確認確實截在公式中間
    assert _snippet(text) == "已知拋物線方程式的標準式如下，請求出它的焦點坐標與準線方程式：..."
