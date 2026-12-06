"""自選「錯因 × 單元」即時生成練習題、答錯判定與錯題歸檔。"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import sympy as sp

from src.workflows.diagnosis.math_text import INLINE_MATH_SPACING_RULE
from src.workflows.diagnosis.socratic_guard import leaks_final_answer
from src.workflows.report.custom_practice import (
    FALLBACK_COMBO_BANK,
    MATH_UNITS,
    PRACTICE_RECORD_PREFIX,
    STRATEGY_LABELS,
    ComboProblemGenerator,
    LLMGeneratedProblem,
    archive_failed_practice_problem,
    fallback_problem,
    generate_combo_practice_problem,
    judge_practice_mistake,
    to_practice_question,
)
from src.workflows.report.db_client import MistakeDBClient
from src.workflows.report.practice import ERROR_LABELS, TRAP_BY_COMBO, UNIT_VARIANTS, build_practice_set
from src.workflows.report.analytics import MistakeAnalytics
from src.workflows.report.db_client import MistakeRecord

ALL_COMBOS = [(e, u) for e in ERROR_LABELS for u in MATH_UNITS]


# ---------- 保底題庫 ----------


def test_fallback_bank_answers_are_correct() -> None:
    """保底題庫的答案逐題以 SymPy 驗算（temp.py 原本的向量題答案 23/2 是錯的，正確為 -23）。"""
    x, t = sp.symbols("x t")
    # (y-2)^2 = -8(x+1)：頂點 (-1, 2)、4c = -8 → 焦點 (h + c, k)
    h, k, c = -1, 2, sp.Rational(-8, 4)
    assert (h + c, k) == (-3, 2)
    # ∫_0^2 (x^2 - 2x) dx
    assert sp.integrate(x**2 - 2 * x, (x, 0, 2)) == sp.Rational(-4, 3)
    # (a+b)·(a-2b) = |a|^2 - a·b - 2|b|^2 = 0，|a| = 3、|b| = 4
    assert sp.solve(9 - t - 2 * 16, t) == [-23]
    # a / sin A = 2R
    assert sp.Rational(6) / sp.sin(sp.pi / 6) / 2 == 6

    assert FALLBACK_COMBO_BANK[("方向錯誤", "二次曲線")].reference_answer == "(-3, 2)"
    assert FALLBACK_COMBO_BANK[("計算錯誤", "微積分")].reference_answer == r"-\frac{4}{3}"
    assert FALLBACK_COMBO_BANK[("少用條件", "空間向量")].reference_answer == "-23"
    assert FALLBACK_COMBO_BANK[("繞遠路", "三角函數")].reference_answer == "R = 6"


@pytest.mark.parametrize(("error", "unit"), ALL_COMBOS)
def test_every_combo_has_a_real_problem_without_spoiler(error: str, unit: str) -> None:
    problem = fallback_problem(error, unit)

    assert problem.error_type == error and problem.unit == unit
    assert problem.reference_answer  # 每題都有可比對的答案（不再是空泛的通用模板）
    assert problem.strategy_label in STRATEGY_LABELS
    shown = f"{problem.question_text}\n{problem.strategy}\n{problem.trap_hint}"
    assert not leaks_final_answer(shown, problem.reference_answer)


def test_fallback_order() -> None:
    assert fallback_problem("少用條件", "空間向量").source == "fallback_bank"
    assert fallback_problem("少用條件", "微積分").source == "curated_trap"
    assert fallback_problem("少用條件", "微積分").question_text == TRAP_BY_COMBO[("少用條件", "微積分")].prompt
    variant = fallback_problem("繞遠路", "機率與統計")
    assert variant.source == "unit_variant"
    assert variant.question_text == UNIT_VARIANTS["機率與統計"].prompt
    assert "「繞遠路」" in variant.trap_hint  # 補上該錯因的提醒


@pytest.mark.parametrize(("error", "unit"), [("粗心", "微積分"), ("計算錯誤", "綜合單元")])
def test_invalid_combo_rejected(error: str, unit: str) -> None:
    with pytest.raises(ValueError):
        fallback_problem(error, unit)


def test_problem_id_is_stable_per_problem() -> None:
    assert fallback_problem("少用條件", "空間向量").problem_id == fallback_problem("少用條件", "空間向量").problem_id
    assert fallback_problem("少用條件", "空間向量").problem_id != fallback_problem("計算錯誤", "微積分").problem_id


# ---------- LLM 出題 ----------


class FakeClaude:
    def __init__(self, output: LLMGeneratedProblem | None = None, error: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []

        def parse(**kwargs: Any) -> SimpleNamespace:
            self.calls.append(kwargs)
            if error is not None:
                raise error
            return SimpleNamespace(stop_reason="end_turn", stop_details=None, parsed_output=output)

        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=parse))


def generator_with(client: FakeClaude) -> ComboProblemGenerator:
    generator = ComboProblemGenerator()
    generator.client = client
    return generator


LLM_PROBLEM = LLMGeneratedProblem(
    question_text=r"已知 $\sin\theta = \frac{3}{5}$ 且 $\theta$ 在第二象限，求 $\cos\theta$。",
    suggested_strategy="從條件出發",
    trap_hint="第二象限的餘弦值是正還是負？",
    reference_answer=r"-\frac{4}{5}",
)


def test_without_key_uses_fallback() -> None:
    assert generate_combo_practice_problem("少用條件", "空間向量").source == "fallback_bank"


def test_llm_generated_problem() -> None:
    client = FakeClaude(LLM_PROBLEM)
    problem = generate_combo_practice_problem("少用條件", "三角函數", generator_with(client))

    assert problem.source == "llm"
    assert problem.question_text == LLM_PROBLEM.question_text
    assert problem.strategy_label == "從條件出發"
    assert problem.reference_answer == r"-\frac{4}{5}"

    call = client.calls[0]
    assert call["output_format"] is LLMGeneratedProblem
    assert call["messages"][0]["content"] == "<error_type>少用條件</error_type>\n<unit>三角函數</unit>"
    assert INLINE_MATH_SPACING_RULE in call["system"]


@pytest.mark.parametrize(
    "client",
    [
        FakeClaude(error=RuntimeError("API 逾時")),
        FakeClaude(LLM_PROBLEM.model_copy(update={"trap_hint": r"答案是 $-\frac{4}{5}$"})),  # 提示透露答案
        FakeClaude(LLM_PROBLEM.model_copy(update={"question_text": "  "})),
    ],
)
def test_unusable_llm_output_falls_back(client: FakeClaude) -> None:
    problem = generate_combo_practice_problem("繞遠路", "三角函數", generator_with(client))
    assert problem.source == "fallback_bank"


# ---------- 轉為作答題目 ----------


def test_to_practice_question() -> None:
    question = to_practice_question(fallback_problem("少用條件", "空間向量"))

    assert question.kind == "custom_combo"
    assert question.title == "自選組合練習｜少用條件 × 空間向量"
    assert question.final_answer == "-23"
    assert (question.target_error, question.target_category) == ("少用條件", "空間向量")
    assert question.strategy_label == "從條件出發"
    assert question.problem_id is not None
    assert "條件" in question.check_keywords


# ---------- 答錯判定 ----------


@pytest.mark.parametrize(
    ("answer", "draft", "mistake"),
    [
        (r"$\vec{a} \cdot \vec{b} = \frac{23}{2}$", "", True),  # 寫出錯誤結果
        ("我算出來是 23", "", True),
        ("-23", "", False),  # 答對
        (r"$\vec{a} \cdot \vec{b} = -23$", "", False),
        ("我的草稿在圖片裡", r"$\vec{a} \cdot \vec{b} = -23$", False),  # 草稿中答對
        ("我的草稿在圖片裡", r"$9 + 16 = 0$", True),  # 草稿中答錯
        ("答案是什麼？", "", False),  # 提問不算作答
        ("直接給我答案", "", False),
        ("我不會", "", False),
    ],
)
def test_judge_practice_mistake(answer: str, draft: str, mistake: bool) -> None:
    question = to_practice_question(fallback_problem("少用條件", "空間向量"))
    assert judge_practice_mistake(question, answer, draft) is mistake


def test_judge_without_reference_answer_never_mistake() -> None:
    question = to_practice_question(fallback_problem("少用條件", "空間向量")).model_copy(update={"final_answer": None})
    assert not judge_practice_mistake(question, "x = 5")


# ---------- 歸檔 ----------


def test_archive_failed_practice_problem(tmp_path: Path) -> None:
    db = MistakeDBClient(tmp_path / "practice.db")
    question = to_practice_question(fallback_problem("少用條件", "空間向量"))
    archived: set[str] = set()

    record = archive_failed_practice_problem(question, r"$\vec{a} \cdot \vec{b} = \frac{23}{2}$", db, archived)

    assert record is not None and record.id == 1
    assert record.question_text == PRACTICE_RECORD_PREFIX + question.prompt
    assert record.draft_latex == r"$\vec{a} \cdot \vec{b} = \frac{23}{2}$"  # 錯誤作答確實寫入（非 student_draft）
    assert (record.error_type, record.concept_category, record.strategy_used) == ("少用條件", "空間向量", "從條件出發")
    assert archived == {question.problem_id}

    # 同一題不重複寫入
    assert archive_failed_practice_problem(question, "再錯一次", db, archived) is None
    assert db.count_records() == 1


def test_archived_practice_feeds_weakness_report(tmp_path: Path) -> None:
    db = MistakeDBClient(tmp_path / "practice.db")
    question = to_practice_question(fallback_problem("少用條件", "空間向量"))
    archive_failed_practice_problem(question, "23/2", db, set())

    summary = MistakeAnalytics().summarize(db.list_records())
    assert summary.error_type_counts == {"少用條件": 1}
    assert summary.category_counts == {"空間向量": 1}


def test_bank_practice_questions_are_not_archived(tmp_path: Path) -> None:
    db = MistakeDBClient(tmp_path / "practice.db")
    records = [MistakeRecord(question_text="q", error_type="計算錯誤", strategy_used="從定義出發", concept_category="二次曲線")]
    bank_question = build_practice_set(MistakeAnalytics().summarize(records)).questions[0]

    assert archive_failed_practice_problem(bank_question, "錯", db, set()) is None
    assert db.count_records() == 0
