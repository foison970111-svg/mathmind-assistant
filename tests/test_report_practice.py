"""弱點報告：整體學習建議、多題組合相似題、作答檢核與優化狀態標示。"""

import pytest

from src.workflows.diagnosis.socratic_guard import leaks_final_answer
from src.workflows.report.analytics import (
    CONCEPT_SITUATION,
    MIN_RECORDS_FOR_PLAN,
    STUCK_SITUATION,
    MistakeAnalytics,
    WeaknessSummary,
)
from src.workflows.report.db_client import MistakeRecord
from src.workflows.report.practice import (
    COMBO_SCENARIOS,
    DEFAULT_COMBO,
    ERROR_LABELS,
    TRAP_BY_COMBO,
    TRAP_BY_ERROR,
    UNIT_VARIANTS,
    PracticeQuestion,
    build_practice_set,
    combo_status_grid,
    evaluate_practice,
    generic_unit_variant,
    section_statuses,
)
from src.workflows.report.workflow import format_markdown


def summarize(rows: list[tuple[str, str, str]]) -> WeaknessSummary:
    """rows：(錯因, 切入點, 單元)，依「新到舊」排列（同 list_records）。"""
    records = [
        MistakeRecord(question_text=f"第 {i} 題", error_type=e, strategy_used=s, concept_category=c)
        for i, (e, s, c) in enumerate(rows)
    ]
    return MistakeAnalytics().summarize(records)


THREE_RECORDS = [
    ("計算錯誤", "從定義出發", "二次曲線"),
    ("計算錯誤", "從目標出發", "微積分"),
    ("少用條件", "從定義出發", "二次曲線"),
]


# ---------- 整體學習建議 ----------


def test_learning_plan_absent_without_records() -> None:
    summary = MistakeAnalytics().summarize([])
    assert summary.learning_plan is None
    assert build_practice_set(summary) is None


def test_learning_plan_strengths_blockers_and_priorities() -> None:
    plan = summarize(THREE_RECORDS).learning_plan

    assert plan is not None and plan.data_sufficient
    assert "「計算錯誤」" in plan.overall and "「二次曲線」" in plan.overall
    # 卡點依次數排序，並含最弱單元
    assert plan.blockers[0] == "計算錯誤：累計 2 次（67%）"
    assert plan.blockers[1] == "少用條件：累計 1 次（33%）"
    assert plan.blockers[-1].startswith("單元「二次曲線」")
    # 沒出現過的錯因列為優勢
    assert [s.split("：")[0] for s in plan.strengths] == ["繞遠路", "方向錯誤"]
    # 優先順序：依錯因次數 → 卡住時的切入點 → 單元觀念補強
    situations = [step.situation for step in plan.priorities]
    assert situations == ["動筆計算與化簡時", "讀題與條件檢核時", STUCK_SITUATION, CONCEPT_SITUATION]
    assert "從定義出發" in plan.priorities[2].action
    assert "二次曲線" in plan.priorities[3].action


def test_learning_plan_when_all_errors_present_names_steadiest() -> None:
    rows = [
        ("計算錯誤", "從定義出發", "微積分"),
        ("計算錯誤", "從定義出發", "微積分"),
        ("繞遠路", "從目標出發", "微積分"),
        ("少用條件", "從條件出發", "微積分"),
        ("少用條件", "從條件出發", "微積分"),
        ("方向錯誤", "從目標出發", "微積分"),
    ]
    plan = summarize(rows).learning_plan
    assert len(plan.strengths) == 1
    assert "佔比最低" in plan.strengths[0]


def test_learning_plan_marks_small_samples() -> None:
    plan = summarize(THREE_RECORDS[:2]).learning_plan
    assert plan is not None and not plan.data_sufficient


def test_report_markdown_includes_learning_plan() -> None:
    summary = summarize(THREE_RECORDS)
    md = format_markdown(None, summary, [])
    assert "#### 4. 整體學習建議與優先著手順序" in md
    assert "**🪜 不同情境的優先著手順序**" in md
    assert "1. **動筆計算與化簡時**" in md


# ---------- 題庫完整性與防劇透 ----------

ALL_TEMPLATES = [
    *TRAP_BY_COMBO.values(),
    *TRAP_BY_ERROR.values(),
    *UNIT_VARIANTS.values(),
    *COMBO_SCENARIOS.values(),
    generic_unit_variant("綜合單元"),
]


@pytest.mark.parametrize("template", ALL_TEMPLATES, ids=lambda t: t.prompt[:20])
def test_templates_never_reveal_their_answer(template: object) -> None:
    shown = f"{template.prompt}\n{template.strategy}\n{template.hint}"
    assert not leaks_final_answer(shown, template.final_answer)
    assert template.check_keywords


def test_no_template_reveals_another_templates_answer() -> None:
    """相似題會同頁並列，任一題的題目／策略／提示都不可透露另一題的答案。"""
    shown_texts = [f"{t.prompt}\n{t.strategy}\n{t.hint}" for t in ALL_TEMPLATES]
    for template in ALL_TEMPLATES:
        if template.final_answer is None:
            continue
        for shown in shown_texts:
            assert not leaks_final_answer(shown, template.final_answer), (template.final_answer, shown[:40])


def test_templates_have_no_stray_control_characters() -> None:
    """LaTeX 字串若漏加 r 前綴，\\t、\\b 等會變成控制字元。"""
    for template in ALL_TEMPLATES:
        text = template.prompt + template.strategy + template.hint
        assert not any(ord(c) < 32 and c != "\n" for c in text), template.prompt


def test_error_tables_follow_canonical_order() -> None:
    from src.workflows.report.analytics import ERROR_ADVICE_MAP, ERROR_SITUATIONS, ERROR_STRENGTHS

    assert list(ERROR_SITUATIONS) == list(ERROR_STRENGTHS) == ERROR_LABELS
    assert set(ERROR_ADVICE_MAP) == set(ERROR_LABELS)


def test_every_error_type_has_a_trap_question() -> None:
    assert set(TRAP_BY_ERROR) == set(ERROR_LABELS)
    assert all(error in ERROR_LABELS for error, _ in [*TRAP_BY_COMBO, *COMBO_SCENARIOS])


# ---------- 多題組合相似題 ----------


def test_two_questions_for_small_samples() -> None:
    practice_set = build_practice_set(summarize(THREE_RECORDS[:2]))
    assert [q.kind for q in practice_set.questions] == ["error_trap", "unit_variant"]


def test_three_questions_with_enough_records() -> None:
    practice_set = build_practice_set(summarize(THREE_RECORDS))
    q1, q2, q3 = practice_set.questions

    assert [q.number for q in practice_set.questions] == [1, 2, 3]
    assert q1.kind == "error_trap" and q1.target_error == "計算錯誤"
    assert q1.optimized and q1.prompt == TRAP_BY_COMBO[("計算錯誤", "二次曲線")].prompt
    assert q2.kind == "unit_variant" and q2.target_category == "二次曲線"
    assert q2.optimized and q2.prompt == UNIT_VARIANTS["二次曲線"].prompt
    assert q3.kind == "error_unit_combo"
    assert (q3.target_error, q3.target_category) == ("計算錯誤", "二次曲線")
    assert q3.error_choices == ERROR_LABELS
    assert q3.unit_choices[:2] == ["二次曲線", "微積分"] and len(q3.unit_choices) >= 3
    assert "先選出他犯的錯因，再選出這段做法所屬的單元" in q3.prompt


def test_fallbacks_are_marked_pending() -> None:
    rows = [("繞遠路", "從定義出發", "綜合單元")] * 3
    q1, q2, q3 = build_practice_set(summarize(rows)).questions

    assert not q1.optimized and q1.prompt == TRAP_BY_ERROR["繞遠路"].prompt
    assert "尚無專屬題" in q1.optimization_note
    assert not q2.optimized and "綜合單元" in q2.prompt
    assert not q3.optimized and (q3.target_error, q3.target_category) == DEFAULT_COMBO
    assert "綜合單元" in q3.unit_choices and DEFAULT_COMBO[1] in q3.unit_choices


def test_combo_prefers_students_frequent_errors_and_units() -> None:
    rows = [("繞遠路", "從定義出發", "微積分")] * 2 + [("計算錯誤", "從定義出發", "空間向量")]
    q3 = build_practice_set(summarize(rows)).questions[2]
    assert (q3.target_error, q3.target_category) == ("繞遠路", "微積分")
    assert q3.optimized


# ---------- 作答檢核 ----------


def combo_question() -> PracticeQuestion:
    return build_practice_set(summarize(THREE_RECORDS)).questions[2]


def test_evaluate_strategy_followed() -> None:
    q1 = build_practice_set(summarize(THREE_RECORDS)).questions[0]
    good = evaluate_practice(q1, "我把焦點代回去驗算，正負號也檢查過")
    bad = evaluate_practice(q1, "我覺得是向右開")

    assert good.followed_strategy and "✅ 你的做法有依建議調整" in good.feedback
    assert not bad.followed_strategy and q1.strategy in bad.feedback


def test_evaluate_uses_draft_text_too() -> None:
    q1 = build_practice_set(summarize(THREE_RECORDS)).questions[0]
    assert evaluate_practice(q1, "這是我的草稿", draft_text="最後有驗算").followed_strategy


def test_combo_requires_choices_first() -> None:
    result = evaluate_practice(combo_question(), "我覺得他算錯了")
    assert result.error_correct is None and result.unit_correct is None
    assert "請先在上方選出你判斷的錯因" in result.feedback


def test_combo_correct_choices_and_reason() -> None:
    result = evaluate_practice(combo_question(), "4×2 應該是 8，他乘錯了", error_choice="計算錯誤", unit_choice="二次曲線")
    assert result.error_correct and result.unit_correct and result.followed_strategy
    assert "✅ 錯因判斷正確" in result.feedback and "✅ 單元判斷正確" in result.feedback


def test_combo_wrong_choices_get_hints_without_revealing() -> None:
    question = combo_question()
    result = evaluate_practice(question, "他方向錯了", error_choice="方向錯誤", unit_choice="微積分")

    assert result.error_correct is False and result.unit_correct is False
    assert "🤔 錯因再想想" in result.feedback and "🤔 單元再想想" in result.feedback
    assert question.target_error not in result.feedback  # 不直接說出正確選項
    assert question.target_category not in result.feedback


# ---------- 優化狀態標示 ----------


def test_section_statuses_with_three_records() -> None:
    summary = summarize(THREE_RECORDS)
    statuses = {s.key: s for s in section_statuses(summary, build_practice_set(summary))}

    assert list(statuses) == [
        "metrics", "charts", "recommendations", "learning_plan", "practice_1", "practice_2", "practice_3"
    ]
    assert all(s.optimized for s in statuses.values())


def test_section_statuses_with_small_sample() -> None:
    summary = summarize(THREE_RECORDS[:2])
    statuses = {s.key: s for s in section_statuses(summary, build_practice_set(summary))}

    assert not statuses["learning_plan"].optimized
    assert f"少於 {MIN_RECORDS_FOR_PLAN} 題" in statuses["learning_plan"].note
    assert not statuses["practice_3"].optimized
    assert "後開放" in statuses["practice_3"].note


def test_combo_status_grid() -> None:
    grid = combo_status_grid(["二次曲線", "綜合單元"])
    assert list(grid) == ERROR_LABELS
    assert grid["計算錯誤"]["二次曲線"] is True
    assert grid["繞遠路"]["二次曲線"] is False
    assert not any(row["綜合單元"] for row in grid.values())
