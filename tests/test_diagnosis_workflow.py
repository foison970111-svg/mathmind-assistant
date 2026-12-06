from types import SimpleNamespace
from typing import Any

import pytest

from src.core.ocr_engine import OCRResult
from src.workflows.diagnosis.path_analyzer import ErrorType, PathDiagnosis, ThinkingEntry
from src.workflows.diagnosis.socratic_guard import (
    FOLLOWUP_SAFE_FALLBACKS,
    MAX_HISTORY_TURNS,
    SAFE_FALLBACKS,
    ChatTurn,
    FollowupResponse,
    GuidanceResponse,
    SocraticGuard,
)
from src.workflows.diagnosis.sympy_verifier import VerificationResult
from src.workflows.diagnosis.workflow import DiagnosisPipelineResult, DiagnosisWorkflow, format_guidance_markdown


def make_guidance(
    summary: str = "請檢查移項",
    direction: str = "從定義出發",
    question: str = "常數項怎麼變化？",
    spoiler: bool = False,
) -> GuidanceResponse:
    return GuidanceResponse(
        diagnosis_summary=summary,
        thinking_direction=direction,
        socratic_question=question,
        contains_spoiler=spoiler,
    )


def make_diagnosis() -> PathDiagnosis:
    return PathDiagnosis(
        error_type=ErrorType.CALCULATION_ERROR,
        thinking_entry=ThinkingEntry.DEFINITION_DRIVEN,
        error_location="第二行",
        key_insight="回想定義",
    )


class FakeLLMClient:
    """模擬 Anthropic client：beta.messages.parse 依 output_format 回傳驗證後的固定結果。"""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.calls: list[dict[str, Any]] = []

        def parse(*, output_format: type, **kwargs: Any) -> SimpleNamespace:
            self.calls.append({"output_format": output_format, **kwargs})
            return SimpleNamespace(stop_reason="end_turn", stop_details=None, parsed_output=output_format(**payload))

        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=parse))


# ---------- apply_guardrail ----------


def test_guardrail_passes_clean_guidance() -> None:
    guidance = make_guidance()
    result = SocraticGuard.apply_guardrail(guidance, "x=3")
    assert result == guidance
    assert not result.contains_spoiler


@pytest.mark.parametrize("field", list(SAFE_FALLBACKS))
def test_guardrail_replaces_only_leaking_field(field: str) -> None:
    guidance = make_guidance().model_copy(update={field: "答案就是 x = 3 喔"})
    result = SocraticGuard.apply_guardrail(guidance, "x=3")

    assert result.contains_spoiler
    assert getattr(result, field) == SAFE_FALLBACKS[field]
    for other in set(SAFE_FALLBACKS) - {field}:
        assert getattr(result, other) == getattr(guidance, other)


def test_guardrail_ignores_whitespace_differences() -> None:
    result = SocraticGuard.apply_guardrail(make_guidance(question="是 x=3 嗎？"), "  x = 3 ")
    assert result.contains_spoiler
    assert result.socratic_question == SAFE_FALLBACKS["socratic_question"]


@pytest.mark.parametrize("answer", [None, "", "   "])
def test_guardrail_empty_answer_does_not_block(answer: str | None) -> None:
    result = SocraticGuard.apply_guardrail(make_guidance(), answer)
    assert not result.contains_spoiler


@pytest.mark.parametrize(
    ("leak", "sympy_answer"),
    [
        (r"其實就是 $4x = y^2 - 2y + 9$", "4*x = y**2 - 2*y + 9"),
        (r"結果是 $\frac{5}{6}$", "5/6"),
        (r"化簡後為 $X^{2} + 1$", "x**2 + 1"),
        (r"等於 $\sqrt{2}$ 喔", "sqrt(2)"),
    ],
)
def test_guardrail_catches_latex_vs_sympy_format(leak: str, sympy_answer: str) -> None:
    result = SocraticGuard.apply_guardrail(make_guidance(question=leak), sympy_answer)
    assert result.contains_spoiler
    assert result.socratic_question == SAFE_FALLBACKS["socratic_question"]


@pytest.mark.parametrize("text", ["共有 12 個解", "機率是 0.25", "令 $2x$ 為新變數", "$x^{20}$"])
def test_guardrail_answer_must_match_whole_token(text: str) -> None:
    assert not SocraticGuard.apply_guardrail(make_guidance(question=text), "2").contains_spoiler


def test_guardrail_allows_quoting_student_draft() -> None:
    """家教複述學生草稿算式不是劇透（避免 Over-blocking）。"""
    quote = make_guidance(question=r"你寫的 $4x = y^2 - 2y + 9$，常數項是怎麼來的？")
    result = SocraticGuard.apply_guardrail(quote, "(3, 1)", draft_latex=r"$4x = y^2 - 2y + 9$")
    assert result == quote


def test_guardrail_blocks_final_answer_even_with_draft() -> None:
    leak = make_guidance(question=r"你寫的 $4x = y^2 - 2y + 9$ 有誤，焦點其實是 $(3, 1)$")
    result = SocraticGuard.apply_guardrail(leak, "(3,1)", draft_latex=r"$4x = y^2 - 2y + 9$")
    assert result.contains_spoiler
    assert result.socratic_question == SAFE_FALLBACKS["socratic_question"]


def test_guardrail_allows_answer_student_already_wrote() -> None:
    """最終解答已出現在學生自己的草稿中，複述它不算劇透。"""
    guidance = make_guidance(question=r"你算出 $x = 3$，能代回原式檢查看看嗎？")
    result = SocraticGuard.apply_guardrail(guidance, "x=3", draft_latex=r"$x^2 - 5x + 6 = 0$，所以 $x = 3$")
    assert not result.contains_spoiler


def test_mock_guidance_passes_through_guardrail() -> None:
    """Mock 引導同樣須經過 Guardrail（Mock 問句中含 $(y-1)^2$）。"""
    result = SocraticGuard().generate_guidance("q", "d", make_diagnosis(), standard_solution="(y-1)**2")
    assert result.contains_spoiler


def test_guardrail_respects_llm_spoiler_flag() -> None:
    result = SocraticGuard.apply_guardrail(make_guidance(spoiler=True), None)
    assert result.contains_spoiler
    for field, fallback in SAFE_FALLBACKS.items():
        assert getattr(result, field) == fallback


def test_guardrail_does_not_mutate_input() -> None:
    guidance = make_guidance(question="x=3")
    SocraticGuard.apply_guardrail(guidance, "x=3")
    assert guidance.socratic_question == "x=3"


def test_generate_guidance_applies_guardrail_to_llm_output() -> None:
    guard = SocraticGuard()
    guard.client = FakeLLMClient(
        {
            "diagnosis_summary": "答案是 x=3",
            "thinking_direction": "從定義出發",
            "socratic_question": "你覺得呢？",
            "contains_spoiler": False,
        }
    )
    result = guard.generate_guidance("q", "d", make_diagnosis(), standard_solution="x=3")
    assert result.contains_spoiler
    assert result.diagnosis_summary == SAFE_FALLBACKS["diagnosis_summary"]
    assert result.socratic_question == "你覺得呢？"


# ---------- DiagnosisWorkflow ----------


def test_workflow_mock_with_text_only() -> None:
    result = DiagnosisWorkflow().run(question_text="解 $x^2=4$", draft_text="$x=2$")

    assert isinstance(result, DiagnosisPipelineResult)
    assert result.ocr_result.has_handwritten_draft
    assert result.ocr_result.confidence == 1.0
    assert "解 $x^2=4$" in result.ocr_result.latex_text
    assert not result.guidance.contains_spoiler


def test_workflow_runs_ocr_on_image() -> None:
    result = DiagnosisWorkflow().run(image_bytes=b"fake-image")
    assert result.ocr_result.has_handwritten_draft
    assert "$" in result.ocr_result.latex_text


def test_workflow_reuses_given_ocr_result() -> None:
    workflow = DiagnosisWorkflow()

    def fail(_: bytes) -> OCRResult:
        raise AssertionError("不應重複呼叫 OCR")

    workflow.ocr_engine.recognize = fail
    given = OCRResult(latex_text="題目 $x+1=2$", has_handwritten_draft=True, confidence=0.7)

    result = workflow.run(image_bytes=b"fake-image", ocr_result=given)
    assert result.ocr_result == given


def test_workflow_blocks_leaked_final_answer() -> None:
    """題目最終解答若被 LLM 洩漏，最終引導必須被攔截。"""
    workflow = DiagnosisWorkflow()
    workflow.guard.client = FakeLLMClient(
        {
            "diagnosis_summary": "再檢查一下",
            "thinking_direction": "從定義出發",
            "socratic_question": "其實 x = 2 對吧？",
            "contains_spoiler": False,
        }
    )

    result = workflow.run(question_text="解 $x^2 = 4$", draft_text="$x^2 - 4 = 0$", final_answer="x=2")
    assert result.guidance.contains_spoiler
    assert "x = 2" not in format_guidance_markdown(result)


def test_workflow_does_not_treat_draft_step_as_answer() -> None:
    """SymPy 化簡的是學生草稿，不是最終解答；家教引用它不應被攔截。"""
    workflow = DiagnosisWorkflow()
    workflow.verifier.verify_expression = lambda *_args, **_kw: VerificationResult(
        is_correct=True, standard_solution="4*x = y**2 - 2*y + 9", detail="算式化簡完成"
    )
    workflow.guard.client = FakeLLMClient(
        {
            "diagnosis_summary": r"你寫的 $4x = y^2 - 2y + 9$ 中常數項需要再確認",
            "thinking_direction": "從定義出發",
            "socratic_question": "展開時常數項怎麼變化？",
            "contains_spoiler": False,
        }
    )

    result = workflow.run(question_text="q", draft_text=r"$4x = y^2 - 2y + 9$", final_answer="(3, 1)")
    assert not result.guidance.contains_spoiler
    assert "4x = y^2 - 2y + 9" in result.guidance.diagnosis_summary


def test_format_guidance_markdown_labels() -> None:
    result = DiagnosisWorkflow().run(question_text="q", draft_text="d")
    md = format_guidance_markdown(result)

    assert "錯因：計算錯誤｜切入點：從定義出發" in md
    assert result.guidance.diagnosis_summary in md
    assert result.guidance.thinking_direction in md
    assert result.guidance.socratic_question in md
    assert result.diagnosis.key_insight not in md  # 未經 Guardrail 的欄位不得出現


# ---------- reply_followup：蘇格拉底多輪追問 ----------

RATES_QUESTION = r"供給量 $x$ 與價格 $p$ 滿足 $x^2 + p^2 = 100$，已知 $\frac{dp}{dt} = 3$，求 $\frac{dx}{dt}$"
HISTORY = [
    ChatTurn(role="user", content="我卡住了"),
    ChatTurn(role="assistant", content="先想想：哪些量會隨時間 $t$ 變化？"),
]


def test_followup_mock_responds_to_student_idea() -> None:
    result = SocraticGuard().reply_followup(RATES_QUESTION, "", HISTORY, "所以是先把兩邊對 t 微分嗎？")

    assert isinstance(result, FollowupResponse)
    assert "所以是先把兩邊對 t 微分嗎？" in result.feedback
    assert "鏈鎖律" in result.next_question
    assert not result.contains_spoiler


def test_followup_mock_default_question() -> None:
    result = SocraticGuard().reply_followup("q", "", [], "我覺得要用畢氏定理")
    assert "下一步" in result.next_question


def test_followup_mock_confirms_answer_student_worked_out() -> None:
    """學生自己說出正確的最終解答時，正面肯定答對（不視為劇透）。"""
    result = SocraticGuard().reply_followup(RATES_QUESTION, "", HISTORY, "答案是 dx/dt = -4 嗎", final_answer="dx/dt = -4")

    assert not result.contains_spoiler
    assert result.feedback.startswith("答對了！")
    assert "dx/dt = -4" in result.feedback


def test_followup_mock_wrong_guess_is_not_confirmed() -> None:
    result = SocraticGuard().reply_followup(RATES_QUESTION, "", HISTORY, "答案是 dx/dt = 4 嗎", final_answer="dx/dt = -4")

    assert not result.feedback.startswith("答對了")
    assert "-4" not in result.feedback + result.next_question


def test_followup_llm_may_confirm_student_answer() -> None:
    guard = SocraticGuard()
    guard.client = FakeLLMClient({"feedback": "沒錯，dx/dt = -4！", "next_question": "你是怎麼檢查的？"})

    result = guard.reply_followup(RATES_QUESTION, "", HISTORY, "我算出 dx/dt=-4", final_answer="dx/dt = -4")

    assert not result.contains_spoiler
    assert result.feedback == "沒錯，dx/dt = -4！"


def test_followup_llm_leak_blocked_when_student_did_not_say_answer() -> None:
    """學生沒說出答案（或答錯）時，LLM 若偷講最終解答仍會被攔截。"""
    guard = SocraticGuard()
    guard.client = FakeLLMClient({"feedback": "不對喔，應該是 dx/dt = -4。", "next_question": "再算一次？"})

    result = guard.reply_followup(RATES_QUESTION, "", HISTORY, "我算出 dx/dt = 4", final_answer="dx/dt = -4")

    assert result.contains_spoiler
    assert result.feedback == FOLLOWUP_SAFE_FALLBACKS["feedback"]


def test_followup_llm_prompt_contains_context() -> None:
    guard = SocraticGuard()
    guard.client = FakeLLMClient({"feedback": "方向正確！", "next_question": "微分後 $x$ 項會變成什麼？"})
    history = [ChatTurn(role="user", content=f"第 {i} 句") for i in range(MAX_HISTORY_TURNS + 2)]

    result = guard.reply_followup(RATES_QUESTION, "$x^2$", history, "所以是先把兩邊對 t 微分嗎？", final_answer="-4")

    assert result.feedback == "方向正確！"
    call = guard.client.calls[0]
    assert call["output_format"] is FollowupResponse
    content = call["messages"][0]["content"]
    assert f"<question>\n{RATES_QUESTION}\n</question>" in content
    assert "<draft>\n$x^2$\n</draft>" in content
    assert "<student_reply>\n所以是先把兩邊對 t 微分嗎？\n</student_reply>" in content
    assert "<reference_answer>\n-4\n</reference_answer>" in content
    # 只保留最近 MAX_HISTORY_TURNS 則對話
    assert "學生：第 1 句" not in content
    assert f"學生：第 {MAX_HISTORY_TURNS + 1} 句" in content


def test_followup_llm_leak_is_replaced() -> None:
    guard = SocraticGuard()
    guard.client = FakeLLMClient({"feedback": "對！算出來 dx/dt = -4。", "next_question": "還有問題嗎？"})

    result = guard.reply_followup(RATES_QUESTION, "", HISTORY, "對 t 微分嗎", final_answer="dx/dt=-4")

    assert result.contains_spoiler
    assert result.feedback == FOLLOWUP_SAFE_FALLBACKS["feedback"]
    assert result.next_question == "還有問題嗎？"  # 未洩漏的欄位保留


def test_followup_llm_self_flagged_spoiler_replaces_all() -> None:
    guard = SocraticGuard()
    guard.client = FakeLLMClient({"feedback": "a", "next_question": "b", "contains_spoiler": True})

    result = guard.reply_followup("q", "", [], "c")

    assert result.feedback == FOLLOWUP_SAFE_FALLBACKS["feedback"]
    assert result.next_question == FOLLOWUP_SAFE_FALLBACKS["next_question"]


def test_followup_answer_in_draft_is_not_spoiler() -> None:
    guard = SocraticGuard()
    guard.client = FakeLLMClient({"feedback": "你寫的 x = 3 代回去檢查看看", "next_question": "成立嗎？"})
    result = guard.reply_followup("q", "所以 $x = 3$", [], "對嗎", final_answer="x=3")
    assert not result.contains_spoiler


def test_followup_correction_note_in_prompt() -> None:
    """學生剛更正辨識內容時，追問提示附上更正說明，避免沿用舊內容的指正。"""
    guard = SocraticGuard()
    guard.client = FakeLLMClient({"feedback": "好", "next_question": "再看看？"})
    note = r"把 $\frac{1}{6}x^2$ 改為 $\frac{1}{6}x^3$"

    guard.reply_followup("q", r"$\frac{1}{6}x^3$", HISTORY, "識別有錯", correction_note=note)
    guard.reply_followup("q", "d", HISTORY, "對嗎")

    with_note, without_note = (c["messages"][0]["content"] for c in guard.client.calls)
    assert f"<correction_note>\n{note}\n</correction_note>" in with_note
    assert "<correction_note>" not in without_note
