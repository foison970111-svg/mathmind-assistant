"""LLM 以 JSON 回傳 LaTeX 時反斜線被吃掉（`\\frac` → 換頁字元 + `rac`）的修復與全局顯示淨化。"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel
from streamlit.testing.v1 import AppTest

from src.core.latex_repair import LATEX_JSON_ESCAPE_RULE, repair_latex_escapes, repair_model_strings
from src.core.llm_client import DualLLMClient, parse_structured
from src.core.ocr_engine import OCR_SYSTEM_PROMPT
from src.workflows.concept_rag.workflow import GENERATE_SYSTEM_PROMPT, PERSONALIZE_SYSTEM_PROMPT
from src.workflows.diagnosis.math_text import normalize_math_display, space_inline_math
from src.workflows.diagnosis.path_analyzer import DIAGNOSIS_SYSTEM_PROMPT
from src.workflows.diagnosis.socratic_guard import (
    FOLLOWUP_SYSTEM_PROMPT,
    FREE_CHAT_SYSTEM_PROMPT,
    GUIDANCE_SYSTEM_PROMPT,
    FollowupResponse,
    FreeChatOutcome,
    FreeChatResponse,
    SocraticGuard,
)
from src.workflows.report.custom_practice import GENERATION_SYSTEM_PROMPT

FF = "\x0c"  # JSON 的 \f
BS = "\x08"  # JSON 的 \b
TAB = "\t"  # JSON 的 \t
CR = "\r"  # JSON 的 \r
HALF_X2 = r"$\frac{1}{2} x^2$"

# ---------- repair_latex_escapes：還原被吃掉的反斜線 ----------


@pytest.mark.parametrize(
    ("broken", "expected"),
    [
        (f"{FF}rac{{1}}{{2}} x^2", r"\frac{1}{2} x^2"),
        (f"${BS}eta + {BS}inom{{n}}{{k}}$", r"$\beta + \binom{n}{k}$"),
        (f"$2 {TAB}imes 3$", r"$2 \times 3$"),
        (f"${TAB}heta$ 與 ${TAB}an x$", r"$\theta$ 與 $\tan x$"),
        (f"$\\left( x {CR}ight)$", r"$\left( x \right)$"),
        ("$x \neq 0$", r"$x \neq 0$"),  # \n + eq
        ("rac{1}{2} x^2", r"\frac{1}{2} x^2"),  # 前綴完全遺失
    ],
)
def test_repair_restores_eaten_backslashes(broken: str, expected: str) -> None:
    assert repair_latex_escapes(broken) == expected
    assert repair_latex_escapes(expected) == expected  # 可重複套用


@pytest.mark.parametrize(
    "text",
    [
        "第一行\n第二行",  # 正常換行
        "名稱\t數量",  # 正常 Tab
        "e.g.\nexample",  # 不能被誤改成 \ne
        "Bracket{a}{b} 與 fraction",  # 英文單字中的 rac 不動
        r"已經正確的 $\frac{1}{2}$",
    ],
)
def test_repair_leaves_normal_text_alone(text: str) -> None:
    assert repair_latex_escapes(text) == text


def test_repair_model_strings_handles_nested_fields() -> None:
    class Inner(BaseModel):
        steps: list[str]

    class Outer(BaseModel):
        title: str
        inner: Inner
        count: int

    model = Outer(title=f"{FF}rac{{a}}{{b}}", inner=Inner(steps=[f"${TAB}imes$", "ok"]), count=3)
    repaired = repair_model_strings(model)

    assert repaired.title == r"\frac{a}{b}"
    assert repaired.inner.steps == [r"$\times$", "ok"]
    assert repaired.count == 3
    clean = Outer(title="x", inner=Inner(steps=[]), count=1)
    assert repair_model_strings(clean) is clean  # 無需修復時原物件直接回傳


# ---------- normalize_math_display：顯示前的全局淨化 ----------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # 截圖情境：\f 被吃掉、算式裸露在中文裡 → 還原並包進 $...$，與中文／全形標點留空格
        (f"所以積分結果是{FF}rac{{1}}{{2}} x^2，對嗎？", f"所以積分結果是 {HALF_X2} ，對嗎？"),
        ("所以是 rac{1}{2} x^2 嗎", f"所以是 {HALF_X2} 嗎"),
        (r"求\frac{dp}{dt}的值", r"求 $\frac{dp}{dt}$ 的值"),
        (f"- 第一步：令 {FF}rac{{dx}}{{dt}} = 3", r"- 第一步：令 $\frac{dx}{dt} = 3$"),
        # 已在 $...$ 內：只修復、不重複包裹
        (f"答案是${TAB}imes$運算", r"答案是 $\times$ 運算"),
        (f"${BS}eta$", r"$\beta$"),
    ],
)
def test_normalize_math_display_fixes_broken_latex(raw: str, expected: str) -> None:
    assert normalize_math_display(raw) == expected
    assert normalize_math_display(expected) == expected  # 可重複套用


@pytest.mark.parametrize(
    "text",
    [
        r"**粗體**與 $$\int_0^1 x\,dx$$ 不動",
        "純文字。",
        "| 錯因 | 單元 |\n| --- | --- |",
        "",
    ],
)
def test_normalize_math_display_keeps_clean_text(text: str) -> None:
    assert normalize_math_display(text) == text


def test_normalize_math_display_keeps_space_inline_math_behaviour() -> None:
    for text in (r"題目給的是$\frac{dp}{dt}$，不是$\frac{dx}{dt}$", r"金額$a\$b$元", r"結果：$$\int_0^1 x\,dx$$不動"):
        assert normalize_math_display(text) == space_inline_math(text)


# ---------- LLM 輸出在源頭修復（parse_structured） ----------


class Reply(BaseModel):
    text: str


def claude_returning(output: BaseModel) -> Any:
    def parse(**kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(stop_reason="end_turn", stop_details=None, parsed_output=output)

    return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(parse=parse)))


def test_parse_structured_repairs_claude_output() -> None:
    client = claude_returning(Reply(text=f"積分得 ${FF}rac{{1}}{{2}} x^2$"))
    assert parse_structured(client, system="s", content="c", output_model=Reply).text == r"積分得 $\frac{1}{2} x^2$"


def test_parse_structured_repairs_gemini_output() -> None:
    models = SimpleNamespace(
        generate_content=lambda **kwargs: SimpleNamespace(parsed={"text": f"${TAB}heta$"}, candidates=[])
    )
    client = DualLLMClient(provider="gemini", sdk_client=SimpleNamespace(models=models))
    assert parse_structured(client, system="s", content="c", output_model=Reply).text == r"$\theta$"


# ---------- free_chat / followup 輸出經過淨化 ----------


def test_free_chat_output_is_repaired() -> None:
    guard = SocraticGuard()
    guard.client = claude_returning(FreeChatResponse(reply=f"分部積分常見的例子是 {FF}rac{{1}}{{2}} x^2 的積分"))

    outcome = guard.free_chat([], "分部積分是甚麼概念")

    assert outcome.response is not None
    assert outcome.response.reply == r"分部積分常見的例子是 \frac{1}{2} x^2 的積分"
    assert HALF_X2 in normalize_math_display(outcome.response.reply)


def test_followup_output_is_repaired() -> None:
    guard = SocraticGuard()
    guard.client = claude_returning(
        FollowupResponse(feedback=f"你寫的 $2 {TAB}imes x$ 很好", next_question=f"那 ${BS}eta$ 代表什麼？")
    )

    response = guard.reply_followup(question_latex="題目", draft_latex="草稿", chat_history=[], student_reply="我想想")

    assert response.feedback == r"你寫的 $2 \times x$ 很好"
    assert response.next_question == r"那 $\beta$ 代表什麼？"


def test_guardrail_catches_answer_hidden_by_eaten_backslash() -> None:
    """未修復時 `\\x0crac{1}{2}` 比對不到答案而漏網；源頭修復後 Guardrail 能攔截。"""
    guard = SocraticGuard()
    guard.client = claude_returning(FollowupResponse(feedback=f"答案就是 ${FF}rac{{1}}{{2}}$", next_question="懂嗎？"))

    response = guard.reply_followup(
        question_latex="求定積分", draft_latex="", chat_history=[], student_reply="給我答案", final_answer=r"\frac{1}{2}"
    )

    assert response.contains_spoiler
    assert "frac" not in response.feedback


# ---------- Prompt 規範 ----------


@pytest.mark.parametrize(
    "prompt",
    [
        FREE_CHAT_SYSTEM_PROMPT,
        FOLLOWUP_SYSTEM_PROMPT,
        GUIDANCE_SYSTEM_PROMPT,
        DIAGNOSIS_SYSTEM_PROMPT,
        GENERATE_SYSTEM_PROMPT,
        PERSONALIZE_SYSTEM_PROMPT,
        GENERATION_SYSTEM_PROMPT,
        OCR_SYSTEM_PROMPT,
    ],
)
def test_prompts_require_double_backslash_in_json(prompt: str) -> None:
    assert LATEX_JSON_ESCAPE_RULE in prompt
    assert r"\\frac" in prompt  # 明確示範雙反斜線


def test_prompts_require_dollar_wrapping() -> None:
    for prompt in (FREE_CHAT_SYSTEM_PROMPT, FOLLOWUP_SYSTEM_PROMPT, GENERATE_SYSTEM_PROMPT, DIAGNOSIS_SYSTEM_PROMPT):
        assert "都必須用 $...$ 包裹" in prompt


# ---------- app：畫面輸出經過淨化 ----------


def test_app_renders_broken_llm_reply_as_clean_math(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """即使 LLM 回覆仍帶有被吃掉的反斜線（例如舊紀錄），對話畫面也會顯示為正常公式。"""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    broken = f"可以先想想 {FF}rac{{1}}{{2}} x^2 是哪個函數的反導數？"
    monkeypatch.setattr(
        SocraticGuard, "free_chat", lambda self, history, message: FreeChatOutcome(response=FreeChatResponse(reply=broken))
    )

    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=30)
    at.session_state["report_db_path"] = str(tmp_path / "mistakes.db")
    at.run()
    at.chat_input[0].set_value("嗨").run()

    shown = at.main.chat_message[-1].markdown[0].value
    assert f"可以先想想 {HALF_X2} 是哪個函數的反導數？" == shown
    assert FF not in shown and " rac{" not in shown
    assert at.session_state["messages"][-1]["content"] == broken  # 原始紀錄不被改寫，只在顯示時淨化
