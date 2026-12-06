"""行內 LaTeX 顯示正規化：$...$ 緊貼中文或全形標點時補半形空格，讓 Markdown 能渲染公式。"""

import pytest

from src.workflows.concept_rag.workflow import GENERATE_SYSTEM_PROMPT, PERSONALIZE_SYSTEM_PROMPT
from src.workflows.diagnosis.draft_correction import CORRECTION_SYSTEM_PROMPT
from src.workflows.diagnosis.math_text import INLINE_MATH_SPACING_RULE, space_inline_math
from src.workflows.diagnosis.path_analyzer import DIAGNOSIS_SYSTEM_PROMPT
from src.workflows.diagnosis.socratic_guard import FOLLOWUP_SYSTEM_PROMPT, GUIDANCE_SYSTEM_PROMPT

DPDT = r"$\frac{dp}{dt}$"
DXDT = r"$\frac{dx}{dt}$"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # 緊貼中文字
        (f"題目給的是{DPDT}不是{DXDT}", f"題目給的是 {DPDT} 不是 {DXDT}"),
        # 緊貼全形括號
        (f"（{DPDT}）", f"（ {DPDT} ）"),
        # 緊貼全形標點：，、。：
        (f"已知{DPDT}，求{DXDT}。", f"已知 {DPDT} ，求 {DXDT} 。"),
        (f"兩個變化率{DPDT}、{DXDT}：", f"兩個變化率 {DPDT} 、 {DXDT} ："),
        # 句首／句尾
        (f"{DPDT}是已知", f"{DPDT} 是已知"),
        (f"已知的是{DPDT}", f"已知的是 {DPDT}"),
        # 已有空格、或旁邊是半形字元：不更動
        (f"題目給的是 {DPDT} 不是", f"題目給的是 {DPDT} 不是"),
        (f"rate ({DPDT})", f"rate ({DPDT})"),
        ("純文字沒有公式。", "純文字沒有公式。"),
        ("", ""),
    ],
)
def test_space_inline_math(text: str, expected: str) -> None:
    assert space_inline_math(text) == expected


def test_display_math_is_untouched() -> None:
    text = r"結果：$$\int_0^1 x\,dx$$不動，但行內$x$要補"
    assert space_inline_math(text) == r"結果：$$\int_0^1 x\,dx$$不動，但行內 $x$ 要補"


def test_multiline_display_math_is_untouched() -> None:
    text = "看這個：\n$$\n\\frac{dp}{dt}\n$$\n結束"
    assert space_inline_math(text) == text


@pytest.mark.parametrize("text", [r"價格\$100元", r"跳脫 $a\$b$ 內", "跨行$x\n$不算"])
def test_escaped_dollars_and_multiline_are_untouched(text: str) -> None:
    assert space_inline_math(text) == text


def test_escaped_dollar_inside_formula_keeps_pair() -> None:
    assert space_inline_math(r"金額$a\$b$元") == r"金額 $a\$b$ 元"


@pytest.mark.parametrize(
    "text",
    [f"題目給的是{DPDT}，不是{DXDT}。", f"（{DPDT}）", r"區塊$$x$$與行內$y$"],
)
def test_idempotent(text: str) -> None:
    once = space_inline_math(text)
    assert space_inline_math(once) == once


def test_markdown_sections_and_bold_are_preserved() -> None:
    text = f"🔎 **點撥**：題目給的是{DPDT}\n\n❓ **想一想**：要求的是{DXDT}嗎？"
    assert space_inline_math(text) == f"🔎 **點撥**：題目給的是 {DPDT}\n\n❓ **想一想**：要求的是 {DXDT} 嗎？"


# ---------- 輸出規範 ----------


@pytest.mark.parametrize(
    "prompt",
    [
        GUIDANCE_SYSTEM_PROMPT,
        FOLLOWUP_SYSTEM_PROMPT,
        DIAGNOSIS_SYSTEM_PROMPT,
        PERSONALIZE_SYSTEM_PROMPT,
        GENERATE_SYSTEM_PROMPT,
        CORRECTION_SYSTEM_PROMPT,
    ],
    ids=["guidance", "followup", "diagnosis", "concept_personalize", "concept_generate", "correction"],
)
def test_output_prompts_require_spacing(prompt: str) -> None:
    assert INLINE_MATH_SPACING_RULE in prompt


def test_spacing_rule_example_follows_itself() -> None:
    """規範中的範例本身必須符合規範（套用正規化後不變）。"""
    assert space_inline_math(INLINE_MATH_SPACING_RULE) == INLINE_MATH_SPACING_RULE
