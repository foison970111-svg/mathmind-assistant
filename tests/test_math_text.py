"""OCR／LLM 文字顯示淨化：字面上的反斜線 + n 與未閉合的 `$$` 不可讓 KaTeX 破圖變紅字。"""

import re

import pytest

from src.workflows.diagnosis.math_text import (
    MARKDOWN_LINE_BREAK,
    fix_display_math,
    normalize_math_display,
    restore_literal_newlines,
)
from src.workflows.report.workflow import question_snippet

# 截圖中的 OCR 文本：換行被雙重跳脫成字面 \n，第二行的 $$ 沒有結尾
SCREENSHOT_OCR = r"已知 A = x + 2 , B = 3x - 1\n(1) A - 2B\n$$= 3x - 1 + 4x\n7. 求 A + B"
_LITERAL_BACKSLASH_N = re.compile(r"\\n(?![a-zA-Z])")


def assert_renderable(text: str) -> None:
    """不得殘留字面 \\n，每一行的 `$$` 必須成對、`$` 總數為偶數（否則 KaTeX 會整段紅字）。"""
    assert not _LITERAL_BACKSLASH_N.search(text), text
    for line in text.split("\n"):
        assert line.count("$$") % 2 == 0, line
    assert text.count("$") % 2 == 0, text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"\n(1) A - 2B", "\n(1) A - 2B"),
        (r"第一行\n$$x$$", "第一行\n$$x$$"),
        (r"(6)\n7. 求值", "(6)\n7. 求值"),
        (r"\nA - 2B", "\nA - 2B"),  # 大寫字母不是 n 開頭指令
        (r"$a \neq b$", r"$a \neq b$"),
        (r"$\nu$ 與 $\nabla f$ 與 $a \not= b$ 與 $x \notin S$", r"$\nu$ 與 $\nabla f$ 與 $a \not= b$ 與 $x \notin S$"),
        (r"a \\ne b", r"a \\ne b"),
        (r"a \\n b", r"a \\n b"),  # LaTeX 的 \\ 換行後接 n，不是字面換行
    ],
)
def test_restore_literal_newlines(text: str, expected: str) -> None:
    assert restore_literal_newlines(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$$= 3x - 1 + 4x", "$= 3x - 1 + 4x$"),
        ("(1)\n$$= 3x - 1 + 4x\n(2) 下一題", "(1)\n$= 3x - 1 + 4x$\n(2) 下一題"),
        ("$$a$$ 然後 $$b", "$$a$$ 然後 $b$"),
        ("$$\nx^2 + 1\n$$", "$$ x^2 + 1 $$"),  # 跨行但成對：合併為單行區塊
        ("令 $$\nx = 1 $$ 代入", "令 $$ x = 1 $$ 代入"),
        ("算式 x + 1 $$", "算式 x + 1"),  # 結尾落單的 $$ 直接移除
        ("$$x$$", "$$x$$"),
        ("沒有公式", "沒有公式"),
    ],
)
def test_fix_display_math(text: str, expected: str) -> None:
    assert fix_display_math(text) == expected


def test_two_unclosed_lines_are_not_merged_into_one_block() -> None:
    """兩行都是行首 $$ 且無結尾：各自轉為行內公式，而不是把兩行配對成一個區塊。"""
    assert fix_display_math("$$= 3x - 1 + 4x\n$$= 7x - 1") == "$= 3x - 1 + 4x$\n$= 7x - 1$"


def test_screenshot_ocr_is_normalized_into_lines_without_red_text() -> None:
    result = normalize_math_display(SCREENSHOT_OCR)

    assert_renderable(result)
    assert result.split(MARKDOWN_LINE_BREAK) == [
        "已知 A = x + 2 , B = 3x - 1",
        "(1) A - 2B",
        "$= 3x - 1 + 4x$",
        "7. 求 A + B",
    ]


@pytest.mark.parametrize(
    "text",
    [
        r"\n(1) A - 2B",
        r"\n$$= 3x - 1 + 4x",
        r"(1) A - 2B\n$$= 3x - 1 + 4x\n$$= 7x - 1",
        r"題目\n$$\n\frac{1}{2}x^2\n$$\n(2) 求 $a$",
        SCREENSHOT_OCR,
    ],
)
def test_normalize_math_display_is_renderable_and_idempotent(text: str) -> None:
    result = normalize_math_display(text)
    assert_renderable(result)
    assert normalize_math_display(result) == result


def test_existing_cleanups_still_apply() -> None:
    """既有的 JSON 控制字元還原與行內公式補空格不受影響。"""
    assert normalize_math_display("由 $\x0crac{1}{2}$可知") == r"由 $\frac{1}{2}$ 可知"
    assert normalize_math_display(r"所以 $a \neq b$\n下一步") == f"所以 $a \\neq b${MARKDOWN_LINE_BREAK}下一步"


def test_history_snippet_flattens_literal_newlines_and_unclosed_block() -> None:
    snippet = question_snippet(r"(1) A - 2B\n$$= 3x - 1 + 4x")
    assert snippet == "(1) A - 2B $= 3x - 1 + 4x$"
