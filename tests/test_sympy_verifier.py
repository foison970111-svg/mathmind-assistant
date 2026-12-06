import pytest

from src.workflows.diagnosis.math_text import latex_to_plain
from src.workflows.diagnosis.sympy_verifier import SymPyVerifier, extract_math_segments

MOCK_OCR_TEXT = (
    r"題目：已知拋物線方程式為 $(y-1)^2 = 4(x-2)$，求其焦點與準線。"
    "\n"
    r"學生草稿：$y^2 - 2y + 1 = 4x - 8 \Rightarrow 4x = y^2 - 2y + 9$"
)


@pytest.mark.parametrize(
    ("latex", "plain"),
    [
        (r"$x^2$", " x**2 "),
        (r"x^{n+1}", "x**(n+1)"),
        (r"x^{10}", "x**10"),
        (r"\frac{1}{2}", "(1/2)"),
        (r"\frac{2x}{3}", "(2x/3)"),
        (r"\frac{1}{2x}", "(1/(2x))"),
        (r"\frac{x+1}{x-1}", "((x+1)/(x-1))"),
        (r"\sqrt{x+1}", "sqrt(x+1)"),
        (r"2 \cdot x", "2 * x"),
        (r"\left(x\right)", "(x)"),
    ],
)
def test_latex_to_plain(latex: str, plain: str) -> None:
    assert latex_to_plain(latex) == plain


def test_extract_splits_on_chinese_and_arrows() -> None:
    assert extract_math_segments(MOCK_OCR_TEXT) == [
        "(y-1)**2 = 4(x-2)",
        "y**2 - 2y + 1 = 4x - 8",
        "4x = y**2 - 2y + 9",
    ]


def test_extract_normalizes_fullwidth() -> None:
    assert extract_math_segments("答：（x＋1）＾2") == ["(x+1)**2"]


def test_verify_uses_last_step_of_mixed_text() -> None:
    result = SymPyVerifier().verify_expression(MOCK_OCR_TEXT)
    assert result.is_correct
    assert result.standard_solution == "4*x = y**2 - 2*y + 9"


@pytest.mark.parametrize(
    ("text", "simplified"),
    [
        (r"$\frac{1}{2} + \frac{1}{3}$", "5/6"),
        (r"$2 \cdot x^{2} + 3x^2$", "5*x**2"),
        (r"草稿：$x(x - 5) = -6$", "x*(x - 5) = -6"),
        (r"$\sin^2 \theta + \cos^2 \theta$", "1"),
    ],
)
def test_verify_cleans_latex(text: str, simplified: str) -> None:
    result = SymPyVerifier().verify_expression(text)
    assert result.is_correct, result.detail
    assert result.standard_solution == simplified


def test_verify_compares_with_expected() -> None:
    verifier = SymPyVerifier()
    assert verifier.verify_expression("$(x+1)^2$", "x^2 + 2x + 1").is_correct
    wrong = verifier.verify_expression("$(x+1)^2$", "x^2 + 1")
    assert not wrong.is_correct
    assert "計算不匹配" in wrong.detail


def test_verify_without_math_fails_gracefully() -> None:
    result = SymPyVerifier().verify_expression("我算到一半卡住了")
    assert not result.is_correct
    assert result.standard_solution == ""


@pytest.mark.parametrize(
    "malicious",
    [
        '__import__("os").system("echo hi")',
        "x.__class__",
        "(1).real",
        "9**9**9**9",
        "2**99999",
        "1+" * 150 + "1",
    ],
)
def test_verify_rejects_unsafe_input(malicious: str) -> None:
    """學生輸入會進入 SymPy 解析（底層為 eval），不安全的輸入必須在解析前被擋下。"""
    assert extract_math_segments(malicious) == []
    assert SymPyVerifier().verify_expression(malicious).standard_solution == ""


@pytest.mark.parametrize("call", ["exit()", "quit()", "exit(1) + 1", "open(1)", "breakpoint()"])
def test_verify_never_calls_builtins(call: str) -> None:
    """通過字元白名單的 builtin 名稱不得被呼叫（呼叫 exit 會拋出 SystemExit 中斷測試）。"""
    result = SymPyVerifier().verify_expression(call)
    assert "<" not in result.standard_solution  # 若取得真實物件，會出現 <built-in ...> 之類的字串
