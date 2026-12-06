"""數學文字處理：

- `latex_to_plain()`：將 LaTeX 轉為 SymPy 風格的純文字算式，供 SymPyVerifier（解析前清洗）
  與 SocraticGuard（防劇透比對前標準化）共用，確保兩邊對同一個算式產生一致的表示。
- `space_inline_math()`：顯示前的行內公式正規化，避免 `$...$` 緊貼中文或全形標點而無法渲染。
"""

from __future__ import annotations

import re

# 給 LLM 的輸出規範：與 space_inline_math() 搭配，從源頭減少緊貼的情形
INLINE_MATH_SPACING_RULE = (
    "行內 $...$ 公式與中文字或全形標點之間請留一個半形空格，"
    "例如「題目給的是 $\\frac{dp}{dt}$ ，不是 $\\frac{dx}{dt}$ 」，否則公式可能無法正確顯示。"
)

# 區塊公式與行內公式；行內公式內可含跳脫字元（如 \$、\{），且不跨行
_DISPLAY_MATH = re.compile(r"\$\$.*?\$\$", re.DOTALL)
_INLINE_MATH = re.compile(r"(?<![\\$])\$(?!\$)(?:\\.|[^$\\\n])+?\$(?!\$)")
# 中文字、CJK 標點（。、「」）與全形符號（（）、，：）
_CJK_OR_FULLWIDTH = re.compile(r"[　-〿㐀-鿿豈-﫿＀-￯]")


def space_inline_math(text: str) -> str:
    """在緊鄰中文字或全形標點的行內 `$...$` 外側補一個半形空格，讓 Markdown 能正確渲染公式。

    - 不更動 `$$...$$` 區塊公式與 `\\$` 跳脫字元；
    - 已有空白者不重複補（可重複套用，結果不變）。
    """
    parts: list[str] = []
    last = 0
    for block in _DISPLAY_MATH.finditer(text):
        parts.append(_space_inline_segment(text[last : block.start()]))
        parts.append(block.group())
        last = block.end()
    parts.append(_space_inline_segment(text[last:]))
    return "".join(parts)


def _space_inline_segment(segment: str) -> str:
    parts: list[str] = []
    last = 0
    for match in _INLINE_MATH.finditer(segment):
        start, end = match.span()
        parts.append(segment[last:start])
        if start > 0 and _CJK_OR_FULLWIDTH.match(segment[start - 1]):
            parts.append(" ")
        parts.append(match.group())
        if end < len(segment) and _CJK_OR_FULLWIDTH.match(segment[end]):
            parts.append(" ")
        last = end
    parts.append(segment[last:])
    return "".join(parts)


# 無法轉為運算子的 LaTeX 指令（如 \Rightarrow、\quad）以此分隔，避免前後算式黏在一起
SEPARATOR = " ; "

# 可轉為 SymPy 名稱或運算子的 LaTeX 指令
_COMMAND_MAP: dict[str, str] = {
    "cdot": "*",
    "times": "*",
    "div": "/",
    "left": "",
    "right": "",
    **{name: name for name in ("pi", "theta", "alpha", "beta", "gamma", "sin", "cos", "tan", "log", "ln", "exp")},
}

_FRAC = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_SQRT = re.compile(r"\\sqrt\s*\{([^{}]*)\}")
_BRACED_POWER = re.compile(r"\^\s*\{([^{}]*)\}")
_COMMAND = re.compile(r"\\([a-zA-Z]+)")
_ESCAPED_SYMBOL = re.compile(r"\\.")  # \, \; \{ 等
_SIMPLE_NUMERATOR = re.compile(r"[0-9a-zA-Z.]+")  # 2x/3 = (2x)/3，不需括號
_SIMPLE_DENOMINATOR = re.compile(r"[0-9.]+|[a-zA-Z]")  # 1/2x ≠ 1/(2x)，僅單一數字或變數免括號


def _frac_to_plain(m: re.Match[str]) -> str:
    """\\frac{a}{b} → (a/b)，只在必要時為分子分母加括號，與 SymPy 輸出（如 5/6）一致。"""
    num, den = m[1].strip(), m[2].strip()
    num = num if _SIMPLE_NUMERATOR.fullmatch(num) else f"({num})"
    den = den if _SIMPLE_DENOMINATOR.fullmatch(den) else f"({den})"
    return f"({num}/{den})"


def latex_to_plain(text: str) -> str:
    """移除 `$`、展開 \\frac / \\sqrt、^ 轉為 **，其餘 LaTeX 指令轉為分隔符。"""
    text = text.replace("$", " ")
    for _ in range(3):  # 由內而外處理最多 3 層巢狀
        text = _FRAC.sub(_frac_to_plain, text)
        text = _SQRT.sub(r"sqrt(\1)", text)
    # x^{2} → x^2；x^{n+1} → x^(n+1)，與 SymPy 輸出格式一致
    text = _BRACED_POWER.sub(lambda m: f"^{m[1]}" if m[1].strip().isalnum() else f"^({m[1]})", text)
    text = _COMMAND.sub(lambda m: _COMMAND_MAP.get(m[1], SEPARATOR), text)
    text = _ESCAPED_SYMBOL.sub(" ", text)
    text = text.replace("{", "").replace("}", "")
    return text.replace("^", "**")
