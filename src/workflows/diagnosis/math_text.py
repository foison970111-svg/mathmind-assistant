"""數學文字處理：

- `latex_to_plain()`：將 LaTeX 轉為 SymPy 風格的純文字算式，供 SymPyVerifier（解析前清洗）
  與 SocraticGuard（防劇透比對前標準化）共用，確保兩邊對同一個算式產生一致的表示。
- `space_inline_math()`：顯示前的行內公式正規化，避免 `$...$` 緊貼中文或全形標點而無法渲染。
- `normalize_math_display()`：所有給學生看的文字在 `st.markdown()` 前的統一淨化
  （修復 JSON 吃掉的反斜線 → 還原字面換行 → 修復未閉合的 `$$` → 把裸露的 LaTeX 算式包進 `$...$`
  → 行內公式補空格）。
"""

from __future__ import annotations

import re
from collections.abc import Callable

from src.core.latex_repair import LATEX_JSON_ESCAPE_RULE, repair_latex_escapes

# 給 LLM 的輸出規範：與 space_inline_math() 搭配，從源頭減少緊貼的情形
INLINE_MATH_SPACING_RULE = (
    "行內 $...$ 公式與中文字或全形標點之間請留一個半形空格，"
    "例如「題目給的是 $\\frac{dp}{dt}$ ，不是 $\\frac{dx}{dt}$ 」，否則公式可能無法正確顯示。"
    "所有數學符號與算式（如 $\\frac{1}{2} x^2$ 、 $\\int$ 、 $x^2$ ）都必須用 $...$ 包裹，不可裸露在文字中。"
) + LATEX_JSON_ESCAPE_RULE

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


# 數學片段可用的半形字元（不含 $、*、|，避免吃到 Markdown 粗體或表格）
_MATH_RUN = re.compile(r"[A-Za-z0-9\\{}^_+\-/=()\[\].,<>!' \t]+")
_LATEX_COMMAND = re.compile(r"\\[a-zA-Z]+")
_TRIM_CHARS = " \t.,"


def _wrap_bare_latex(segment: str) -> str:
    """把 `$...$` 外裸露、含 LaTeX 指令的算式片段（如 `\\frac{1}{2} x^2`）包進 `$...$`。"""

    def wrap(match: re.Match[str]) -> str:
        run = match.group()
        if not _LATEX_COMMAND.search(run):
            return run
        core = run.strip(_TRIM_CHARS)
        start = run.index(core)
        end = start + len(core)
        return f"{run[:start]}${core}${run[end:]}"

    return _MATH_RUN.sub(wrap, segment)


def _outside_math(text: str, transform: Callable[[str], str]) -> str:
    """只對 `$$...$$` 與行內 `$...$` 以外的文字套用 transform（公式內部不動）。"""
    parts: list[str] = []
    last = 0
    for block in _DISPLAY_MATH.finditer(text):
        parts.append(_outside_inline(text[last : block.start()], transform))
        parts.append(block.group())
        last = block.end()
    parts.append(_outside_inline(text[last:], transform))
    return "".join(parts)


def _outside_inline(segment: str, transform: Callable[[str], str]) -> str:
    parts: list[str] = []
    last = 0
    for match in _INLINE_MATH.finditer(segment):
        parts.append(transform(segment[last : match.start()]))
        parts.append(match.group())
        last = match.end()
    parts.append(transform(segment[last:]))
    return "".join(parts)


# 字面上的反斜線 + n（LLM／OCR 把換行雙重跳脫的結果）；前面不能是反斜線（雙反斜線是 LaTeX 換行）
_LITERAL_NEWLINE = re.compile(r"(?<!\\)\\n([A-Za-z]*)")
# 以 n 開頭的 LaTeX 指令（去掉首字母 n 後的剩餘部分），遇到時保留原樣、不當成換行
_N_COMMAND_TAILS = frozenset(
    {
        "e", "eq", "eg", "u", "i", "abla", "ot", "otin", "exists", "leq", "geq", "less", "gtr", "mid",
        "parallel", "subseteq", "supseteq", "sim", "cong", "leftarrow", "rightarrow", "Leftarrow",
        "Rightarrow", "leftrightarrow", "Leftrightarrow", "earrow", "warrow", "atural", "ewline",
        "olimits", "oindent", "ormalsize", "vdash", "prec", "succ",
    }
)
# Markdown 硬換行：單一換行會被併成同一段，行尾兩個空白才會真的分行
MARKDOWN_LINE_BREAK = "  \n"
_DISPLAY_DELIMITER = "$$"


def restore_literal_newlines(text: str, newline: str = "\n") -> str:
    r"""把字面上的 `\n`（如 `\n(1)`、`\n$$`、`\n7.`）還原為真正的換行；`\neq`、`\nu`、`\nabla` 等指令不動。"""

    def restore(match: re.Match[str]) -> str:
        letters = match.group(1)
        if letters in _N_COMMAND_TAILS:
            return match.group()
        return newline + letters

    return _LITERAL_NEWLINE.sub(restore, text)


def _is_pure_opener(line: str) -> bool:
    """該行最後一個 `$$` 之後沒有內容（如 `$$` 或 `令 $$`），代表區塊公式從下一行開始。"""
    return line.rstrip().endswith(_DISPLAY_DELIMITER)


def _close_unpaired_line(line: str) -> str:
    """單行內有不成對的 `$$`：成對的區塊保留，落單的 `$$...` 改為行內公式 `$...$`。"""
    pieces = line.split(_DISPLAY_DELIMITER)
    prefix = _DISPLAY_DELIMITER.join(pieces[:-1])
    tail = pieces[-1]
    core = tail.strip()
    if not core:
        return prefix.rstrip()
    if "$" in core:
        return prefix + tail
    leading = tail[: len(tail) - len(tail.lstrip())]
    trailing = tail[len(tail.rstrip()) :]  # 保留行尾的 Markdown 硬換行空白
    return f"{prefix}{leading}${core}${trailing}"


def fix_display_math(text: str) -> str:
    """修復不成對的 `$$` 區塊公式，避免 KaTeX 因缺少結尾 `$$` 而整段變紅字。

    - 跨行但成對的區塊（`$$` 位於行尾、於後面某行閉合）合併為單行 `$$ ... $$`；
    - 其餘落單的 `$$...`（如行首 `$$= 3x - 1 + 4x` 卻沒有結尾）轉為成對的行內公式 `$...$`。
    """
    if _DISPLAY_DELIMITER not in text:
        return text
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.count(_DISPLAY_DELIMITER) % 2 == 0:
            out.append(line)
            i += 1
            continue
        closing = next(
            (k for k in range(i + 1, len(lines)) if lines[k].count(_DISPLAY_DELIMITER) % 2 == 1),
            None,
        )
        if closing is not None and _is_pure_opener(line):
            merged = " ".join(part.strip() for part in lines[i : closing + 1] if part.strip())
            out.append(_close_unpaired_line(merged) if merged.count(_DISPLAY_DELIMITER) % 2 else merged)
            i = closing + 1
            continue
        out.append(_close_unpaired_line(line))
        i += 1
    return "\n".join(out)


def normalize_math_display(text: str) -> str:
    """給學生看的文字在 `st.markdown()` 前的統一淨化（只影響顯示，不改動原始資料；可重複套用）。

    1. 還原 JSON 吃掉的反斜線（`\\x0crac` → `\\frac`、`\\x09imes` → `\\times`）與裸露的 `rac{..}{..}`；
    2. 字面上的反斜線 + n 還原為 Markdown 硬換行（`restore_literal_newlines()`）；
    3. 不成對的 `$$` 改為行內公式、跨行區塊合併為單行（`fix_display_math()`）；
    4. `$...$` 外裸露的 LaTeX 算式片段（如 `\\frac{1}{2} x^2`）包進 `$...$`；
    5. 行內公式與中文字／全形標點之間補半形空格（`space_inline_math()`）。
    """
    if not text:
        return text
    text = repair_latex_escapes(text)
    text = restore_literal_newlines(text, MARKDOWN_LINE_BREAK)
    text = fix_display_math(text)
    text = _outside_math(text, _wrap_bare_latex)
    return space_inline_math(text)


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
