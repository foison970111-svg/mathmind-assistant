"""修復 LLM 透過 JSON 回傳 LaTeX 時被吃掉的反斜線。

LLM 在 JSON 字串中寫單反斜線的 `\\frac` 時，JSON 解碼器會把 `\\f` 當成換頁字元（\\x0c），
畫面上就只剩 `rac{1}{2}`。常見受害者：

- `\\f` → \\x0c：`\\frac`、`\\forall`
- `\\b` → \\x08：`\\beta`、`\\binom`、`\\bar`
- `\\t` → \\x09（Tab）：`\\times`、`\\theta`、`\\tan`、`\\text`
- `\\r` → \\x0d：`\\right`、`\\rho`、`\\rangle`
- `\\n` → 換行：`\\neq`、`\\nabla`、`\\notin`（只還原這幾個，避免誤改正常換行）

\\x0c 與 \\x08 在正常文字中不會出現，一律還原；Tab、CR、換行在正常文字中可能合法，
只在後面緊接已知 LaTeX 指令名稱時才還原。另外修復前綴已完全遺失的裸露 `rac{...}{...}`。
"""

from __future__ import annotations

import re
from typing import Any, TypeVar

from pydantic import BaseModel

M = TypeVar("M", bound=BaseModel)

# 給所有「以 JSON 回傳 LaTeX」的 LLM prompt：從源頭避免反斜線被吃掉
LATEX_JSON_ESCAPE_RULE = (
    "你的輸出是 JSON：字串裡的 LaTeX 反斜線一律寫成雙反斜線（例如 \\\\frac 、 \\\\times 、 \\\\theta ），"
    "單反斜線的 \\f 、 \\t 會被 JSON 當成控制字元，公式就會變成「rac」「imes」而破圖。"
)

# 一定是被吃掉的反斜線（正常文字不會出現這兩個控制字元）
_ALWAYS_RESTORE: dict[str, str] = {"\x0c": "\\f", "\x08": "\\b"}

# 可能是合法空白，只在後面接「已知指令去掉首字母後的剩餘部分」時還原
# （JSON 把 \t 整個吃成 Tab，所以 \times 只剩 Tab + "imes"）；較長的名稱放前面
_TAB_COMMANDS = ("imes", "heta", "anh", "an", "ext", "riangle", "au", "frac", "o")  # \times \theta \tan ...
_CR_COMMANDS = ("ightarrow", "ight", "ho", "angle", "floor", "ceil")  # \rightarrow \right \rho ...
# 換行在正常文字很常見，只收不會誤判的指令（不收 \ne、\nu：行首的 "e.g."、"u" 會被誤改）
_NL_COMMANDS = ("eq", "abla", "otin")  # \neq \nabla \notin

_TAB_RE = re.compile("\t(" + "|".join(_TAB_COMMANDS) + r")(?![a-zA-Z])")
_CR_RE = re.compile("\r(" + "|".join(_CR_COMMANDS) + r")(?![a-zA-Z])")
_NL_RE = re.compile("\n(" + "|".join(_NL_COMMANDS) + r")(?![a-zA-Z])")
# 前綴 \f 完全遺失的分數：rac{a}{b}（前面不是英文字母或反斜線，避免誤改英文單字）
_BARE_FRAC = re.compile(r"(?<![A-Za-z\\])rac(?=\s*\{[^{}]*\}\s*\{)")


def repair_latex_escapes(text: str) -> str:
    """還原被 JSON 控制字元吃掉的 LaTeX 反斜線，並補回裸露 `rac{..}{..}` 的 `\\f`。可重複套用。"""
    if not text:
        return text
    for char, prefix in _ALWAYS_RESTORE.items():
        text = text.replace(char, prefix)
    text = _TAB_RE.sub(r"\\t\1", text)
    text = _CR_RE.sub(r"\\r\1", text)
    text = _NL_RE.sub(r"\\n\1", text)
    return _BARE_FRAC.sub(r"\\frac", text)


def _repair_value(value: Any) -> Any:
    if isinstance(value, str):
        return repair_latex_escapes(value)
    if isinstance(value, list):
        return [_repair_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _repair_value(item) for key, item in value.items()}
    return value


def repair_model_strings(model: M) -> M:
    """回傳所有字串欄位（含巢狀 list / dict / model）都經過 `repair_latex_escapes()` 的新模型。"""
    data = model.model_dump()
    repaired = _repair_value(data)
    if repaired == data:
        return model
    return type(model).model_validate(repaired)
