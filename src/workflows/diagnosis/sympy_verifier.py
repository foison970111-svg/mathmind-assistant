"""SymPy 驗算器：以符號運算檢查學生算式是否正確。

輸入可為 OCR / 學生輸入的混合文字（中文 + LaTeX），會先清洗並提取純數學算式。

注意：`standard_solution` 與 `detail` 可能包含標準答案，僅供內部診斷使用，
面向學生的輸出必須先經過 Guardrail 過濾。

安全性：輸入來自學生，而 SymPy 解析底層使用 eval，因此只允許白名單字元與名稱。
"""

from __future__ import annotations

import re
import unicodedata

import sympy as sp
from pydantic import BaseModel, Field
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from src.workflows.diagnosis.math_text import SEPARATOR, latex_to_plain

MAX_SEGMENT_LENGTH = 200

_TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application, convert_xor)

# 解析時唯一可用的名稱；不提供 builtins，未知名稱一律變成 Symbol
_ALLOWED_NAMES: dict[str, object] = {
    "__builtins__": {},
    **{
        name: getattr(sp, name)
        for name in (
            "Symbol", "Function", "Integer", "Float", "Rational",
            "sqrt", "sin", "cos", "tan", "log", "ln", "exp", "Abs", "pi", "E",
        )
    },
}

_CJK = re.compile(r"[　-〿㐀-鿿豈-﫿]+")  # 中文字與中文標點
_SEGMENT_SPLIT = re.compile(r"[;,\n:]")
_SAFE_CHARS = re.compile(r"[0-9a-zA-Z+\-*/().=\s]+")
_HAS_MATH = re.compile(r"[0-9=+\-*/]")
_ATTRIBUTE_ACCESS = re.compile(r"[a-zA-Z_)]\s*\.|\.\s*[a-zA-Z_(]")
_CHAINED_POWER = re.compile(r"\*\*[^+\-=]*\*\*")  # a**b**c 可能產生天文數字
_LARGE_EXPONENT = re.compile(r"\*\*\s*\(?\s*\d{4,}")


class VerificationResult(BaseModel):
    """驗算結果（內部使用，不可直接顯示給學生）。"""

    is_correct: bool = Field(description="最終結果或算式邏輯是否正確")
    standard_solution: str = Field(description="SymPy 計算出的標準答案或化簡結果")
    error_step_index: int | None = Field(default=None, description="第一個發生計算錯誤的步驟索引")
    detail: str = Field(description="計算對比結果詳細說明")


def extract_math_segments(text: str) -> list[str]:
    """從中文 + LaTeX 混合文字中提取可安全解析的純數學算式片段（依出現順序）。"""
    plain = latex_to_plain(unicodedata.normalize("NFKC", text))  # NFKC：全形符號轉半形
    plain = _CJK.sub(SEPARATOR, plain)
    segments = (s.strip() for s in _SEGMENT_SPLIT.split(plain))
    return [s for s in segments if _is_safe_segment(s)]


def _is_safe_segment(segment: str) -> bool:
    return (
        0 < len(segment) <= MAX_SEGMENT_LENGTH
        and _SAFE_CHARS.fullmatch(segment) is not None
        and _HAS_MATH.search(segment) is not None
        and _ATTRIBUTE_ACCESS.search(segment) is None
        and _CHAINED_POWER.search(segment) is None
        and _LARGE_EXPONENT.search(segment) is None
    )


def _parse(text: str) -> sp.Expr:
    return parse_expr(text, global_dict=dict(_ALLOWED_NAMES), transformations=_TRANSFORMATIONS)


def _parse_segment(segment: str) -> tuple[sp.Expr, str]:
    """解析算式片段，回傳 (可比較的運算式, 化簡後顯示字串)。

    等式 `lhs = rhs` 轉為 `lhs - rhs`；連等式只取最後一個等號兩側。
    """
    if "=" not in segment:
        expr = _parse(segment)
        return expr, str(sp.simplify(expr))

    *_, lhs_str, rhs_str = segment.split("=")
    if not lhs_str.strip() or not rhs_str.strip():
        raise ValueError(f"不完整的等式：{segment}")
    lhs, rhs = _parse(lhs_str), _parse(rhs_str)
    return lhs - rhs, f"{sp.simplify(lhs)} = {sp.simplify(rhs)}"


def _parse_last_segment(text: str) -> tuple[sp.Expr, str]:
    """取最後一個可成功解析的算式片段（通常為學生最新的計算步驟）。"""
    for segment in reversed(extract_math_segments(text)):
        try:
            return _parse_segment(segment)
        except Exception:
            continue
    raise ValueError("無法從輸入中提取可驗算的數學算式")


class SymPyVerifier:
    """利用 SymPy 進行代數化簡與等值比對。"""

    def verify_expression(self, expr_str: str, expected_val_str: str | None = None) -> VerificationResult:
        """清洗並化簡算式；若提供期望值，則比對兩者是否相等。"""
        try:
            parsed_expr, simplified = _parse_last_segment(expr_str)

            if expected_val_str:
                expected_expr, expected = _parse_last_segment(expected_val_str)
                is_equal = bool(sp.simplify(parsed_expr - expected_expr) == 0)
                return VerificationResult(
                    is_correct=is_equal,
                    standard_solution=simplified,
                    detail="計算精確匹配" if is_equal else f"計算不匹配，期望值為 {expected}，實算為 {simplified}",
                )

            return VerificationResult(
                is_correct=True,
                standard_solution=simplified,
                detail="算式化簡完成",
            )
        except Exception as e:
            return VerificationResult(
                is_correct=False,
                standard_solution="",
                detail=f"SymPy 解析或計算過程出錯: {e}",
            )
