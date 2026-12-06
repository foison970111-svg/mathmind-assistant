"""
temp.py — MathMind Assistant 功能升級規格與參考實作：
1. 在儀表板 / 練習橫幅中，允許學生「① 先選錯因 → ② 再選單元」後，點擊「✨ 生成此組合練習題」按鈕即時生成專屬練習題並顯示於橫幅中。
2. 學生作答該生成題時，沿用原本的蘇格拉底防劇透引導對話（不直接給答案，逐步追問）。
3. 若學生在作答這道生成練習題時發生錯誤（或診斷出錯因），允許自動或手動將這道練習題歸檔進 SQLite 錯題病歷庫（data/mathmind_mistakes.db），形成「弱點分析 → 客製生成練習 → 答錯再歸檔追蹤」的完整學習閉環。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


ERROR_TYPES: List[str] = ["計算錯誤", "繞遠路", "少用條件", "方向錯誤"]

MATH_UNITS: List[str] = [
    "微積分",
    "三角函數",
    "二次曲線",
    "空間向量",
    "矩陣與線性變換",
    "複數與多項式",
    "機率與統計",
]


@dataclass
class GeneratedPracticeProblem:
    """依指定「錯因 × 單元」即時生成的練習題結構"""

    problem_id: str
    error_type: str
    unit: str
    question_text: str
    suggested_strategy: str
    trap_hint: str
    reference_answer: str  # 僅供內部防劇透 Guardrail 比對，絕不直接顯示給學生
    source: str = "custom_generated"  # 區分內建題庫與即時組合生成題
    attempts: int = 0
    has_mistake: bool = False
    archived: bool = False
    history: List[Dict[str, str]] = field(default_factory=list)


# 離線 / 無 API Key 時的保底組合題庫（依錯因 × 單元對應）
FALLBACK_COMBO_BANK: Dict[tuple[str, str], Dict[str, str]] = {
    ("方向錯誤", "二次曲線"): {
        "question_text": (
            "已知拋物線 $(y - 2)^2 = -8(x + 1)$，試求其焦點座標與準線方程式。"
            "（提醒：先確認開口方向再代入焦距公式）"
        ),
        "suggested_strategy": "從定義出發",
        "trap_hint": "注意 $4c = -8$ 的負號代表開口朝左，焦點應往 $x$ 軸負向移動 $|c|$ 單位。",
        "reference_answer": "焦點 $(-3, 2)$，準線 $x = 1$",
    },
    ("計算錯誤", "微積分"): {
        "question_text": (
            "計算定積分 $\\int_0^2 (x^2 - 2x)\\,dx$ 的值。"
            "（請特別留意各項不定積分的正負號與上下限代入相減）"
        ),
        "suggested_strategy": "從目標出發",
        "trap_hint": "$-2x$ 的反導函數為 $-x^2$，代入 $x=2$ 時別把負號算成正號。",
        "reference_answer": "$-\\frac{4}{3}$",
    },
    ("少用條件", "空間向量"): {
        "question_text": (
            "已知空間中兩非零向量 $\\vec{a}, \\vec{b}$ 滿足 $|\\vec{a}| = 3$、$|\\vec{b}| = 4$，"
            "且 $\\vec{a} + \\vec{b}$ 與 $\\vec{a} - 2\\vec{b}$ 互相垂直，求 $\\vec{a} \\cdot \\vec{b}$。"
        ),
        "suggested_strategy": "從條件出發",
        "trap_hint": "題目給了「兩向量垂直」這個關鍵條件，代表內積為 $0$，展開後記得代回長度平方。",
        "reference_answer": "$\\frac{23}{2}$",
    },
    ("繞遠路", "三角函數"): {
        "question_text": (
            "在 $\\triangle ABC$ 中，已知 $a = 6$、$A = 30^\\circ$，求 $\\triangle ABC$ 的外接圓半徑 $R$。"
        ),
        "suggested_strategy": "從條件出發",
        "trap_hint": "已知一組對邊與對角時，直接使用正弦定理 $\\frac{a}{\\sin A} = 2R$ 即可，不必硬套餘弦定理。",
        "reference_answer": "$R = 6$",
    },
}


def build_generation_prompt(error_type: str, unit: str) -> str:
    """組裝給 LLM 生成專屬組合練習題的 Prompt"""
    return f"""你是台灣高中數甲（108課綱）資深數學家教。
請根據學生指定的弱點組合，現場出一題高三數甲等級的練習題：
- 目標誘發錯因：{error_type}
- 目標數學單元：{unit}

請嚴格遵守以下要求：
1. 題目必須真實屬於「{unit}」單元，且設計上容易讓學生犯下「{error_type}」（例如：計算錯誤可設計負號/分數易錯點；少用條件可設計隱含限制條件；繞遠路可設計有快捷定理可用；方向錯誤可設計易混淆的公式或開口/象限方向）。
2. 行內數學公式 `$...$` 與中文字、全形標點之間必須保留一個半形空格。
3. 僅輸出合法 JSON，包含以下四個欄位（不可有多餘說明文字）：
   - "question_text": 題目敘述（不含解答）
   - "suggested_strategy": 建議切入策略（從「從目標出發」「從條件出發」「從定義出發」三選一）
   - "trap_hint": 防劇透提示（點出容易踩坑的方向，絕不直接給出答案或完整算式）
   - "reference_answer": 最終標準答案（僅供系統內部比對防劇透用）
"""


def generate_combo_practice_problem(
    error_type: str,
    unit: str,
    llm_caller: Optional[Callable[[str], str]] = None,
) -> GeneratedPracticeProblem:
    """
    核心函式：當學生選好「錯因」與「單元」並按下「✨ 生成此組合練習題」時呼叫。
    - 若有傳入 llm_caller（或環境有 ANTHROPIC_API_KEY），呼叫模型即時出題；
    - 若無 API Key 或解析失敗，自動安全降級至 FALLBACK_COMBO_BANK / 通用模板，確保離線與 pytest 穩定運作。
    """
    if error_type not in ERROR_TYPES:
        raise ValueError(f"不支援的錯因類型：{error_type}")
    if unit not in MATH_UNITS:
        raise ValueError(f"不支援的數學單元：{unit}")

    problem_id = f"gen_{error_type}_{unit}"

    if llm_caller is not None:
        try:
            raw = llm_caller(build_generation_prompt(error_type, unit))
            data = json.loads(raw.strip())
            return GeneratedPracticeProblem(
                problem_id=problem_id,
                error_type=error_type,
                unit=unit,
                question_text=data["question_text"],
                suggested_strategy=data.get("suggested_strategy", "從條件出發"),
                trap_hint=data.get("trap_hint", "先確認題目給定的條件與目標。"),
                reference_answer=data["reference_answer"],
            )
        except Exception:
            pass  # 失敗時平順降級至保底題庫

    fallback = FALLBACK_COMBO_BANK.get(
        (error_type, unit),
        {
            "question_text": (
                f"【{unit} × {error_type} 專項練習】請試著分析並求解下列 {unit} 典型問題："
                f"已知條件與目標如題所示，請寫出你的第一步切入式子與推理過程。"
            ),
            "suggested_strategy": "從條件出發",
            "trap_hint": f"作答時請特別留意「{error_type}」的常見陷阱，先檢查條件是否全數用上。",
            "reference_answer": "（依各小題標準推導結果檢核）",
        },
    )

    return GeneratedPracticeProblem(
        problem_id=problem_id,
        error_type=error_type,
        unit=unit,
        question_text=fallback["question_text"],
        suggested_strategy=fallback["suggested_strategy"],
        trap_hint=fallback["trap_hint"],
        reference_answer=fallback["reference_answer"],
    )


def archive_failed_practice_problem(
    problem: GeneratedPracticeProblem,
    student_wrong_attempt: str,
    db_client: Any,
    mistake_record_cls: Any,
) -> bool:
    """
    閉環歸檔邏輯：
    當學生在作答這題「生成練習題」時答錯（problem.has_mistake == True）且尚未歸檔，
    將這道練習題連同學生實際寫錯的算式歸檔進 SQLite 錯題病歷庫（MistakeDBClient）。
    """
    if not problem.has_mistake or problem.archived:
        return False

    record = mistake_record_cls(
        question_text=f"[練習題] {problem.question_text}",
        student_draft=student_wrong_attempt,
        error_type=problem.error_type,
        strategy_used=problem.suggested_strategy,
        concept_category=problem.unit,
    )
    db_client.add_record(record)
    problem.archived = True
    return True