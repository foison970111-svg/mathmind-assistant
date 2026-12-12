"""自選「錯因 × 單元」即時生成練習題，與答錯後的錯題歸檔（弱點分析 → 客製練習 → 答錯再歸檔追蹤）。

- 生成：有 API Key 時由 Claude 依指定組合出題；無 Key、失敗或輸出不合格（如題目透露答案）時，
  依序降級至保底組合題庫 → 既有專屬陷阱題 → 該單元的變形題，確保離線也一定有一道真實的題目。
- 作答：轉成 `PracticeQuestion(kind="custom_combo")`，沿用相似題的作答橫幅、檢核與蘇格拉底防劇透引導。
- 歸檔：學生答錯（`judge_practice_mistake`）時，可自動或手動以 `archive_failed_practice_problem` 寫入病歷庫，
  同一題（problem_id）只歸檔一次。

`reference_answer` 只供 Guardrail 比對，不會顯示給學生。
"""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

from src.core.llm_client import create_client, parse_structured
from src.workflows.diagnosis.math_text import INLINE_MATH_SPACING_RULE
from src.workflows.diagnosis.socratic_guard import leaks_final_answer
from src.workflows.report.analytics import STRATEGY_TIPS
from src.workflows.report.db_client import DEFAULT_USER_ID, MistakeDBClient, MistakeRecord
from src.workflows.report.practice import (
    ERROR_LABELS,
    TRAP_BY_COMBO,
    TRAP_BY_ERROR,
    UNIT_VARIANTS,
    PracticeQuestion,
)

if TYPE_CHECKING:
    from anthropic import Anthropic

MATH_UNITS: list[str] = ["微積分", "三角函數", "二次曲線", "空間向量", "矩陣與線性變換", "複數與多項式", "機率與統計"]
StrategyLabel = Literal["從目標出發", "從條件出發", "從定義出發"]
STRATEGY_LABELS: list[str] = list(STRATEGY_TIPS)
DEFAULT_STRATEGY_BY_ERROR: dict[str, str] = {
    "計算錯誤": "從目標出發",
    "繞遠路": "從條件出發",
    "少用條件": "從條件出發",
    "方向錯誤": "從定義出發",
}
PRACTICE_RECORD_PREFIX = "[練習題] "

ProblemSource = Literal["llm", "fallback_bank", "curated_trap", "unit_variant"]


class GeneratedPracticeProblem(BaseModel):
    """依指定「錯因 × 單元」生成的練習題。"""

    problem_id: str = Field(description="依組合與題目內容產生的識別碼，用於防重複歸檔")
    error_type: str
    unit: str
    question_text: str = Field(description="題目（LaTeX）")
    strategy_label: str = Field(description="建議切入點：從目標／條件／定義出發")
    strategy: str = Field(description="建議切入策略的說明")
    trap_hint: str = Field(description="防劇透提示：點出易錯方向，不給答案")
    reference_answer: str | None = Field(default=None, description="最終答案，僅供 Guardrail 比對，不顯示")
    source: ProblemSource


class LLMGeneratedProblem(BaseModel):
    """Claude 出題的結構化輸出。"""

    question_text: str = Field(description="題目敘述（不含解答）")
    suggested_strategy: StrategyLabel = Field(description="建議切入點")
    trap_hint: str = Field(description="點出易錯方向的提示，不可給出答案或完整算式")
    reference_answer: str = Field(description="最終答案（只寫最終結果，例如 $(-3, 2)$ 或 $-23$）")


class _BankEntry(BaseModel):
    question_text: str
    strategy_label: str
    trap_hint: str
    reference_answer: str


# 保底組合題庫：答案已逐題驗算；reference_answer 只寫關鍵結果，Guardrail 才比對得到
FALLBACK_COMBO_BANK: dict[tuple[str, str], _BankEntry] = {
    ("方向錯誤", "二次曲線"): _BankEntry(
        question_text=r"已知拋物線 $(y - 2)^2 = -8(x + 1)$，試求其焦點坐標與準線方程式。",
        strategy_label="從定義出發",
        trap_hint=r"$4c = -8$ 的負號決定了開口方向；焦點與準線分別在頂點的兩側，各距離 $|c|$。",
        reference_answer="(-3, 2)",
    ),
    ("計算錯誤", "微積分"): _BankEntry(
        question_text=r"計算定積分 $\int_0^2 (x^2 - 2x)\,dx$ 的值。",
        strategy_label="從目標出發",
        trap_hint="寫出反導函數後先微分回去確認；代入上下限時是「上限減下限」，留意每一項的正負號。",
        reference_answer=r"-\frac{4}{3}",
    ),
    ("少用條件", "空間向量"): _BankEntry(
        question_text=(
            r"已知空間中兩非零向量 $\vec{a}$、$\vec{b}$ 滿足 $|\vec{a}| = 3$、$|\vec{b}| = 4$，"
            r"且 $\vec{a} + \vec{b}$ 與 $\vec{a} - 2\vec{b}$ 互相垂直，求 $\vec{a} \cdot \vec{b}$。"
        ),
        strategy_label="從條件出發",
        trap_hint=r"「互相垂直」代表內積為 $0$；展開後的 $\vec{a} \cdot \vec{a}$、$\vec{b} \cdot \vec{b}$ 要用題目給的長度代回。",
        reference_answer="-23",
    ),
    ("繞遠路", "三角函數"): _BankEntry(
        question_text=r"在 $\triangle ABC$ 中，已知 $a = 6$、$A = 30^\circ$，求 $\triangle ABC$ 的外接圓半徑 $R$。",
        strategy_label="從條件出發",
        trap_hint="已知一組「對邊與對角」時，有一個定理能直接連到外接圓半徑，不必先求其他邊角。",
        reference_answer="R = 6",
    ),
}

GENERATION_SYSTEM_PROMPT = f"""你是台灣高中數甲（108 課綱）資深數學家教，負責依學生指定的弱點組合現場出一題練習題。

要求：
1. 題目必須真實屬於指定單元，且設計上容易誘發指定錯因（例如：計算錯誤可設計負號、分數的易錯點；
   少用條件可設計隱含的限制條件；繞遠路可設計有捷徑定理可用的題目；方向錯誤可設計容易混淆的公式或方向）。
2. 題目需有唯一、可驗算的最終答案；請先自行完整解題並驗算，確認答案正確後再輸出。
3. question_text、trap_hint 都不可包含最終答案或完整解題過程。
4. reference_answer 只寫最終結果（例如 $(-3, 2)$、$-23$），不要寫推導。
5. 使用繁體中文，數學式使用 LaTeX（行內用 $...$）。{INLINE_MATH_SPACING_RULE}"""


def _problem_id(error_type: str, unit: str, question_text: str) -> str:
    digest = hashlib.sha256(f"{error_type}|{unit}|{question_text}".encode()).hexdigest()[:12]
    return f"gen_{digest}"


def _strategy_text(label: str) -> str:
    return f"{label}：{STRATEGY_TIPS.get(label, '')}"


class ComboProblemGenerator:
    """依「錯因 × 單元」出題；無 API Key 時 client 為 None，只使用保底題庫。"""

    def __init__(self, api_key: str | None = None) -> None:
        self.client: Anthropic | None = create_client(api_key)

    def generate(self, error_type: str, unit: str) -> GeneratedPracticeProblem:
        _validate_combo(error_type, unit)
        if (generated := self._generate_with_llm(error_type, unit)) is not None:
            return generated
        return fallback_problem(error_type, unit)

    def _generate_with_llm(self, error_type: str, unit: str) -> GeneratedPracticeProblem | None:
        if self.client is None:
            return None
        content = f"<error_type>{error_type}</error_type>\n<unit>{unit}</unit>"
        try:
            result = parse_structured(
                self.client, system=GENERATION_SYSTEM_PROMPT, content=content, output_model=LLMGeneratedProblem
            )
        except Exception:
            return None

        question, hint, answer = result.question_text.strip(), result.trap_hint.strip(), result.reference_answer.strip()
        # 題目或提示透露答案、或缺少內容時不採用，改用保底題庫
        if not question or not answer or leaks_final_answer(f"{question}\n{hint}", answer):
            return None
        return GeneratedPracticeProblem(
            problem_id=_problem_id(error_type, unit, question),
            error_type=error_type,
            unit=unit,
            question_text=question,
            strategy_label=result.suggested_strategy,
            strategy=_strategy_text(result.suggested_strategy),
            trap_hint=hint,
            reference_answer=answer,
            source="llm",
        )


def generate_combo_practice_problem(
    error_type: str, unit: str, generator: ComboProblemGenerator | None = None
) -> GeneratedPracticeProblem:
    """學生選好錯因與單元、按下「✨ 生成此組合練習題」時呼叫；無 API Key 時自動降級至保底題庫。"""
    return (generator or ComboProblemGenerator()).generate(error_type, unit)


def fallback_problem(error_type: str, unit: str) -> GeneratedPracticeProblem:
    """離線保底：組合題庫 → 既有專屬陷阱題 → 該單元的變形題（每個單元都有真實題目）。"""
    _validate_combo(error_type, unit)
    if (entry := FALLBACK_COMBO_BANK.get((error_type, unit))) is not None:
        return GeneratedPracticeProblem(
            problem_id=_problem_id(error_type, unit, entry.question_text),
            error_type=error_type,
            unit=unit,
            question_text=entry.question_text,
            strategy_label=entry.strategy_label,
            strategy=_strategy_text(entry.strategy_label),
            trap_hint=entry.trap_hint,
            reference_answer=entry.reference_answer,
            source="fallback_bank",
        )

    label = DEFAULT_STRATEGY_BY_ERROR[error_type]
    if (template := TRAP_BY_COMBO.get((error_type, unit))) is not None:
        source: ProblemSource = "curated_trap"
        hint = template.hint
    else:
        template = UNIT_VARIANTS[unit]
        source = "unit_variant"
        # 變形題本身不是為該錯因設計，補上該錯因的通用提醒
        hint = f"{template.hint}　另外，這次特別留意「{error_type}」：{TRAP_BY_ERROR[error_type].strategy}"
    return GeneratedPracticeProblem(
        problem_id=_problem_id(error_type, unit, template.prompt),
        error_type=error_type,
        unit=unit,
        question_text=template.prompt,
        strategy_label=label,
        strategy=template.strategy,
        trap_hint=hint,
        reference_answer=template.final_answer,
        source=source,
    )


def _validate_combo(error_type: str, unit: str) -> None:
    if error_type not in ERROR_LABELS:
        raise ValueError(f"不支援的錯因類型：{error_type}")
    if unit not in MATH_UNITS:
        raise ValueError(f"不支援的數學單元：{unit}")


SOURCE_NOTES: dict[str, str] = {
    "llm": "由 Claude 依此組合即時出題",
    "fallback_bank": "保底題庫：此組合的專屬題",
    "curated_trap": "保底題庫：此組合的專屬陷阱題",
    "unit_variant": "保底題庫：該單元變形題（尚無此組合專屬題）",
}


def to_practice_question(problem: GeneratedPracticeProblem) -> PracticeQuestion:
    """轉成相似題作答流程使用的題目，沿用作答橫幅、檢核與防劇透引導。"""
    keywords = [problem.strategy_label.removeprefix("從").removesuffix("出發"), *TRAP_BY_ERROR[problem.error_type].check_keywords]
    return PracticeQuestion(
        number=1,
        kind="custom_combo",
        title=f"自選組合練習｜{problem.error_type} × {problem.unit}",
        prompt=problem.question_text,
        strategy=problem.strategy,
        hint=problem.trap_hint,
        final_answer=problem.reference_answer,
        check_keywords=keywords,
        target_error=problem.error_type,
        target_category=problem.unit,
        optimized=problem.source in ("llm", "fallback_bank", "curated_trap"),
        optimization_note=SOURCE_NOTES[problem.source],
        problem_id=problem.problem_id,
        strategy_label=problem.strategy_label,
    )


_QUESTION_ENDINGS = ("?", "？", "嗎", "呢")
_ATTEMPT_SIGNAL = re.compile(r"[0-9=]|\$")


def judge_practice_mistake(question: PracticeQuestion, answer_text: str, draft_text: str = "") -> bool:
    """判斷學生這次作答是否答錯（離線規則）：

    - 作答或草稿含標準答案 → 答對；
    - 只是提問（如「答案是什麼？」）或沒有寫出任何數學內容 → 不算作答；
    - 寫出了數學結果但與標準答案不符 → 答錯。
    沒有標準答案的題目無法判斷，一律不算答錯。
    """
    if not question.final_answer:
        return False
    student_text = f"{answer_text}\n{draft_text}".strip()
    if leaks_final_answer(student_text, question.final_answer):
        return False
    is_question = answer_text.strip().rstrip("。.!！ ").endswith(_QUESTION_ENDINGS) and "=" not in answer_text
    return not is_question and _ATTEMPT_SIGNAL.search(student_text) is not None


def archive_failed_practice_problem(
    question: PracticeQuestion,
    wrong_attempt: str,
    db_client: MistakeDBClient,
    archived_ids: set[str],
    user_id: str = DEFAULT_USER_ID,
) -> MistakeRecord | None:
    """將答錯的自選組合練習題（連同學生的錯誤作答）寫入錯題病歷庫；同一題只歸檔一次。

    非自選組合題、缺少錯因／單元、或已歸檔過時回傳 None（不寫入）。
    """
    if (
        question.kind != "custom_combo"
        or question.problem_id is None
        or question.problem_id in archived_ids
        or question.target_error is None
        or question.target_category is None
    ):
        return None
    record = MistakeRecord(
        question_text=f"{PRACTICE_RECORD_PREFIX}{question.prompt}",
        draft_latex=wrong_attempt.strip(),
        error_type=question.target_error,
        strategy_used=question.strategy_label or DEFAULT_STRATEGY_BY_ERROR[question.target_error],
        concept_category=question.target_category,
        user_id=user_id,
    )
    saved = db_client.add_record(record)
    archived_ids.add(question.problem_id)
    return saved
