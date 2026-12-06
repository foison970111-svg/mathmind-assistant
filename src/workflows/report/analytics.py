"""錯題弱點統計：彙整錯因、單元與切入策略分布，並產生個人化學習建議。"""

from __future__ import annotations

from collections import Counter

from pydantic import BaseModel, Field

from src.workflows.report.db_client import MistakeRecord

EMPTY_RECOMMENDATION = "目前病歷庫尚無錯題紀錄，上傳題目並點擊歸檔即可開始累積你的個人弱點分析！"
DEFAULT_ERROR_ADVICE = "建議重做同類型題目並檢視每一步推導依據。"

ERROR_ADVICE_MAP: dict[str, str] = {
    "計算錯誤": "代數化簡與移項時容易漏負號或抄錯係數，建議每寫兩行就做一次逆向驗算。",
    "繞遠路": "容易直接暴力展開算式，動筆前先花 15 秒觀察幾何對稱性或定義是否能簡化。",
    "少用條件": "常忽略題目給的隱藏條件（如範圍限制、初始條件），解題前請先逐句圈出所有已知數據。",
    "方向錯誤": "切入公式與題目所求目標脫節，建議先從『題目最後問什麼』倒推需要哪些中間變數。",
}


# 整體學習建議：每種錯因對應的「解題情境」與優先做法
# 錯因順序與診斷 Workflow 的 ErrorType 一致：計算錯誤、繞遠路、少用條件、方向錯誤
ERROR_SITUATIONS: dict[str, tuple[str, str]] = {
    "計算錯誤": ("動筆計算與化簡時", "每寫兩行做一次逆向驗算（代一個簡單數值檢查前後是否相等），展開與移項特別留意正負號"),
    "繞遠路": ("準備暴力展開或硬解聯立前", "先花 15 秒觀察對稱性、整體代換或定義能不能把計算變短"),
    "少用條件": ("讀題與條件檢核時", "動筆前逐句圈出所有條件；解完回頭逐一核對條件都用上了、答案落在範圍內"),
    "方向錯誤": ("選擇解題方向時", "先寫下「題目最後要求什麼」，再倒推需要哪個定義、公式或中間量"),
}
ERROR_STRENGTHS: dict[str, str] = {
    "計算錯誤": "代數化簡與運算穩定",
    "繞遠路": "解題路徑精簡、懂得找捷徑",
    "少用條件": "讀題時能完整掌握題目條件",
    "方向錯誤": "能選對解題方向與公式",
}
STRATEGY_TIPS: dict[str, str] = {
    "從目標出發": "先問「題目要求什麼」，倒推需要哪些中間量",
    "從條件出發": "把每個條件翻譯成算式，看看能推出什麼",
    "從定義出發": "回到名詞的定義或標準式，從最基本的關係開始",
}
STUCK_SITUATION = "卡住不知道怎麼開始時"
CONCEPT_SITUATION = "單元觀念補強"
MIN_RECORDS_FOR_PLAN = 3  # 紀錄少於此數時，整體建議僅供參考


class PriorityStep(BaseModel):
    """某個解題情境下的優先著手做法。"""

    situation: str = Field(description="解題情境，如「動筆計算與化簡時」")
    action: str = Field(description="該情境下優先採取的做法")
    reason: str = Field(description="排序依據，如「累計 3 次（60%）」")


class LearningPlan(BaseModel):
    """整體性學習建議：優勢與卡點對照，以及不同解題情境下的優先著手順序。"""

    overall: str = Field(description="一句話總結目前最該優先處理的方向")
    strengths: list[str] = Field(default_factory=list, description="相對穩定的能力")
    blockers: list[str] = Field(default_factory=list, description="主要卡點（依次數排序）")
    priorities: list[PriorityStep] = Field(default_factory=list, description="依優先順序排列的情境做法")
    data_sufficient: bool = Field(description=f"紀錄是否達 {MIN_RECORDS_FOR_PLAN} 題，足以支撐整體建議")


class WeaknessSummary(BaseModel):
    """學生錯題弱點統計摘要。"""

    total_mistakes: int = Field(description="累計錯題總數")
    error_type_counts: dict[str, int] = Field(default_factory=dict, description="4 大錯因次數統計")
    category_counts: dict[str, int] = Field(default_factory=dict, description="各數學單元錯題統計")
    strategy_counts: dict[str, int] = Field(default_factory=dict, description="建議切入策略統計")
    top_error_type: str | None = Field(default=None, description="最常犯的錯因")
    weakest_category: str | None = Field(default=None, description="最需要加強的數學單元")
    study_recommendations: list[str] = Field(default_factory=list, description="個人化學習調整建議")
    learning_plan: LearningPlan | None = Field(default=None, description="整體學習建議；無紀錄時為 None")


class MistakeAnalytics:
    """錯題病歷統計與弱點診斷分析器。"""

    def summarize(self, records: list[MistakeRecord]) -> WeaknessSummary:
        """統計錯題分布並判定弱點。

        次數相同時，取在 `records` 中最先出現者；搭配 `list_records()`（新到舊）即為最近一次出現的項目。
        """
        if not records:
            return WeaknessSummary(total_mistakes=0, study_recommendations=[EMPTY_RECOMMENDATION])

        error_counter = Counter(r.error_type for r in records)
        category_counter = Counter(r.concept_category for r in records)
        strategy_counter = Counter(r.strategy_used for r in records)

        top_error, top_error_count = error_counter.most_common(1)[0]
        weakest_category, weakest_count = category_counter.most_common(1)[0]

        recommendations = [
            f"🎯 **頭號盲點（{top_error}，累計 {top_error_count} 次）**："
            f"{ERROR_ADVICE_MAP.get(top_error, DEFAULT_ERROR_ADVICE)}",
            f"📚 **重點補強單元（{weakest_category}，累計 {weakest_count} 題）**："
            "建議搭配『🧠 觀念聯想』複習該單元的核心定義與 3 步思考路徑。",
        ]

        summary = WeaknessSummary(
            total_mistakes=len(records),
            error_type_counts=dict(error_counter),
            category_counts=dict(category_counter),
            strategy_counts=dict(strategy_counter),
            top_error_type=top_error,
            weakest_category=weakest_category,
            study_recommendations=recommendations,
        )
        return summary.model_copy(update={"learning_plan": build_learning_plan(summary)})


def _share(count: int, total: int) -> str:
    return f"累計 {count} 次（{round(count / total * 100)}%）"


def build_learning_plan(summary: WeaknessSummary) -> LearningPlan | None:
    """依錯因、單元與切入策略分布，產生優勢／卡點對照與各解題情境的優先著手順序。"""
    total = summary.total_mistakes
    if total == 0 or summary.top_error_type is None or summary.weakest_category is None:
        return None

    errors = summary.error_type_counts
    ranked_errors = sorted((e for e in errors if errors[e] > 0), key=lambda e: -errors[e])

    blockers = [f"{error}：{_share(errors[error], total)}" for error in ranked_errors]
    blockers.append(
        f"單元「{summary.weakest_category}」：累計 {summary.category_counts[summary.weakest_category]} 題，錯題最集中"
    )
    strengths = [
        f"{error}：目前沒有紀錄，{strength}" for error, strength in ERROR_STRENGTHS.items() if errors.get(error, 0) == 0
    ]
    if not strengths and len(ranked_errors) > 1:
        steadiest = ranked_errors[-1]
        strengths.append(f"{steadiest}：在四大錯因中佔比最低，{ERROR_STRENGTHS.get(steadiest, '相對穩定')}")

    priorities = [
        PriorityStep(situation=ERROR_SITUATIONS[error][0], action=ERROR_SITUATIONS[error][1], reason=_share(errors[error], total))
        for error in ranked_errors
        if error in ERROR_SITUATIONS
    ]
    if summary.strategy_counts:
        strategy, count = Counter(summary.strategy_counts).most_common(1)[0]
        tip = STRATEGY_TIPS.get(strategy, "先回到題目，想想已知與所求之間的關係")
        priorities.append(
            PriorityStep(
                situation=STUCK_SITUATION, action=f"優先試「{strategy}」：{tip}", reason=f"最常被建議的切入點（{count} 次）"
            )
        )
    priorities.append(
        PriorityStep(
            situation=CONCEPT_SITUATION,
            action=f"先用「🧠 觀念聯想」複習「{summary.weakest_category}」的核心定義與 3 步思考路徑，再做相似題第 2 題驗收",
            reason=f"錯題最集中的單元（{summary.category_counts[summary.weakest_category]} 題）",
        )
    )

    overall = (
        f"目前最需要優先處理的是「{summary.top_error_type}」，錯題最集中在「{summary.weakest_category}」；"
        "建議依下方順序調整做法，再用相似題驗收。"
    )
    return LearningPlan(
        overall=overall,
        strengths=strengths,
        blockers=blockers,
        priorities=priorities,
        data_sufficient=total >= MIN_RECORDS_FOR_PLAN,
    )
