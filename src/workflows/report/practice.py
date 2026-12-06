"""相似題組合練習：依弱點統計組出 2～3 題相似題，並檢核學生的作答與判斷。

題目來自預先撰寫、答案經驗算的題庫（離線可用，零 API 成本）：
- 第 1 題｜最高頻錯因陷阱題：含同類陷阱，附建議切入策略與防劇透提示。
- 第 2 題｜最弱單元變形題：調整條件或問法（不只換數字），驗收單元觀念與切入點。
- 第 3 題｜錯因 × 單元判斷題：學生先選錯因、再選單元並說明理由（紀錄達 3 題才出）。

優化標示：使用「專屬撰寫」內容者為已優化；退回通用模板或資料量不足者為待優化，
方便逐一檢視哪些子區塊、哪些「錯因 × 單元」組合已調校。

`final_answer` 只供防劇透 Guardrail 比對，不會顯示給學生。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from src.workflows.diagnosis.socratic_guard import leaks_final_answer
from src.workflows.report.analytics import ERROR_ADVICE_MAP, MIN_RECORDS_FOR_PLAN, WeaknessSummary
from src.workflows.report.workflow import ERROR_TYPE_LABELS

ERROR_LABELS: list[str] = list(ERROR_TYPE_LABELS.values())
FALLBACK_UNITS: tuple[str, ...] = ("二次曲線", "微積分", "空間向量")
MIN_RECORDS_FOR_COMBO = MIN_RECORDS_FOR_PLAN  # 紀錄達此數才出第 3 題（錯因 × 單元判斷）

PracticeKind = Literal["error_trap", "unit_variant", "error_unit_combo", "custom_combo"]


class ProblemTemplate(BaseModel):
    """題庫中的一題。"""

    prompt: str = Field(description="題目（LaTeX）")
    strategy: str = Field(description="建議切入策略")
    hint: str = Field(description="防劇透提示：只點方向，不給答案")
    final_answer: str | None = Field(default=None, description="最終解答，僅供 Guardrail 比對")
    check_keywords: list[str] = Field(default_factory=list, description="作答中出現任一關鍵字即視為有依建議調整做法")


# ---------- 第 1 題：錯因陷阱題 ----------

# 錯因 × 單元專屬陷阱題（已優化）
TRAP_BY_COMBO: dict[tuple[str, str], ProblemTemplate] = {
    ("計算錯誤", "二次曲線"): ProblemTemplate(
        prompt=r"拋物線 $(y+2)^2 = -8(x-1)$ 的頂點、焦點坐標與開口方向各為何？",
        strategy="讀出頂點時注意括號內的正負號；$4c$ 的正負決定開口方向，算完把焦點代回定義驗算。",
        hint="括號裡是 $y+2$ 不是 $y-2$；右邊的 $-8$ 告訴你 $c$ 的正負號。",
        final_answer="(-1, -2)",
        check_keywords=["驗算", "正負", "符號", "代回", "檢查", "4c"],
    ),
    ("計算錯誤", "微積分"): ProblemTemplate(
        prompt=r"計算 $\int_0^1 (x^2 - 2x)\,dx$。",
        strategy="寫出反導函數後，先對它微分一次確認能回到被積函數，再代上下限。",
        hint="$-2x$ 的反導函數要保留負號；代上下限時是「上限減下限」。",
        final_answer=r"-\frac{2}{3}",
        check_keywords=["驗算", "微分回去", "微分", "檢查", "正負", "負號"],
    ),
    ("少用條件", "微積分"): ProblemTemplate(
        prompt=r"已知 $f'(x) = 2x$ 且 $f(1) = 4$，求 $f(x)$。",
        strategy="積分後別忘了積分常數；把題目給的 $f(1) = 4$ 代入才能確定它。",
        hint="反導函數有無限多個，題目多給的那個條件就是用來挑出其中一個的。",
        final_answer="x^2 + 3",
        check_keywords=["f(1)", "常數", "C", "條件", "代入"],
    ),
    ("方向錯誤", "二次曲線"): ProblemTemplate(
        prompt=r"已知拋物線的焦點為 $(0, 2)$、準線為 $y = -2$，求拋物線方程式。",
        strategy="從定義出發：拋物線上任一點到焦點的距離 = 到準線的距離。",
        hint="先畫出焦點與準線的位置，判斷開口朝哪個方向，再決定用哪一種標準式。",
        final_answer="x^2 = 8y",
        check_keywords=["定義", "距離", "焦點", "準線", "開口"],
    ),
    ("繞遠路", "空間向量"): ProblemTemplate(
        prompt=r"求一個同時垂直於 $\vec{u} = (1, 0, 1)$ 與 $\vec{v} = (0, 1, 1)$ 的向量。",
        strategy="想找「同時垂直兩向量」的向量，外積一步就能得到，不必設未知數解聯立。",
        hint="$\\vec{u} \\times \\vec{v}$ 的方向和 $\\vec{u}$、$\\vec{v}$ 有什麼關係？",
        final_answer="(-1, -1, 1)",
        check_keywords=["外積", "cross", "×", "\\times"],
    ),
}

# 只依錯因的通用陷阱題（待優化：尚未針對該單元撰寫）
TRAP_BY_ERROR: dict[str, ProblemTemplate] = {
    "計算錯誤": ProblemTemplate(
        prompt=r"化簡 $(2x-3)^2 - (x+1)(x-1)$。",
        strategy="展開後代一個簡單的數（例如 $x = 1$）到原式與化簡結果，檢查兩邊是否相等。",
        hint="減號後面的整個乘積要加括號，展開時每一項都要變號。",
        final_answer="3x^2 - 12x + 10",
        check_keywords=["驗算", "代入", "代回", "x=1", "x = 1", "檢查"],
    ),
    "繞遠路": ProblemTemplate(
        prompt=r"已知 $x + \frac{1}{x} = 4$，求 $x^2 + \frac{1}{x^2}$。",
        strategy="先觀察目標式和條件的關係，試著對條件整體平方，不必先解出 $x$。",
        hint="$\\left(x + \\frac{1}{x}\\right)^2$ 展開後會出現什麼？",
        final_answer="14",
        check_keywords=["平方", "整體", "不用解", "不必解", "配方", "代換"],
    ),
    "少用條件": ProblemTemplate(
        prompt=r"已知 $x < 0$ 且 $x^2 + x - 6 = 0$，求 $x$。",
        strategy="解完方程式後，回頭逐一檢查每個解是否符合題目的所有條件。",
        hint="方程式可能有兩個解，題目還給了一個限制。",
        final_answer="x = -3",
        check_keywords=["x<0", "x < 0", "條件", "不合", "捨去", "檢查"],
    ),
    "方向錯誤": ProblemTemplate(
        prompt=r"求原點到直線 $3x + 4y - 6 = 0$ 的距離。",
        strategy="先確認題目要求的是哪一種量，再找出對應的公式（點到直線距離）。",
        hint="不需要求交點或斜率，有一個公式可以直接用。",
        final_answer=r"\frac{6}{5}",
        check_keywords=["距離公式", "點到直線", "公式", "要求", "目標"],
    ),
}

# ---------- 第 2 題：單元變形題 ----------

UNIT_VARIANTS: dict[str, ProblemTemplate] = {
    "二次曲線": ProblemTemplate(
        # 注意：答案不可與其他題目（如第 3 題情境引用的 $(y-1)^2 = 4(x-2)$）相同，否則同頁並列時會互相劇透
        prompt=r"反過來問：某拋物線的頂點為 $(-1, 2)$、焦點為 $(-1, 5)$，求它的方程式與準線。",
        strategy="從定義出發：頂點到焦點的距離就是 $|c|$，焦點在頂點的哪一側決定開口方向。",
        hint="這次是已知焦點求方程式；準線和焦點會分別在頂點的兩側。",
        final_answer="(x+1)^2 = 12(y-2)",
        check_keywords=["定義", "c", "頂點", "距離", "開口"],
    ),
    "微積分": ProblemTemplate(
        prompt=(
            r"長方形的長 $x$ 以每秒 3 公分增加、寬 $y$ 以每秒 2 公分減少；"
            r"當 $x = 12$、$y = 5$ 時，面積的變化率為何？"
        ),
        strategy="先寫出面積與長、寬的關係，再兩邊同時對 $t$ 微分（記得乘積法則）。",
        hint="「減少」代表哪一個變化率是負的？",
        final_answer="-9",
        check_keywords=["對 t 微分", "乘積", "dA/dt", "變化率", "微分"],
    ),
    "空間向量": ProblemTemplate(
        prompt=r"平面 $E$ 通過 $(1, 0, 0)$、$(0, 1, 0)$、$(0, 0, 1)$ 三點。改問：原點到平面 $E$ 的距離為何？",
        strategy="先找出平面的法向量（外積，或觀察截距式），寫出平面方程式後代入點到平面距離公式。",
        hint="三點都落在坐標軸上，平面方程式可以用截距式直接寫出來。",
        final_answer=r"\frac{1}{\sqrt{3}}",
        check_keywords=["法向量", "外積", "截距", "距離"],
    ),
    "三角函數": ProblemTemplate(
        prompt=r"若 $\sin\theta + \cos\theta = \frac{1}{2}$，求 $\sin\theta\cos\theta$。",
        strategy=r"把條件兩邊平方，搭配 $\sin^2\theta + \cos^2\theta = 1$。",
        hint=r"不需要求出 $\theta$ 本身。",
        final_answer=r"-\frac{3}{8}",
        check_keywords=["平方", "恆等", "sin^2", "不用求"],
    ),
    "機率與統計": ProblemTemplate(
        prompt="擲一顆公正骰子兩次，已知兩次點數和為 8，求第一次擲出 3 的機率。",
        strategy="條件機率：先列出「點數和為 8」的所有情形，作為新的樣本空間。",
        hint="已知條件會把樣本空間縮小。",
        final_answer=r"\frac{1}{5}",
        check_keywords=["條件機率", "樣本空間", "列出", "和為 8"],
    ),
    "矩陣與線性變換": ProblemTemplate(
        prompt=r"矩陣 $A = \begin{bmatrix} 2 & 1 \\ 0 & 3 \end{bmatrix}$。改問：$A$ 的特徵值為何？",
        strategy=r"解特徵方程式 $\det(A - \lambda I) = 0$。",
        hint="這是上三角矩陣，行列式會變得很好算。",
        final_answer="2, 3",
        check_keywords=["det", "行列式", "特徵方程式", "lambda", "λ"],
    ),
    "複數與多項式": ProblemTemplate(
        prompt=r"多項式 $f(x)$ 除以 $x - 1$ 餘 3，除以 $x + 2$ 餘 $-3$。求 $f(x)$ 除以 $(x - 1)(x + 2)$ 的餘式。",
        strategy="餘式定理：除式是二次，所以設餘式為一次式 $ax + b$，再代入兩個條件。",
        hint="除以 $x - 1$ 的餘數等於 $f(1)$。",
        final_answer="2x + 1",
        check_keywords=["餘式定理", "ax+b", "ax + b", "代入"],
    ),
}


def generic_unit_variant(category: str) -> ProblemTemplate:
    """題庫尚未收錄該單元時的通用變形題（待優化）。"""
    return ProblemTemplate(
        prompt=(
            f"從你最近歸檔的「{category}」錯題中挑一題，改變其中一個條件或問法"
            "（例如把「求最大值」改成「求最小值」、或已知與所求互換）後重新作答，並寫下兩次做法的差別。"
        ),
        strategy="先寫下改了哪個條件，再判斷原本的切入點是否仍然適用。",
        hint="改掉一個條件後，原本用到的定義或公式還成立嗎？",
        check_keywords=["條件", "差別", "改", "切入"],
    )


# ---------- 第 3 題：錯因 × 單元情境 ----------

COMBO_SCENARIOS: dict[tuple[str, str], ProblemTemplate] = {
    ("計算錯誤", "二次曲線"): ProblemTemplate(
        prompt=r"某生把 $(y-1)^2 = 4(x-2)$ 展開成 $y^2 - 2y + 1 = 4x - 2$，接著往下求焦點。",
        strategy="先找出第一個出問題的那一步，再判斷屬於哪一種錯因。",
        hint="逐項比對展開前後，等號右邊是否真的相等？",
        check_keywords=["4×2", "4*2", "乘", "展開", "-8", "4x-8", "4x - 8"],
    ),
    ("計算錯誤", "微積分"): ProblemTemplate(
        prompt=r"某生計算 $\int_0^1 (x^2 - 2x)\,dx$ 時，把反導函數寫成 $\frac{1}{3}x^3 + x^2$。",
        strategy="先找出第一個出問題的那一步，再判斷屬於哪一種錯因。",
        hint="把他寫的反導函數微分回去，會得到原本的被積函數嗎？",
        check_keywords=["負號", "正負", "微分回去", "-x^2", "符號"],
    ),
    ("少用條件", "微積分"): ProblemTemplate(
        prompt=r"題目給了 $f'(x) = 2x$ 與 $f(1) = 4$，某生寫出 $f(x) = x^2$ 後就直接拿來求 $f(3)$。",
        strategy="先找出第一個出問題的那一步，再判斷屬於哪一種錯因。",
        hint="題目給的每個條件，他都用到了嗎？",
        check_keywords=["f(1)", "常數", "C", "條件", "代入"],
    ),
    ("少用條件", "二次曲線"): ProblemTemplate(
        prompt="題目說明拋物線「開口向左」，某生解出兩個可能的方程式後，兩個都當成答案寫上去。",
        strategy="先找出第一個出問題的那一步，再判斷屬於哪一種錯因。",
        hint="題目敘述中有沒有可以用來篩選答案的資訊？",
        check_keywords=["開口", "向左", "篩選", "條件", "捨去"],
    ),
    ("方向錯誤", "二次曲線"): ProblemTemplate(
        prompt=r"題目給焦點 $(0, 2)$ 與準線 $y = -2$ 求曲線方程式，某生直接套用橢圓標準式 $\frac{x^2}{a^2} + \frac{y^2}{b^2} = 1$ 開始解。",
        strategy="先找出第一個出問題的那一步，再判斷屬於哪一種錯因。",
        hint="「一個焦點加一條準線」對應的是哪一種曲線的定義？",
        check_keywords=["拋物線", "定義", "準線", "距離"],
    ),
    ("方向錯誤", "微積分"): ProblemTemplate(
        prompt=r"題目求曲線 $y = x(2 - x)$ 與 $x$ 軸圍成的面積，某生求出函數的最大值後就把它當成答案。",
        strategy="先找出第一個出問題的那一步，再判斷屬於哪一種錯因。",
        hint="「面積」和「最大值」分別要用什麼工具求？",
        check_keywords=["積分", "定積分", "面積", "交點"],
    ),
    ("繞遠路", "空間向量"): ProblemTemplate(
        prompt=r"要找同時垂直 $(1, 0, 1)$ 與 $(0, 1, 1)$ 的向量，某生設 $(a, b, c)$ 列出聯立方程式，算了兩頁才解出。",
        strategy="先找出第一個出問題的那一步，再判斷屬於哪一種錯因。",
        hint="有沒有一個運算可以直接得到「同時垂直兩向量」的向量？",
        check_keywords=["外積", "cross", "×"],
    ),
    ("繞遠路", "微積分"): ProblemTemplate(
        prompt=r"求 $\frac{d}{dx}(x^2 + 1)^{10}$，某生先用二項式定理把 $(x^2 + 1)^{10}$ 全部展開，再逐項微分。",
        strategy="先找出第一個出問題的那一步，再判斷屬於哪一種錯因。",
        hint="合成函數有更直接的微分方法。",
        check_keywords=["鏈鎖律", "連鎖律", "合成", "不用展開"],
    ),
}
DEFAULT_COMBO: tuple[str, str] = ("計算錯誤", "二次曲線")


class PracticeQuestion(BaseModel):
    """相似題組合中的一題。"""

    number: int = Field(description="題號（1 起算）")
    kind: PracticeKind
    title: str
    prompt: str
    strategy: str
    hint: str
    final_answer: str | None = Field(default=None, description="最終解答，僅供 Guardrail 比對，不顯示")
    check_keywords: list[str] = Field(default_factory=list)
    target_error: str | None = Field(default=None, description="陷阱題／判斷題對應的錯因")
    target_category: str | None = Field(default=None, description="變形題／判斷題對應的單元")
    error_choices: list[str] = Field(default_factory=list, description="判斷題：錯因選項")
    unit_choices: list[str] = Field(default_factory=list, description="判斷題：單元選項")
    optimized: bool = Field(description="是否使用專屬撰寫的內容（已優化）")
    optimization_note: str = Field(description="優化狀態說明")
    problem_id: str | None = Field(default=None, description="自選組合生成題的識別碼（防重複歸檔）")
    strategy_label: str | None = Field(default=None, description="自選組合生成題的切入點標籤（歸檔用）")


class PracticeSet(BaseModel):
    """依弱點統計組出的相似題組合（2～3 題）。"""

    questions: list[PracticeQuestion]


class PracticeSession(BaseModel):
    """進行中的相似題作答狀態（存放於 session_state）。"""

    practice_set: PracticeSet
    index: int = 0
    attempts: int = 0
    has_mistake: bool = Field(default=False, description="本題作答是否被判定答錯（自選組合生成題）")
    wrong_attempt: str = Field(default="", description="最近一次答錯的作答內容（歸檔用）")

    @property
    def current(self) -> PracticeQuestion:
        return self.practice_set.questions[self.index]

    @property
    def has_next(self) -> bool:
        return self.index + 1 < len(self.practice_set.questions)


class PracticeFeedback(BaseModel):
    """作答檢核結果（離線規則判斷，不含答案）。"""

    followed_strategy: bool = Field(description="作答是否看得出依建議策略調整做法")
    error_correct: bool | None = Field(default=None, description="判斷題：錯因是否選對；未作答為 None")
    unit_correct: bool | None = Field(default=None, description="判斷題：單元是否選對；未作答為 None")
    feedback: str = Field(description="給學生的回饋（已過 Guardrail）")


class SectionStatus(BaseModel):
    """報告／練習子區塊的優化狀態。"""

    key: str
    title: str
    optimized: bool
    note: str


def build_practice_set(summary: WeaknessSummary) -> PracticeSet | None:
    """依錯題資料量組出 2～3 題相似題；無紀錄時回傳 None。"""
    if summary.total_mistakes == 0 or summary.top_error_type is None or summary.weakest_category is None:
        return None
    questions = [
        _trap_question(summary.top_error_type, summary.weakest_category),
        _variant_question(summary.weakest_category),
    ]
    if summary.total_mistakes >= MIN_RECORDS_FOR_COMBO:
        questions.append(_combo_question(summary))
    return PracticeSet(questions=questions)


def _trap_question(error: str, category: str) -> PracticeQuestion:
    template = TRAP_BY_COMBO.get((error, category))
    optimized = template is not None
    if template is None:
        template = TRAP_BY_ERROR.get(error, TRAP_BY_ERROR["計算錯誤"])
    note = (
        f"已針對「{error} × {category}」撰寫專屬陷阱題"
        if optimized
        else f"「{error} × {category}」尚無專屬題，暫用「{error}」通用陷阱題"
    )
    return PracticeQuestion(
        number=1,
        kind="error_trap",
        title=f"第 1 題｜最高頻錯因陷阱題（{error}）",
        target_error=error,
        target_category=category,
        optimized=optimized,
        optimization_note=note,
        **template.model_dump(),
    )


def _variant_question(category: str) -> PracticeQuestion:
    template = UNIT_VARIANTS.get(category)
    optimized = template is not None
    note = f"已針對「{category}」撰寫變形題" if optimized else f"題庫尚未收錄「{category}」，暫用通用變形練習"
    return PracticeQuestion(
        number=2,
        kind="unit_variant",
        title=f"第 2 題｜最弱單元變形題（{category}）",
        target_category=category,
        optimized=optimized,
        optimization_note=note,
        **(template or generic_unit_variant(category)).model_dump(),
    )


def _combo_question(summary: WeaknessSummary) -> PracticeQuestion:
    """優先挑學生最常錯的錯因、最弱的單元中，已有專屬情境的組合。"""
    errors = sorted(ERROR_LABELS, key=lambda e: -summary.error_type_counts.get(e, 0))
    units = sorted(summary.category_counts, key=lambda c: -summary.category_counts[c])
    matched = next(((e, u) for e in errors for u in units if (e, u) in COMBO_SCENARIOS), None)
    error, category = matched or DEFAULT_COMBO
    scenario = COMBO_SCENARIOS[(error, category)]

    unit_choices = list(dict.fromkeys([*units, category, *FALLBACK_UNITS]))
    note = (
        "已依你的錯題分布挑選專屬情境"
        if matched
        else "你的錯題單元尚無專屬情境，暫用通用示範情境（與你的弱點未必相符）"
    )
    return PracticeQuestion(
        number=3,
        kind="error_unit_combo",
        title="第 3 題｜錯因 × 單元判斷題",
        prompt=(
            f"下面是某位同學的做法：\n\n> {scenario.prompt}\n\n"
            "請**先選出他犯的錯因，再選出這段做法所屬的單元**，並在對話框說明你的理由與修正方式。"
        ),
        strategy=scenario.strategy,
        hint="判斷單元時，想想這一步用到的是哪個單元的定義或公式。",
        check_keywords=scenario.check_keywords,
        target_error=error,
        target_category=category,
        error_choices=ERROR_LABELS,
        unit_choices=unit_choices,
        optimized=matched is not None,
        optimization_note=note,
    )


def evaluate_practice(
    question: PracticeQuestion,
    answer_text: str,
    draft_text: str = "",
    error_choice: str | None = None,
    unit_choice: str | None = None,
) -> PracticeFeedback:
    """檢核作答：是否依建議調整做法；判斷題另檢核錯因與單元的選擇。回饋不透露答案或正確選項。"""
    student_text = f"{answer_text}\n{draft_text}"
    lowered = student_text.lower()
    followed = any(keyword.lower() in lowered for keyword in question.check_keywords)
    lines: list[str] = []
    error_correct: bool | None = None
    unit_correct: bool | None = None

    if question.kind == "error_unit_combo":
        if error_choice is None:
            lines.append("☝️ 請先在上方選出你判斷的錯因，再選單元，然後說明理由。")
        else:
            error_correct = error_choice == question.target_error
            lines.append(
                "✅ 錯因判斷正確。"
                if error_correct
                else "🤔 錯因再想想：回頭比對他的每一步，是方向選錯、條件漏用、算式算錯，還是做法太繞？先找出第一個出問題的那一步。"
            )
        if unit_choice is not None:
            unit_correct = unit_choice == question.target_category
            lines.append(
                "✅ 單元判斷正確。" if unit_correct else "🤔 單元再想想：這段做法用到的是哪個單元的定義或公式？"
            )
        lines.append(
            "✅ 你的理由有點出修正方向。"
            if followed
            else "📝 試著補充：如果要修正，這位同學第一步應該怎麼改？"
        )
    else:
        lines.append(
            "✅ 你的做法有依建議調整。"
            if followed
            else f"📝 這次的做法還看不出有依建議調整。提醒：{question.strategy}"
        )

    feedback = "\n\n".join(lines)
    if leaks_final_answer(feedback, question.final_answer, student_text):
        feedback = "📝 先回頭檢查每一步的依據，再告訴我你的想法。"
    return PracticeFeedback(
        followed_strategy=followed, error_correct=error_correct, unit_correct=unit_correct, feedback=feedback
    )


def combo_status_grid(units: list[str]) -> dict[str, dict[str, bool]]:
    """「四大錯因 × 單元」各組合是否已有專屬情境（已優化）。"""
    return {error: {unit: (error, unit) in COMBO_SCENARIOS for unit in units} for error in ERROR_LABELS}


def section_statuses(summary: WeaknessSummary, practice_set: PracticeSet | None) -> list[SectionStatus]:
    """報告與練習各子區塊的優化狀態，供逐一檢視哪些已調校、哪些尚待處理。"""
    plan = summary.learning_plan
    statuses = [
        SectionStatus(key="metrics", title="指標卡", optimized=True, note="依全部紀錄即時計算"),
        SectionStatus(key="charts", title="錯因／單元分布圖", optimized=True, note="依全部紀錄即時計算"),
        SectionStatus(
            key="recommendations",
            title="個人化補強建議",
            optimized=summary.top_error_type in ERROR_ADVICE_MAP,
            note="已有專屬錯因建議" if summary.top_error_type in ERROR_ADVICE_MAP else "使用通用建議",
        ),
        SectionStatus(
            key="learning_plan",
            title="整體學習建議",
            optimized=bool(plan and plan.data_sufficient),
            note=(
                "資料量足夠，建議具參考價值"
                if plan and plan.data_sufficient
                else f"紀錄少於 {MIN_RECORDS_FOR_PLAN} 題，建議僅供參考"
            ),
        ),
    ]
    if practice_set is not None:
        statuses.extend(
            SectionStatus(key=f"practice_{q.number}", title=q.title, optimized=q.optimized, note=q.optimization_note)
            for q in practice_set.questions
        )
        if len(practice_set.questions) < 3:
            statuses.append(
                SectionStatus(
                    key="practice_3",
                    title="第 3 題｜錯因 × 單元判斷題",
                    optimized=False,
                    note=f"錯題紀錄達 {MIN_RECORDS_FOR_COMBO} 題後開放",
                )
            )
    return statuses
