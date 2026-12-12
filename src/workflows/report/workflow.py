"""錯題歸檔與數甲弱點報告 Workflow：寫入病歷庫 → 累計統計 → Markdown 報告。

報告內容只包含錯因／單元標籤、統計數字與學生自己的題目文字，不產生任何解題內容。
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from src.workflows.concept_rag.retriever import ConceptRetriever
from src.workflows.diagnosis.math_text import fix_display_math, restore_literal_newlines
from src.workflows.diagnosis.path_analyzer import ErrorType, ThinkingEntry
from src.workflows.diagnosis.workflow import (
    ERROR_TYPE_LABELS as DIAGNOSIS_ERROR_LABELS,
    THINKING_ENTRY_LABELS as DIAGNOSIS_STRATEGY_LABELS,
    DiagnosisPipelineResult,
)
from src.workflows.report.analytics import MistakeAnalytics, WeaknessSummary
from src.workflows.report.db_client import DEFAULT_USER_ID, MistakeDBClient, MistakeRecord

# 由診斷 Workflow 的標籤推導，確保兩邊的中文標籤永遠一致（英文 Enum 值 → 中文標籤）
ERROR_TYPE_LABELS: dict[str, str] = {e.value: label for e, label in DIAGNOSIS_ERROR_LABELS.items()}
STRATEGY_LABELS: dict[str, str] = {t.value: label for t, label in DIAGNOSIS_STRATEGY_LABELS.items()}

DEFAULT_CATEGORY = "綜合單元"
MISSING_QUESTION = "（未提供題目文字）"
RECENT_RECORDS = 5
SNIPPET_LENGTH = 45

# 題庫未命中時的單元關鍵字規則（依序比對，先命中者優先）
UNIT_KEYWORD_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("微積分", ("微分", "積分", "導數", "極值", "切線", "變化率", "lim", "\\int", "dx", "dt")),
    ("二次曲線", ("拋物線", "橢圓", "雙曲線", "焦點", "準線", "漸近線", "焦距")),
    ("空間向量", ("法向量", "外積", "平面方程式", "空間", "公垂", "兩面角", "方向向量")),
    ("三角函數", ("sin", "cos", "tan", "三角", "弧度", "正弦", "餘弦", "疊合")),
    ("矩陣與線性變換", ("矩陣", "行列式", "特徵值", "反矩陣", "轉移矩陣", "線性變換")),
    ("複數與多項式", ("複數", "極式", "棣美弗", "虛根", "多項式", "餘式")),
    ("機率與統計", ("期望值", "條件機率", "貝氏", "二項分布", "常態分布", "標準差")),
]


class ReportResult(BaseModel):
    """錯題歸檔與弱點報告執行結果。"""

    saved_record: MistakeRecord | None = Field(default=None, description="本次新歸檔的錯題紀錄（純查詢時為 None）")
    summary: WeaknessSummary = Field(description="最新累計弱點統計摘要")
    recent_records: list[MistakeRecord] = Field(default_factory=list, description="近期歸檔的錯題列表")
    formatted_markdown: str = Field(description="渲染至前端對話框的完整 Markdown 報告")


class ReportWorkflow:
    """錯題歸檔與數甲弱點分析報告 Workflow。"""

    def __init__(
        self,
        db_path: str | None = None,
        db_client: MistakeDBClient | None = None,
        analytics: MistakeAnalytics | None = None,
        retriever: ConceptRetriever | None = None,
    ) -> None:
        self.db_client = db_client or MistakeDBClient(db_path=db_path)
        self.analytics = analytics or MistakeAnalytics()
        self.retriever = retriever or ConceptRetriever()

    @staticmethod
    def normalize_error_type(raw_error: ErrorType | str) -> str:
        """`ErrorType`、英文 Enum 值或中文標籤 → 中文標籤；無法辨識時拋出 ValueError。"""
        return _normalize_label(raw_error, ERROR_TYPE_LABELS, "錯因")

    @staticmethod
    def normalize_strategy(raw_strategy: ThinkingEntry | str) -> str:
        """`ThinkingEntry`、英文 Enum 值或中文標籤 → 中文標籤；無法辨識時拋出 ValueError。"""
        return _normalize_label(raw_strategy, STRATEGY_LABELS, "思考切入點")

    def infer_concept_category(self, question_text: str) -> str:
        """依據觀念知識庫或單元關鍵字推斷所屬高中數甲單元。"""
        matched = self.retriever.search(question_text, fallback=False)
        if matched is not None and matched.category:
            return matched.category

        lowered = question_text.lower()
        for category, keywords in UNIT_KEYWORD_RULES:
            if any(kw in lowered for kw in keywords):
                return category
        return DEFAULT_CATEGORY

    def archive_and_report(
        self,
        question_text: str,
        error_type: ErrorType | str,
        strategy_used: ThinkingEntry | str,
        draft_latex: str = "",
        concept_category: str | None = None,
        user_id: str = DEFAULT_USER_ID,
    ) -> ReportResult:
        """將錯題寫入病歷庫，並產出最新累計弱點分析報告。

        錯因與切入點為必填且須可辨識，避免以預設值寫入學生沒犯過的錯因而污染統計。
        """
        clean_question = question_text.strip() or MISSING_QUESTION
        resolved_category = (
            concept_category.strip()
            if concept_category and concept_category.strip()
            else self.infer_concept_category(clean_question)
        )
        record = MistakeRecord(
            question_text=clean_question,
            draft_latex=draft_latex.strip(),
            error_type=self.normalize_error_type(error_type),
            strategy_used=self.normalize_strategy(strategy_used),
            concept_category=resolved_category,
            user_id=user_id,
        )
        return self._build_report(saved_record=self.db_client.add_record(record), user_id=user_id)

    def archive_diagnosis(
        self,
        diagnosis_result: DiagnosisPipelineResult,
        concept_category: str | None = None,
        user_id: str = DEFAULT_USER_ID,
    ) -> ReportResult:
        """將一次 DiagnosisWorkflow 的結果歸檔。

        圖片輸入時題目與草稿為同一段 OCR 文字，只存一次；純文字提問沒有題目時以學生輸入作為題目。
        """
        draft = diagnosis_result.draft_latex.strip()
        question = diagnosis_result.question_latex.strip() or draft or diagnosis_result.ocr_result.latex_text
        return self.archive_and_report(
            question_text=question,
            draft_latex="" if draft == question.strip() else draft,
            error_type=diagnosis_result.diagnosis.error_type,
            strategy_used=diagnosis_result.diagnosis.thinking_entry,
            concept_category=concept_category,
            user_id=user_id,
        )

    def generate_report(self, user_id: str = DEFAULT_USER_ID) -> ReportResult:
        """僅查詢該學習者的錯題病歷並產生最新弱點報告（不新增紀錄）。"""
        return self._build_report(saved_record=None, user_id=user_id)

    def _build_report(self, saved_record: MistakeRecord | None, user_id: str = DEFAULT_USER_ID) -> ReportResult:
        # 統計須涵蓋該學習者的全部紀錄，與「累計」一致；不同暱稱的紀錄互不混入
        all_records = self.db_client.list_records(limit=None, user_id=user_id)
        summary = self.analytics.summarize(all_records)
        recent = all_records[:RECENT_RECORDS]
        return ReportResult(
            saved_record=saved_record,
            summary=summary,
            recent_records=recent,
            formatted_markdown=format_markdown(saved_record, summary, recent),
        )


def _normalize_label(raw: Enum | str, labels: dict[str, str], kind: str) -> str:
    value = raw.value if isinstance(raw, Enum) else raw.strip()
    if value in labels:
        return labels[value]
    if value in labels.values():
        return value
    raise ValueError(f"無法辨識的{kind}：{raw!r}（可用值：{', '.join([*labels, *labels.values()])}）")


def format_receipt_markdown(record: MistakeRecord) -> str:
    """精簡歸檔收據：病歷編號、單元、錯因與切入點。"""
    return "\n".join(
        [
            "### ✅ 錯題已成功歸檔至數甲病歷庫",
            f"- **病歷編號**：`#{record.id}` ｜ **所屬單元**：`{record.concept_category}`",
            f"- **診斷錯因**：`{record.error_type}` ｜ **建議切入點**：`{record.strategy_used}`",
        ]
    )


def question_snippet(text: str, length: int = SNIPPET_LENGTH) -> str:
    """題目摘要（供列表與標題使用）。"""
    return _snippet(text, length)


def _snippet(text: str, length: int = SNIPPET_LENGTH) -> str:
    """擷取題目摘要；避免從 LaTeX 公式中間截斷而留下未閉合的 `$`。"""
    # OCR 文字可能夾帶字面上的 \n 與未閉合的 $$，先修復再壓成單行
    flat = " ".join(fix_display_math(restore_literal_newlines(text)).split())
    if len(flat) <= length:
        return flat
    cut = flat[:length]
    if cut.count("$") % 2 == 1:
        cut = cut[: cut.rfind("$")]
    return cut.rstrip() + "..."


def _percent(count: int, total: int) -> int:
    return round(count / total * 100)


def format_markdown(
    saved_record: MistakeRecord | None,
    summary: WeaknessSummary,
    recent_records: list[MistakeRecord],
) -> str:
    """組裝錯題歸檔回執與累計弱點分析報告。"""
    lines: list[str] = []

    if saved_record is not None:
        lines.extend([format_receipt_markdown(saved_record), "", "---", ""])

    lines.append(f"### 📊 數甲個人錯題弱點分析報告（累計 {summary.total_mistakes} 題）")

    if summary.total_mistakes == 0:
        lines.extend(["", *summary.study_recommendations])
        return "\n".join(lines)

    total = summary.total_mistakes
    lines.extend(["", "#### 1. 4 大錯因分布"])
    lines.extend(
        f"- **{label}**：{count} 題（{_percent(count, total)}%）" for label, count in summary.error_type_counts.items()
    )

    lines.extend(["", "#### 2. 數甲單元弱點分布"])
    lines.extend(
        f"- **{label}**：{count} 題（{_percent(count, total)}%）" for label, count in summary.category_counts.items()
    )

    lines.extend(["", "#### 3. 個人化補強建議"])
    lines.extend(f"- {rec}" for rec in summary.study_recommendations)

    if plan := summary.learning_plan:
        lines.extend(["", "#### 4. 整體學習建議與優先著手順序", "", plan.overall])
        if plan.strengths:
            lines.extend(["", "**💪 相對優勢**"])
            lines.extend(f"- {item}" for item in plan.strengths)
        lines.extend(["", "**🚧 主要卡點**"])
        lines.extend(f"- {item}" for item in plan.blockers)
        lines.extend(["", "**🪜 不同情境的優先著手順序**"])
        lines.extend(
            f"{i}. **{step.situation}**：{step.action}（{step.reason}）" for i, step in enumerate(plan.priorities, 1)
        )

    if recent_records:
        lines.extend(["", "#### 5. 最近歸檔錯題紀錄"])
        lines.extend(
            f"- `#{rec.id}` [{rec.concept_category}｜{rec.error_type}] {_snippet(rec.question_text)}"
            for rec in recent_records
        )

    return "\n".join(lines)
