"""卡點診斷 Workflow：串接 OCR → SymPy 驗算 → 路徑診斷 → 蘇格拉底引導 (Guardrail)。

面向學生的輸出只能使用 `guidance`（已經過 Guardrail）；
`verification` 與 `diagnosis` 可能含有答案，僅供內部使用。
"""

from __future__ import annotations

from pydantic import BaseModel

from src.core.ocr_engine import OCREngine, OCRResult
from src.workflows.diagnosis.path_analyzer import ErrorType, PathAnalyzer, PathDiagnosis, ThinkingEntry
from src.workflows.diagnosis.socratic_guard import GuidanceResponse, SocraticGuard
from src.workflows.diagnosis.sympy_verifier import SymPyVerifier, VerificationResult

ERROR_TYPE_LABELS: dict[ErrorType, str] = {
    ErrorType.CALCULATION_ERROR: "計算錯誤",
    ErrorType.SUBOPTIMAL_PATH: "繞遠路",
    ErrorType.MISSING_CONDITION: "少用條件",
    ErrorType.DIRECTION_ERROR: "方向錯誤",
}

THINKING_ENTRY_LABELS: dict[ThinkingEntry, str] = {
    ThinkingEntry.GOAL_DRIVEN: "從目標出發",
    ThinkingEntry.CONDITION_DRIVEN: "從條件出發",
    ThinkingEntry.DEFINITION_DRIVEN: "從定義出發",
}


class DiagnosisPipelineResult(BaseModel):
    """診斷 Workflow 的完整輸出。"""

    ocr_result: OCRResult
    question_latex: str = ""  # 本次診斷使用的題目（圖片輸入時為整段 OCR 文字）
    draft_latex: str = ""  # 本次診斷使用的學生草稿（圖片輸入時為整段 OCR 文字）
    verification: VerificationResult  # 內部使用，可能含答案
    diagnosis: PathDiagnosis  # 內部使用，key_insight 未經 Guardrail
    guidance: GuidanceResponse  # 面向學生，已經過 Guardrail


class DiagnosisWorkflow:
    """草稿卡點診斷管線。未設定 API Key 時，各元件自動降級為 Mock。"""

    def __init__(self, api_key: str | None = None) -> None:
        self.ocr_engine = OCREngine(api_key=api_key)
        self.verifier = SymPyVerifier()
        self.analyzer = PathAnalyzer(api_key=api_key)
        self.guard = SocraticGuard(api_key=api_key)

    def run(
        self,
        image_bytes: bytes | None = None,
        question_text: str = "",
        draft_text: str = "",
        ocr_result: OCRResult | None = None,
        final_answer: str | None = None,
        persona_note: str | None = None,
    ) -> DiagnosisPipelineResult:
        """執行完整草稿診斷 Workflow。

        1. OCR 辨識（已提供 ocr_result 時略過，避免重複呼叫）
        2. SymPy 驗算（學生草稿最後一步，僅供診斷參考）
        3. 4 大錯因與 3 大切入點分析
        4. 防劇透蘇格拉底引導生成

        Args:
            final_answer: 題目的最終解答（如來自題庫），供 Guardrail 攔截洩漏；未知時為 None。
            persona_note: 學生人物畫像摘要；注入引導生成的系統提示詞（防劇透仍優先）。
        """
        if ocr_result is None and image_bytes:
            ocr_result = self.ocr_engine.recognize(image_bytes)

        if ocr_result is not None:
            # OCR 結果同時包含題目與草稿
            q_latex = ocr_result.latex_text
            d_latex = ocr_result.latex_text
        else:
            ocr_result = OCRResult(
                latex_text=f"題目：{question_text}\n學生草稿：{draft_text}",
                has_handwritten_draft=bool(draft_text),
                confidence=1.0,
            )
            q_latex = question_text
            d_latex = draft_text

        verification = self.verifier.verify_expression(d_latex)

        diagnosis = self.analyzer.analyze_path(
            question_latex=q_latex,
            draft_latex=d_latex,
            sympy_detail=verification.detail,
        )

        guidance = self.guard.generate_guidance(
            question_latex=q_latex,
            draft_latex=d_latex,
            diagnosis=diagnosis,
            # 只傳題目最終解答；verification.standard_solution 是學生草稿的化簡結果，
            # 拿來比對會把家教複述草稿誤判為劇透
            standard_solution=final_answer,
            persona_note=persona_note,
        )

        return DiagnosisPipelineResult(
            ocr_result=ocr_result,
            question_latex=q_latex,
            draft_latex=d_latex,
            verification=verification,
            diagnosis=diagnosis,
            guidance=guidance,
        )


def format_guidance_markdown(result: DiagnosisPipelineResult) -> str:
    """將診斷結果轉為面向學生的 Markdown（只使用已過 Guardrail 的欄位）。"""
    error_label = ERROR_TYPE_LABELS[result.diagnosis.error_type]
    entry_label = THINKING_ENTRY_LABELS[result.diagnosis.thinking_entry]
    g = result.guidance
    return (
        f"**錯因：{error_label}｜切入點：{entry_label}**\n\n"
        f"🔎 **點撥**：{g.diagnosis_summary}\n\n"
        f"🧭 **思考方向**：{g.thinking_direction}\n\n"
        f"❓ **想一想**：{g.socratic_question}"
    )
