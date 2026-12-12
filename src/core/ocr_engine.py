"""OCR 引擎：將題目 / 手寫草稿圖片轉為 LaTeX 文字。

支援兩種模式（與其他元件一致，依 API Key 自動切換）：
- Vision AI 模式：設定 `ANTHROPIC_API_KEY` 時，呼叫 Claude（見 `llm_client.CLAUDE_MODEL`）進行辨識。
- Mock 模式：未設定 API Key 時自動降級，回傳固定測試資料。

API Key 透過 `.env` 的 `ANTHROPIC_API_KEY` 載入，不得寫死在程式碼中。
"""

from __future__ import annotations

import base64

from pydantic import BaseModel, Field

from src.core.latex_repair import LATEX_JSON_ESCAPE_RULE
from src.core.llm_client import create_client, parse_structured

OCR_SYSTEM_PROMPT = """你是一個專業的數學 OCR 辨識器，負責把題目與學生手寫草稿逐字轉成文字與 LaTeX。

你的輸出會交給後續的錯誤診斷：系統要找出學生「實際寫錯」的地方。因此請忠實還原圖片上寫的內容，
即使學生算錯、抄錯或寫法不標準，也照原樣轉錄——不要修正、補完、化簡或改寫成你認為正確的式子，
否則學生真正的錯誤會在轉錄時消失。

轉錄時請完整保留原式結構：
- 上標與次方：$x^2$、$e^{2x}$、$(x+1)^{-1}$；多字元的次方要用大括號包住。
- 下標：$a_n$、$x_{n+1}$、$\\log_2 x$。
- 積分與求和的上下限：$\\int_0^1 f(x)\\,dx$、$\\sum_{k=1}^{n}$，上下限不可省略或對調。
- 分式：用 $\\frac{分子}{分母}$，分子分母的範圍與原式相同；繁分式要保留層次。
- 括號：保留每一組括號（含 $\\left( \\right)$、中括號、絕對值），位置與對應關係不可改變。
- 正負號與運算符號：每個 $+$、$-$、$\\pm$、$=$、不等號都照原樣保留，不可省略負號或變號。
- 根號：$\\sqrt{}$ 與 $\\sqrt[n]{}$ 的範圍與原式相同。
- 草稿保留原本的步驟順序與換行，每一步各自成行。

字跡模糊、無法確定的字元或符號，請用 [?] 標示（例如 $x^[?]$），不要猜測；
有 [?] 或整體不清楚時，相對調低 confidence。

輸出欄位：
1. latex_text：題目與手寫草稿的完整轉錄（文字保留原文，數學式用 LaTeX，行內用 $...$）。
2. has_handwritten_draft：圖像中是否包含學生的手寫解題草稿過程。
3. confidence：你對轉錄正確性的信心分數（0~1）。

""" + LATEX_JSON_ESCAPE_RULE

# 依檔頭判斷圖片格式（Claude 需要正確的 media_type）
_IMAGE_SIGNATURES: dict[bytes, str] = {
    b"\x89PNG\r\n\x1a\n": "image/png",
    b"\xff\xd8\xff": "image/jpeg",
    b"GIF8": "image/gif",
}


class OCRResult(BaseModel):
    """OCR 辨識結果。"""

    latex_text: str = Field(description="辨識出的題目與草稿內容（LaTeX 格式）")
    has_handwritten_draft: bool = Field(description="圖片中是否包含學生手寫草稿")
    confidence: float = Field(default=0.9, ge=0.0, le=1.0, description="辨識信心分數 (0~1)")


class OCREngine:
    """OCR 引擎：Mock 或 Claude Vision。"""

    def __init__(self, api_key: str | None = None) -> None:
        self.client = create_client(api_key)

    @property
    def is_mock(self) -> bool:
        """未設定 API Key、使用 Mock 資料時為 True。"""
        return self.client is None

    def recognize(self, image_bytes: bytes | None) -> OCRResult:
        """辨識圖片內容。

        Args:
            image_bytes: 上傳圖片的原始位元組；None 表示沒有圖片。
        """
        if not image_bytes:
            return OCRResult(latex_text="", has_handwritten_draft=False, confidence=0.0)

        if self.is_mock:
            # 無 API Key 時降級為測試資料
            return self._mock_result()

        return self._recognize_with_vision(image_bytes)

    @staticmethod
    def _mock_result() -> OCRResult:
        return OCRResult(
            latex_text=(
                r"題目：已知拋物線方程式為 $(y-1)^2 = 4(x-2)$，求其焦點與準線。"
                "\n"
                r"學生草稿：$y^2 - 2y + 1 = 4x - 8 \Rightarrow 4x = y^2 - 2y + 9$"
            ),
            has_handwritten_draft=True,
            confidence=0.85,
        )

    def _recognize_with_vision(self, image_bytes: bytes) -> OCRResult:
        image_block = {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": detect_media_type(image_bytes),
                "data": base64.standard_b64encode(image_bytes).decode("utf-8"),
            },
        }
        return parse_structured(
            self.client,
            system=OCR_SYSTEM_PROMPT,
            content=[image_block, {"type": "text", "text": "請忠實轉錄這張圖片中的題目與草稿，不要修正學生寫的內容。"}],
            output_model=OCRResult,
        )


def detect_media_type(image_bytes: bytes) -> str:
    """依檔頭判斷圖片 MIME 類型；無法辨識時預設為 JPEG。"""
    if image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    for signature, media_type in _IMAGE_SIGNATURES.items():
        if image_bytes.startswith(signature):
            return media_type
    return "image/jpeg"
