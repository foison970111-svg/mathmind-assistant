"""雙引擎 LLM 共用呼叫（支援 Gemini 與 Claude 自動切換）。

透過 `.env` 自動判斷要使用哪一家模型：
- 優先讀取 `GEMINI_API_KEY`（走免費額度，使用 gemini-3.8-flash）
- 若無 Gemini Key，則讀取 `ANTHROPIC_API_KEY`（使用 claude-sonnet-5-5）
- 兩者皆未設定時 `create_client()` 回傳 None，由各元件自動降級為 Mock。
"""

from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

GEMINI_MODEL = "gemini-3.8-flash"
CLAUDE_MODEL = "claude-sonnet-5-5"
MAX_TOKENS = 16000
FALLBACK_BETA = "server-side-fallback-2026-07-01"

T = TypeVar("T", bound=BaseModel)


class LLMResponseError(RuntimeError):
    """LLM 未產生可用的結構化輸出（拒答、輸出被截斷等）。"""


@dataclass
class DualLLMClient:
    """包裝 Gemini 或 Claude client，對外提供統一介面。"""

    provider: Literal["gemini", "claude"]
    sdk_client: Any


def create_client(api_key: str | None = None) -> DualLLMClient | None:
    """依環境變數自動建立 Gemini 或 Claude client；皆無則回傳 None（降級為 Mock）。"""
    # 1. 若外部明確傳入 api_key，依前綴判斷廠商
    if api_key:
        if api_key.startswith("sk-ant-"):
            from anthropic import Anthropic
            return DualLLMClient(provider="claude", sdk_client=Anthropic(api_key=api_key))
        from google import genai
        return DualLLMClient(provider="gemini", sdk_client=genai.Client(api_key=api_key))

    # 2. 優先檢查免費的 GEMINI_API_KEY
    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        from google import genai
        return DualLLMClient(provider="gemini", sdk_client=genai.Client(api_key=gemini_key))

    # 3. 其次檢查 ANTHROPIC_API_KEY
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if anthropic_key:
        from anthropic import Anthropic
        return DualLLMClient(provider="claude", sdk_client=Anthropic(api_key=anthropic_key))

    return None


def _convert_content_to_gemini_parts(content: str | list[dict[str, Any]]) -> list[Any]:
    """將圖文 content 轉為 Gemini SDK 接受的格式。"""
    if isinstance(content, str):
        return [content]

    from google.genai import types

    parts: list[Any] = []
    for block in content:
        block_type = block.get("type")
        if block_type == "text":
            parts.append(block.get("text", ""))
        elif block_type == "image":
            source = block.get("source", {})
            if source.get("type") == "base64":
                image_bytes = base64.standard_b64decode(source["data"])
                mime_type = source.get("media_type", "image/jpeg")
                parts.append(types.Part.from_bytes(data=image_bytes, mime_type=mime_type))
    return parts


def parse_structured(
    client: DualLLMClient,
    *,
    system: str,
    content: str | list[dict[str, Any]],
    output_model: type[T],
) -> T:
    """依 client 廠商自動呼叫 Gemini 或 Claude，並驗證 Pydantic 結構化輸出。"""
    if client.provider == "gemini":
        from google.genai import types

        gemini_contents = _convert_content_to_gemini_parts(content)
        try:
            response = client.sdk_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=gemini_contents,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    response_mime_type="application/json",
                    response_schema=output_model,
                ),
            )
        except Exception as exc:
            raise LLMResponseError(f"Gemini API 呼叫失敗：{exc}") from exc

        if response.parsed is None:
            finish_reason = response.candidates[0].finish_reason if response.candidates else None
            raise LLMResponseError(f"Gemini 未回傳結構化輸出（finish_reason={finish_reason}）")
        if isinstance(response.parsed, output_model):
            return response.parsed
        return output_model.model_validate(response.parsed)

    # Claude 呼叫路徑（完整保留原本邏輯）
    response = client.sdk_client.beta.messages.parse(
        model=CLAUDE_MODEL,
        max_tokens=MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": content}],
        output_format=output_model,
        betas=[FALLBACK_BETA],
        fallbacks="default",
    )

    if response.stop_reason == "refusal":
        category = response.stop_details.category if response.stop_details else None
        raise LLMResponseError(f"Claude 拒絕回應（category={category}）")
    if response.stop_reason == "max_tokens":
        raise LLMResponseError("Claude 輸出超過 max_tokens 被截斷")
    if response.parsed_output is None:
        raise LLMResponseError(f"Claude 未回傳結構化輸出（stop_reason={response.stop_reason}）")
    return response.parsed_output