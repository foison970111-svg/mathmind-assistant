"""雙引擎 LLM 共用呼叫（支援 Gemini 與 Claude 自動切換）。

透過 `.env` 自動判斷要使用哪一家模型：
- 優先讀取 `GEMINI_API_KEY`（走免費額度；依 `GEMINI_MODELS` 備援順序逐一嘗試）
- 若無 Gemini Key，則讀取 `ANTHROPIC_API_KEY`（使用 claude-sonnet-5-5）
- 兩者皆未設定時 `create_client()` 回傳 None，由各元件自動降級為 Mock。
- 金鑰來源：環境變數（本機 `.env`）優先，其次為 Streamlit 雲端的 `st.secrets`。

Gemini 穩定度：遇到暫時性錯誤（429 / 5xx / 逾時 / 連線失敗）或模型不存在（404）時，
短暫等待後自動切換下一顆備援模型；所有模型都失敗才拋出 `LLMResponseError`。
"""

from __future__ import annotations

import base64
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel

from src.core.latex_repair import repair_model_strings

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODELS: tuple[str, ...] = ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3-flash")
GEMINI_MODEL = DEFAULT_GEMINI_MODELS[0]  # 相容舊名稱：主要模型
CLAUDE_MODEL = "claude-sonnet-5-5"
MAX_TOKENS = 16000
FALLBACK_BETA = "server-side-fallback-2026-07-01"
GEMINI_RETRY_DELAY_SECONDS = 1.0

TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
MODEL_UNAVAILABLE_CODES = frozenset({404})
TRANSIENT_MARKERS = ("UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED", "OVERLOADED", "timed out", "timeout")

T = TypeVar("T", bound=BaseModel)


class LLMResponseError(RuntimeError):
    """LLM 未產生可用的結構化輸出（拒答、輸出被截斷、所有備援模型皆失敗等）。"""


@dataclass
class DualLLMClient:
    """包裝 Gemini 或 Claude client，對外提供統一介面。"""

    provider: Literal["gemini", "claude"]
    sdk_client: Any


def gemini_models() -> list[str]:
    """Gemini 備援順序；可用環境變數 `GEMINI_MODELS`（逗號分隔）覆寫。"""
    raw = os.getenv("GEMINI_MODELS", "")
    models = [name.strip() for name in raw.split(",") if name.strip()]
    return models or list(DEFAULT_GEMINI_MODELS)


def get_api_key(name: str) -> str | None:
    """讀取 API Key：先看環境變數（本機 `.env`），再看 Streamlit 雲端的 `st.secrets`。"""
    value = os.getenv(name)
    if value:
        return value.strip() or None
    try:
        import streamlit as st

        secret = st.secrets.get(name)
    except Exception:  # 未安裝 streamlit、沒有 secrets.toml 等情況都視為未設定
        return None
    if not secret:
        return None
    return str(secret).strip() or None


def has_api_key() -> bool:
    """是否設定了任一 LLM 金鑰（決定要走真 LLM 還是離線保底）。"""
    return bool(get_api_key("GEMINI_API_KEY") or get_api_key("ANTHROPIC_API_KEY"))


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
    gemini_key = get_api_key("GEMINI_API_KEY")
    if gemini_key:
        from google import genai
        return DualLLMClient(provider="gemini", sdk_client=genai.Client(api_key=gemini_key))

    # 3. 其次檢查 ANTHROPIC_API_KEY
    anthropic_key = get_api_key("ANTHROPIC_API_KEY")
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


def _status_code(exc: BaseException) -> int | None:
    for attr in ("code", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    return None


def is_retryable_gemini_error(exc: BaseException) -> bool:
    """暫時性錯誤或模型不存在 → 值得換下一顆模型；金鑰 / 參數錯誤（400/401/403）則否。"""
    code = _status_code(exc)
    if code is not None:
        return code in TRANSIENT_STATUS_CODES or code in MODEL_UNAVAILABLE_CODES
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    name = type(exc).__name__.lower()
    if "timeout" in name or "connect" in name:
        return True
    message = str(exc)
    return any(marker.lower() in message.lower() for marker in TRANSIENT_MARKERS)


def _backoff(seconds: float) -> None:
    """切換備援模型前的短暫等待（獨立成函式方便測試 patch）。"""
    time.sleep(seconds)


def _parse_gemini(client: DualLLMClient, *, system: str, content: str | list[dict[str, Any]], output_model: type[T]) -> T:
    from google.genai import types

    gemini_contents = _convert_content_to_gemini_parts(content)
    config = types.GenerateContentConfig(
        system_instruction=system,
        response_mime_type="application/json",
        response_schema=output_model,
    )
    models = gemini_models()
    errors: list[str] = []
    last_error: Exception | None = None
    for index, model in enumerate(models):
        if index > 0:
            _backoff(GEMINI_RETRY_DELAY_SECONDS * index)
        try:
            response = client.sdk_client.models.generate_content(model=model, contents=gemini_contents, config=config)
        except Exception as exc:
            if not is_retryable_gemini_error(exc):
                raise LLMResponseError(f"Gemini API 呼叫失敗（{model}）：{exc}") from exc
            logger.warning("Gemini 模型 %s 暫時無法使用，改用下一顆備援：%s", model, exc)
            errors.append(f"{model}: {exc}")
            last_error = exc
            continue

        if response.parsed is None:
            finish_reason = response.candidates[0].finish_reason if response.candidates else None
            raise LLMResponseError(f"Gemini 未回傳結構化輸出（model={model}, finish_reason={finish_reason}）")
        if isinstance(response.parsed, output_model):
            return response.parsed
        return output_model.model_validate(response.parsed)

    raise LLMResponseError("Gemini 所有備援模型皆呼叫失敗：" + " | ".join(errors)) from last_error


def _parse_claude(sdk_client: Any, *, system: str, content: str | list[dict[str, Any]], output_model: type[T]) -> T:
    response = sdk_client.beta.messages.parse(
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


def parse_structured(
    client: DualLLMClient | Any,
    *,
    system: str,
    content: str | list[dict[str, Any]],
    output_model: type[T],
) -> T:
    """依 client 廠商自動呼叫 Gemini 或 Claude，並驗證 Pydantic 結構化輸出。

    為向下相容，也接受未包裝的 Anthropic SDK client（直接視為 Claude）。
    回傳前一律修復被 JSON 控制字元吃掉的 LaTeX 反斜線（如 `rac` → `rac`），
    讓 Guardrail 比對與畫面顯示都拿到正確的算式。
    """
    if isinstance(client, DualLLMClient):
        if client.provider == "gemini":
            result = _parse_gemini(client, system=system, content=content, output_model=output_model)
        else:
            result = _parse_claude(client.sdk_client, system=system, content=content, output_model=output_model)
    else:
        result = _parse_claude(client, system=system, content=content, output_model=output_model)
    return repair_model_strings(result)
