"""雙引擎 LLM 共用呼叫（支援 Gemini 與 Claude 自動切換）。

透過 `.env` 自動判斷要使用哪一家模型：
- 優先讀取 `GEMINI_API_KEY`（走免費額度；依 `GEMINI_MODELS` 備援順序逐一嘗試）
- 若無 Gemini Key，則讀取 `ANTHROPIC_API_KEY`（使用 claude-sonnet-5-5）
- 兩者皆未設定時 `create_client()` 回傳 None，由各元件自動降級為 Mock。
- 金鑰來源：環境變數（本機 `.env`）優先，其次為 Streamlit 雲端的 `st.secrets`。

任務分級（`tier`）：`quality`（預設，教學互動與診斷）用高品質主力模型；`fast`（意圖分流）用輕量模型。

Gemini 穩定度：quality 級關閉內部思考（thinking_budget=0，模型回 400 時自動移除該設定）；單次呼叫逾時 25 秒；遇到暫時性錯誤（429 / 5xx / 逾時 / 連線失敗）或模型不存在（404）時，
不對同一顆模型重試，0.1 秒後立即切換下一顆候補；候補全數暫時失敗且設有 `ANTHROPIC_API_KEY` 時，
由 Claude 跨廠牌接手；仍失敗才拋出 `LLMResponseError`。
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

Tier = Literal["quality", "fast"]

# 任務分級：quality＝所有教學互動、診斷、OCR、出題（預設）；fast＝輕量分類（意圖分流）
DEFAULT_GEMINI_MODELS_BY_TIER: dict[Tier, tuple[str, ...]] = {
    # 不含已對新使用者停用的 gemini-2.5-flash / gemini-2.5-flash-lite 與 API 回傳 404 的 gemini-3-flash
    # quality：主力模型優先確保教學品質，lite 作為尖峰備援（25 秒逾時保護下不會因長輸出被切斷）
    "quality": ("gemini-3.5-flash", "gemini-3.5-flash-lite"),
    # fast：意圖分類只用 lite；失敗時由 Claude Haiku（若有金鑰）或關鍵字備援接手
    "fast": ("gemini-3.5-flash-lite",),
}
# 可用環境變數覆寫各級候補順序（逗號分隔）；GEMINI_MODELS 沿用為 quality 級的覆寫
GEMINI_MODELS_ENV: dict[Tier, str] = {"quality": "GEMINI_MODELS", "fast": "GEMINI_FAST_MODELS"}
DEFAULT_GEMINI_MODELS = DEFAULT_GEMINI_MODELS_BY_TIER["quality"]  # 相容舊名稱
GEMINI_MODEL = DEFAULT_GEMINI_MODELS[0]  # 相容舊名稱：主要模型

CLAUDE_MODELS_BY_TIER: dict[Tier, str] = {"quality": "claude-sonnet-5-5", "fast": "claude-haiku-5-5"}
CLAUDE_MODEL = CLAUDE_MODELS_BY_TIER["quality"]
MAX_TOKENS = 16000
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# 503 / 429 不死等：切換下一顆模型前只停 0.1 秒。
# 單次逾時 25 秒：10 秒會把 gemini-3.5-flash 生成長篇教學 JSON 的請求切斷（504 DEADLINE_EXCEEDED）
GEMINI_TIMEOUT_SECONDS = 25.0
GEMINI_RETRY_DELAY_SECONDS = 0.1
CLAUDE_FALLBACK_TIMEOUT_SECONDS = 60.0  # 跨廠牌接手時的 Claude 呼叫上限（結構化長輸出需要較長時間）

# 關閉內部思考（僅 quality 級）：避免 gemini-3.5-flash 在尖峰時段思考過久而觸發 504 DEADLINE_EXCEEDED。
# fast 級（lite 模型）不附加 thinking_config，避免 400 INVALID_ARGUMENT。
# quality 級中不支援此設定的模型（回傳 400）會自動改用不帶 thinking_config 的請求，並記住以免下次再浪費一次呼叫。
GEMINI_THINKING_BUDGET = 0
_THINKING_UNSUPPORTED_MODELS: set[str] = set()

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


def gemini_models(tier: Tier = "quality") -> list[str]:
    """該任務等級的 Gemini 候補順序；可用 `GEMINI_MODELS`（quality）/`GEMINI_FAST_MODELS`（fast）覆寫。"""
    raw = os.getenv(GEMINI_MODELS_ENV[tier], "")
    models = [name.strip() for name in raw.split(",") if name.strip()]
    return models or list(DEFAULT_GEMINI_MODELS_BY_TIER[tier])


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


def _claude_fallback_client() -> Any | None:
    """Gemini 全部候補暫時失敗時的跨廠牌接手 client；未設定 `ANTHROPIC_API_KEY` 時回傳 None。"""
    key = get_api_key("ANTHROPIC_API_KEY")
    if not key:
        return None
    from anthropic import Anthropic

    return Anthropic(api_key=key, timeout=CLAUDE_FALLBACK_TIMEOUT_SECONDS)


class _AllGeminiModelsBusy(LLMResponseError):
    """Gemini 該級所有候補模型都遇到暫時性錯誤（可交給 Claude 接手）。"""


def _parse_gemini_with_fallback(
    client: DualLLMClient, *, system: str, content: str | list[dict[str, Any]], output_model: type[T], tier: Tier
) -> T:
    """Gemini 候補全數暫時失敗且有 `ANTHROPIC_API_KEY` 時，自動改由 Claude 完成本次結構化生成。"""
    try:
        return _parse_gemini(client, system=system, content=content, output_model=output_model, tier=tier)
    except _AllGeminiModelsBusy as busy:
        claude = _claude_fallback_client()
        if claude is None:
            raise
        logger.warning("Gemini 候補模型全數暫時無法使用，改由 Claude（%s）接手", CLAUDE_MODELS_BY_TIER[tier])
        try:
            return _parse_claude(claude, system=system, content=content, output_model=output_model, tier=tier)
        except Exception as exc:
            raise LLMResponseError(f"{busy}；Claude 備援也失敗：{exc}") from exc


def _gemini_config(system: str, output_model: type[BaseModel], *, with_thinking_budget: bool) -> Any:
    from google.genai import types

    return types.GenerateContentConfig(
        system_instruction=system,
        response_mime_type="application/json",
        response_schema=output_model,
        http_options=types.HttpOptions(timeout=int(GEMINI_TIMEOUT_SECONDS * 1000)),  # 毫秒
        thinking_config=(
            types.ThinkingConfig(thinking_budget=GEMINI_THINKING_BUDGET) if with_thinking_budget else None
        ),
    )


def _is_bad_request(exc: BaseException) -> bool:
    """400 INVALID_ARGUMENT。模型不支援 thinking_budget 時，訊息可能只是通用的
    'Request contains an invalid argument.'，不一定提到 thinking。"""
    return _status_code(exc) == 400


def _generate_gemini(
    client: DualLLMClient,
    model: str,
    contents: list[Any],
    system: str,
    output_model: type[T],
    *,
    disable_thinking: bool,
) -> Any:
    """呼叫單一 Gemini 模型。

    disable_thinking=True（quality 級）時附上 thinking_budget=0；若模型回 400，視為不支援該設定：
    同一顆模型立即（不等待）改用不帶 thinking_config 的請求重試一次。重試成功（或改遇到非 400 錯誤）
    才記住該模型不支援；重試仍是 400 代表請求本身有問題，不記住、照常拋出。
    """
    generate = client.sdk_client.models.generate_content
    plain_config = _gemini_config(system, output_model, with_thinking_budget=False)
    if not disable_thinking or model in _THINKING_UNSUPPORTED_MODELS:
        return generate(model=model, contents=contents, config=plain_config)

    try:
        return generate(model=model, contents=contents, config=_gemini_config(system, output_model, with_thinking_budget=True))
    except Exception as exc:
        if not _is_bad_request(exc):
            raise
        logger.warning("Gemini 模型 %s 拒絕 thinking_budget（400），移除 thinking_config 後重試：%s", model, exc)

    try:
        response = generate(model=model, contents=contents, config=plain_config)
    except Exception as retry_exc:
        if not _is_bad_request(retry_exc):
            _THINKING_UNSUPPORTED_MODELS.add(model)  # 400 確實來自 thinking_config；這次是別的錯誤（如 503）
        raise
    _THINKING_UNSUPPORTED_MODELS.add(model)
    return response


def _parse_gemini(
    client: DualLLMClient,
    *,
    system: str,
    content: str | list[dict[str, Any]],
    output_model: type[T],
    tier: Tier = "quality",
) -> T:
    gemini_contents = _convert_content_to_gemini_parts(content)
    models = gemini_models(tier)
    errors: list[str] = []
    last_error: Exception | None = None
    for index, model in enumerate(models):
        if index > 0:
            _backoff(GEMINI_RETRY_DELAY_SECONDS)  # 不對同一顆模型重試，0.1 秒後直接換下一顆
        try:
            response = _generate_gemini(
                client, model, gemini_contents, system, output_model, disable_thinking=tier == "quality"
            )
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

    raise _AllGeminiModelsBusy("Gemini 所有備援模型皆呼叫失敗：" + " | ".join(errors)) from last_error


def _parse_claude(
    sdk_client: Any,
    *,
    system: str,
    content: str | list[dict[str, Any]],
    output_model: type[T],
    tier: Tier = "quality",
) -> T:
    response = sdk_client.beta.messages.parse(
        model=CLAUDE_MODELS_BY_TIER[tier],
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
    tier: Tier = "quality",
) -> T:
    """依 client 廠商自動呼叫 Gemini 或 Claude，並驗證 Pydantic 結構化輸出。

    Args:
        tier: 任務等級。`"quality"`（預設）＝教學診斷、觀念引導、追問、OCR、出題，用高品質主力模型；
            `"fast"`＝輕量分類（意圖分流），用極速輕量模型。

    Gemini 遇 503 / 429 / 逾時：0.1 秒內換下一顆候補；候補全數暫時失敗且設有 `ANTHROPIC_API_KEY` 時，
    改由 Claude 接手。為向下相容，也接受未包裝的 Anthropic SDK client（直接視為 Claude）。
    回傳前一律修復被 JSON 控制字元吃掉的 LaTeX 反斜線（如換頁字元 + `rac` → `\\frac`），
    讓 Guardrail 比對與畫面顯示都拿到正確的算式。
    """
    kwargs: dict[str, Any] = {"system": system, "content": content, "output_model": output_model, "tier": tier}
    if isinstance(client, DualLLMClient):
        if client.provider == "gemini":
            result = _parse_gemini_with_fallback(client, **kwargs)
        else:
            result = _parse_claude(client.sdk_client, **kwargs)
    else:
        result = _parse_claude(client, **kwargs)
    return repair_model_strings(result)
