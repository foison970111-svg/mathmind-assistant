"""任務分級選模型（quality / fast）、503 秒切備援，以及 Gemini 全失敗時跨廠牌由 Claude 接手。"""

import time
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors as genai_errors
from pydantic import BaseModel

from src.core import llm_client
from src.core.llm_client import (
    CLAUDE_MODELS_BY_TIER,
    GEMINI_RETRY_DELAY_SECONDS,
    GEMINI_TIMEOUT_SECONDS,
    DualLLMClient,
    LLMResponseError,
    gemini_models,
    parse_structured,
)


class Answer(BaseModel):
    text: str


OK = {"text": "ok"}


def busy(code: int = 503) -> genai_errors.APIError:
    status = {503: "UNAVAILABLE", 429: "RESOURCE_EXHAUSTED"}[code]
    error_cls = genai_errors.ServerError if code >= 500 else genai_errors.ClientError
    return error_cls(code, {"error": {"code": code, "message": "busy", "status": status}})


class FakeGemini:
    """依序回傳／拋出預設結果，記錄每次呼叫的模型與設定。"""

    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []
        self.models = SimpleNamespace(generate_content=self.generate_content)

    def generate_content(self, *, model: str, contents: Any, config: Any) -> SimpleNamespace:
        self.calls.append({"model": model, "config": config})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return SimpleNamespace(parsed=outcome, candidates=[])

    @property
    def models_called(self) -> list[str]:
        return [call["model"] for call in self.calls]


class FakeClaude:
    def __init__(self, output: BaseModel | None = None, error: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []

        def parse(**kwargs: Any) -> SimpleNamespace:
            self.calls.append(kwargs)
            if error is not None:
                raise error
            return SimpleNamespace(stop_reason="end_turn", stop_details=None, parsed_output=output)

        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=parse))


def gemini(outcomes: list[Any]) -> tuple[DualLLMClient, FakeGemini]:
    fake = FakeGemini(outcomes)
    return DualLLMClient(provider="gemini", sdk_client=fake), fake


@pytest.fixture(autouse=True)
def default_model_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_MODELS", raising=False)
    monkeypatch.delenv("GEMINI_FAST_MODELS", raising=False)


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    recorded: list[float] = []
    monkeypatch.setattr(llm_client, "_backoff", recorded.append)
    return recorded


# ---------- 任務分級：模型順序 ----------


def test_quality_tier_uses_flagship_models_first() -> None:
    assert gemini_models() == ["gemini-3.5-flash", "gemini-3.5-flash-lite"]
    assert gemini_models("quality") == gemini_models()  # 預設即 quality


def test_fast_tier_uses_lite_models() -> None:
    assert gemini_models("fast") == ["gemini-3.5-flash-lite"]  # 不含已棄用的 2.5-flash-lite


def test_tier_model_lists_are_overridable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_FAST_MODELS", "lite-a, lite-b")
    monkeypatch.setenv("GEMINI_MODELS", "pro-a")
    assert gemini_models("fast") == ["lite-a", "lite-b"]
    assert gemini_models("quality") == ["pro-a"]


@pytest.mark.parametrize(("tier", "first_model"), [("quality", "gemini-3.5-flash"), ("fast", "gemini-3.5-flash-lite")])
def test_parse_structured_picks_first_model_by_tier(tier: str, first_model: str) -> None:
    client, fake = gemini([OK])
    result = parse_structured(client, system="s", content="c", output_model=Answer, tier=tier)  # type: ignore[arg-type]

    assert result == Answer(text="ok")
    assert fake.models_called == [first_model]


def test_parse_structured_defaults_to_quality_tier() -> None:
    client, fake = gemini([OK])
    parse_structured(client, system="s", content="c", output_model=Answer)
    assert fake.models_called == ["gemini-3.5-flash"]


def test_gemini_request_has_short_timeout() -> None:
    client, fake = gemini([OK])
    parse_structured(client, system="s", content="c", output_model=Answer)
    assert GEMINI_TIMEOUT_SECONDS == 25  # 長篇教學 JSON 不會在 10 秒被切斷（504）
    assert fake.calls[0]["config"].http_options.timeout == int(GEMINI_TIMEOUT_SECONDS * 1000)


@pytest.mark.parametrize(("tier", "expected"), [("quality", "claude-sonnet-5-5"), ("fast", "claude-haiku-5-5")])
def test_claude_provider_also_follows_tier(tier: str, expected: str) -> None:
    claude = FakeClaude(Answer(text="ok"))
    parse_structured(
        DualLLMClient(provider="claude", sdk_client=claude), system="s", content="c", output_model=Answer, tier=tier  # type: ignore[arg-type]
    )
    assert claude.calls[0]["model"] == expected == CLAUDE_MODELS_BY_TIER[tier]  # type: ignore[index]


# ---------- 503 / 429 秒切下一顆，不死等 ----------


@pytest.mark.parametrize("code", [503, 429])
def test_busy_model_switches_to_next_immediately(waits: list[float], code: int) -> None:
    client, fake = gemini([busy(code), OK])

    result = parse_structured(client, system="s", content="c", output_model=Answer)

    assert result == Answer(text="ok")
    assert fake.models_called == ["gemini-3.5-flash", "gemini-3.5-flash-lite"]  # 不對同一顆模型重試
    assert waits == [GEMINI_RETRY_DELAY_SECONDS]
    assert GEMINI_RETRY_DELAY_SECONDS <= 0.1


def test_fast_tier_single_lite_model_busy_goes_straight_to_fallback(waits: list[float]) -> None:
    """fast 級只有一顆 lite：503 後不再嘗試其他 Gemini 模型，也不等待，直接交給下一層備援。"""
    client, fake = gemini([busy(503), OK])
    with pytest.raises(LLMResponseError, match="所有備援模型"):
        parse_structured(client, system="s", content="c", output_model=Answer, tier="fast")
    assert fake.models_called == ["gemini-3.5-flash-lite"]
    assert waits == []


def test_switching_does_not_sleep_long() -> None:
    """不 patch _backoff，實際計時：第一顆 503 後換下一顆成功，整體等待遠低於 1 秒。"""
    client, _ = gemini([busy(503), OK])
    started = time.perf_counter()
    parse_structured(client, system="s", content="c", output_model=Answer)
    assert time.perf_counter() - started < 0.5


# ---------- Gemini 全失敗 → Claude 跨廠牌接手 ----------


def test_all_gemini_busy_falls_back_to_claude(waits: list[float], monkeypatch: pytest.MonkeyPatch) -> None:
    claude = FakeClaude(Answer(text=f"由 Claude 接手：{chr(12)}rac{{1}}{{2}}"))
    monkeypatch.setattr(llm_client, "_claude_fallback_client", lambda: claude)
    client, fake = gemini([busy(503), busy(429)])

    result = parse_structured(client, system="sys", content="hi", output_model=Answer)

    assert fake.models_called == ["gemini-3.5-flash", "gemini-3.5-flash-lite"]  # Gemini 候補全數試過
    assert result.text == "由 Claude 接手：\\frac{1}{2}"  # Claude 輸出同樣經過 LaTeX 修復
    call = claude.calls[0]
    assert call["model"] == "claude-sonnet-5-5"
    assert call["system"] == "sys"
    assert call["messages"] == [{"role": "user", "content": "hi"}]
    assert call["output_format"] is Answer


def test_fast_tier_falls_back_to_claude_haiku(waits: list[float], monkeypatch: pytest.MonkeyPatch) -> None:
    claude = FakeClaude(Answer(text="ok"))
    monkeypatch.setattr(llm_client, "_claude_fallback_client", lambda: claude)
    client, _ = gemini([busy(503), busy(503)])

    parse_structured(client, system="s", content="c", output_model=Answer, tier="fast")

    assert claude.calls[0]["model"] == "claude-haiku-5-5"


def test_claude_fallback_uses_anthropic_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    assert llm_client._claude_fallback_client() is None  # conftest 已清除金鑰
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    fallback = llm_client._claude_fallback_client()
    assert fallback is not None and fallback.api_key == "sk-ant-test"


def test_no_anthropic_key_raises_after_gemini_exhausted(waits: list[float]) -> None:
    client, _ = gemini([busy(503), busy(503), busy(503)])
    with pytest.raises(LLMResponseError, match="所有備援模型"):
        parse_structured(client, system="s", content="c", output_model=Answer)


def test_claude_fallback_failure_raises_combined_error(waits: list[float], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_client, "_claude_fallback_client", lambda: FakeClaude(error=RuntimeError("529 overloaded")))
    client, _ = gemini([busy(503), busy(503), busy(503)])
    with pytest.raises(LLMResponseError, match="Claude 備援也失敗"):
        parse_structured(client, system="s", content="c", output_model=Answer)


def test_auth_error_does_not_fall_back_to_claude(waits: list[float], monkeypatch: pytest.MonkeyPatch) -> None:
    """金鑰錯誤（401）不是尖峰暫時性錯誤：直接報錯，不切換模型也不呼叫 Claude。"""
    claude = FakeClaude(Answer(text="ok"))
    monkeypatch.setattr(llm_client, "_claude_fallback_client", lambda: claude)
    auth = genai_errors.ClientError(401, {"error": {"code": 401, "message": "bad key", "status": "UNAUTHENTICATED"}})
    client, fake = gemini([auth])

    with pytest.raises(LLMResponseError, match="401"):
        parse_structured(client, system="s", content="c", output_model=Answer)
    assert fake.models_called == ["gemini-3.5-flash"]
    assert claude.calls == []


# ---------- 串接：意圖分流用 fast，教學工作流維持 quality ----------


def test_intent_router_requests_fast_tier(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.core import intent_router
    from src.core.intent_router import IntentRouter, RouterDecision, WorkflowIntent

    tiers: list[str] = []

    def fake_parse(client: Any, *, system: str, content: str, output_model: type, tier: str = "quality") -> Any:
        tiers.append(tier)
        return RouterDecision(intent=WorkflowIntent.CONCEPT_RAG, confidence=0.9, reason="語意")

    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setattr(intent_router, "parse_structured", fake_parse)
    IntentRouter().route("分部積分是甚麼概念")
    assert tiers == ["fast"]


def test_teaching_workflows_use_default_quality_tier() -> None:
    """教學工作流（追問、自由對話、診斷、觀念、OCR、出題）都不指定 tier → 一律 quality。"""
    import inspect

    from src.core import ocr_engine
    from src.workflows.concept_rag import workflow as concept
    from src.workflows.diagnosis import draft_correction, path_analyzer, socratic_guard
    from src.workflows.report import custom_practice

    for module in (socratic_guard, path_analyzer, concept, ocr_engine, custom_practice, draft_correction):
        assert 'tier="fast"' not in inspect.getsource(module), module.__name__


# ---------- 關閉內部思考（僅 quality 級 thinking_budget=0），避免尖峰 504 ----------


@pytest.fixture
def thinking_support(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    """每個測試使用乾淨的「不支援 thinking_budget 的模型」紀錄。"""
    unsupported: set[str] = set()
    monkeypatch.setattr(llm_client, "_THINKING_UNSUPPORTED_MODELS", unsupported)
    return unsupported


def invalid_argument(message: str = "Request contains an invalid argument.") -> genai_errors.APIError:
    """API 實際回傳的通用 400：訊息不一定提到 thinking。"""
    return genai_errors.ClientError(400, {"error": {"code": 400, "message": message, "status": "INVALID_ARGUMENT"}})


def test_quality_order_is_kept() -> None:
    assert gemini_models() == ["gemini-3.5-flash", "gemini-3.5-flash-lite"]


def test_quality_tier_disables_thinking(thinking_support: set[str]) -> None:
    client, fake = gemini([OK])
    parse_structured(client, system="s", content="c", output_model=Answer)

    thinking = fake.calls[0]["config"].thinking_config
    assert thinking is not None and thinking.thinking_budget == 0


def test_fast_tier_sends_no_thinking_config(thinking_support: set[str]) -> None:
    """fast 級（gemini-3.5-flash-lite）不附加 thinking_config，避免 400 INVALID_ARGUMENT。"""
    client, fake = gemini([OK])
    parse_structured(client, system="s", content="c", output_model=Answer, tier="fast")

    assert fake.models_called == ["gemini-3.5-flash-lite"]
    assert fake.calls[0]["config"].thinking_config is None


@pytest.mark.parametrize(
    "message", ["Request contains an invalid argument.", "Thinking budget is not supported for this model."]
)
def test_400_with_thinking_config_retries_without_it(
    waits: list[float], thinking_support: set[str], message: str
) -> None:
    """帶 thinking_config 收到 400（即使是通用訊息）：同一顆模型移除設定、不等待重試一次，並記住。"""
    client, fake = gemini([invalid_argument(message), OK])

    result = parse_structured(client, system="s", content="c", output_model=Answer)

    assert result == Answer(text="ok")
    assert fake.models_called == ["gemini-3.5-flash", "gemini-3.5-flash"]
    assert fake.calls[0]["config"].thinking_config.thinking_budget == 0
    assert fake.calls[1]["config"].thinking_config is None
    assert waits == []
    assert thinking_support == {"gemini-3.5-flash"}


def test_unsupported_model_is_remembered(thinking_support: set[str]) -> None:
    """記住不支援的模型：下次呼叫直接用一般請求，不再浪費一次 400。"""
    thinking_support.add("gemini-3.5-flash")
    client, fake = gemini([OK])

    parse_structured(client, system="s", content="c", output_model=Answer)

    assert len(fake.calls) == 1
    assert fake.calls[0]["config"].thinking_config is None


def test_lite_fallback_inside_quality_tier_drops_thinking(waits: list[float], thinking_support: set[str]) -> None:
    """quality 級主力模型 503 → 換 lite；lite 拒絕 thinking_config（400）時移除設定重試成功。"""
    client, fake = gemini([busy(503), invalid_argument(), OK])

    result = parse_structured(client, system="s", content="c", output_model=Answer)

    assert result == Answer(text="ok")
    assert fake.models_called == ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite"]
    assert fake.calls[2]["config"].thinking_config is None
    assert waits == [GEMINI_RETRY_DELAY_SECONDS]  # 只有換模型時等 0.1 秒，移除設定重試不等待
    assert thinking_support == {"gemini-3.5-flash-lite"}


def test_400_without_thinking_config_is_not_retried(waits: list[float], thinking_support: set[str]) -> None:
    """沒帶 thinking_config（fast 級）的 400 是請求本身有問題：直接報錯，不重試、不換模型。"""
    client, fake = gemini([invalid_argument("bad schema"), OK])

    with pytest.raises(LLMResponseError, match="400"):
        parse_structured(client, system="s", content="c", output_model=Answer, tier="fast")
    assert len(fake.calls) == 1
    assert thinking_support == set()


def test_genuine_bad_request_is_not_remembered(waits: list[float], thinking_support: set[str]) -> None:
    """移除 thinking_config 後仍是 400：問題不在 thinking 設定 → 照常報錯，且不誤記該模型不支援。"""
    client, fake = gemini([invalid_argument("bad schema"), invalid_argument("bad schema"), OK])

    with pytest.raises(LLMResponseError, match="400"):
        parse_structured(client, system="s", content="c", output_model=Answer)
    assert fake.models_called == ["gemini-3.5-flash", "gemini-3.5-flash"]
    assert thinking_support == set()


def test_504_after_thinking_fallback_still_switches_model(waits: list[float], thinking_support: set[str]) -> None:
    """移除 thinking_config 重試後逾時（504）：記住該模型不支援，照常 0.1 秒內換下一顆候補。"""
    timeout = genai_errors.ServerError(504, {"error": {"code": 504, "message": "deadline", "status": "DEADLINE_EXCEEDED"}})
    client, fake = gemini([invalid_argument(), timeout, OK])

    result = parse_structured(client, system="s", content="c", output_model=Answer)

    assert result == Answer(text="ok")
    assert fake.models_called == ["gemini-3.5-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite"]
    assert waits == [GEMINI_RETRY_DELAY_SECONDS]
    assert "gemini-3.5-flash" in thinking_support
