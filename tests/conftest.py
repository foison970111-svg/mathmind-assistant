import pytest


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """確保所有測試一律走 Mock，不會讀到 .env 的金鑰而呼叫真實 Claude API。"""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
