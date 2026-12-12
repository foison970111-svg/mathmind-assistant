from typing import Any

import dotenv
import pytest

from src.core import intent_router, student_persona


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """確保所有測試一律走 Mock，不會讀到 .env 的金鑰而呼叫真實 LLM API。

    app.py 每次執行都會 `load_dotenv(override=True)`，因此同時把 load_dotenv 換成 no-op，
    避免 AppTest 執行 app.py 時把 .env 的真實金鑰重新寫回環境變數。
    """
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    # Turso 雲端資料庫設定也一併清除：測試絕不連線真實雲端資料庫
    monkeypatch.delenv("TURSO_DATABASE_URL", raising=False)
    monkeypatch.delenv("TURSO_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)


@pytest.fixture(autouse=True)
def offline_intent_router(monkeypatch: pytest.MonkeyPatch) -> None:
    """測試中設定假金鑰時，意圖分流器的 LLM 層也不可發出真實網路請求：預設讓它失敗而退回關鍵字備援。

    需要測試 LLM 語意分類的測試，可自行再 monkeypatch `intent_router.parse_structured`。
    """

    def no_network(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("測試環境停用意圖分流的 LLM 呼叫")

    monkeypatch.setattr(intent_router, "parse_structured", no_network)
    # 對話偏好萃取（人物畫像軌道 B）同理：預設失敗而靜默略過，需要時由測試自行 monkeypatch
    monkeypatch.setattr(student_persona, "parse_structured", no_network)
