import pytest

from src.core.intent_router import IntentRouter, WorkflowIntent
from src.core.ocr_engine import OCREngine


def test_ocr_mock_with_image() -> None:
    result = OCREngine().recognize(b"fake-image")
    assert result.has_handwritten_draft
    assert 0.0 <= result.confidence <= 1.0
    assert "$" in result.latex_text


def test_ocr_mock_without_image() -> None:
    result = OCREngine().recognize(None)
    assert not result.has_handwritten_draft
    assert result.confidence == 0.0


def test_router_draft_goes_to_diagnosis() -> None:
    assert IntentRouter().route("你好", has_draft=True).intent == WorkflowIntent.DIAGNOSIS


def test_router_keywords() -> None:
    router = IntentRouter()
    assert router.route("我算到一半卡住了").intent == WorkflowIntent.DIAGNOSIS
    assert router.route("什麼是判別式？").intent == WorkflowIntent.CONCEPT_RAG
    assert router.route("給我這週的學習報告", has_draft=True).intent == WorkflowIntent.REPORT
    assert router.route("今天天氣如何").intent == WorkflowIntent.GENERAL_CHAT


@pytest.mark.parametrize("text", ["拋物線焦點怎麼找", "拋物線焦點怎麼求？", "相關變率怎麼算", "如何判斷開口方向"])
def test_router_how_to_questions_are_concept(text: str) -> None:
    assert IntentRouter().route(text).intent == WorkflowIntent.CONCEPT_RAG


@pytest.mark.parametrize("text", ["查看報告", "錯題報告", "弱點分析", "查看病歷庫", "查看錯題報告"])
def test_router_report_queries(text: str) -> None:
    assert IntentRouter().route(text).intent == WorkflowIntent.REPORT


def test_router_diagnosis_keywords_take_priority_over_how_to() -> None:
    assert IntentRouter().route("這題怎麼算都算不出來").intent == WorkflowIntent.DIAGNOSIS
