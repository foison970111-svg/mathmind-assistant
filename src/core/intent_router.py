"""意圖分流器：依學生輸入與是否附草稿，決定要走哪個 workflow。

Sprint 1 使用關鍵字規則，之後可替換為 LLM 分類。
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class WorkflowIntent(str, Enum):
    DIAGNOSIS = "diagnosis"      # 診斷草稿卡點
    CONCEPT_RAG = "concept_rag"  # 觀念 / 定義問答
    REPORT = "report"            # 學習報告
    GENERAL_CHAT = "general_chat"


class RouterDecision(BaseModel):
    intent: WorkflowIntent
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


REPORT_KEYWORDS: tuple[str, ...] = ("報告", "學習紀錄", "總結", "弱點", "統計", "進度", "病歷")
DIAGNOSIS_KEYWORDS: tuple[str, ...] = ("卡住", "哪裡錯", "錯在", "檢查", "算不出", "解不出", "幫我看", "草稿")
CONCEPT_KEYWORDS: tuple[str, ...] = (
    "什麼是", "定義", "觀念", "公式", "定理", "為什麼", "意思", "差別",
    # 解法類提問（如「拋物線焦點怎麼找」）；不收單獨的「如何」，避免「今天天氣如何」誤判
    "怎麼求", "怎麼找", "怎麼算", "怎麼判斷", "如何求", "如何找", "如何算", "如何判斷",
)


class IntentRouter:
    """以規則為基礎的意圖分流器。

    優先順序：報告 > 有草稿或診斷關鍵字 > 觀念 > 一般聊天。
    """

    def route(self, user_text: str, has_draft: bool = False) -> RouterDecision:
        text = user_text.strip()

        if self._matches(text, REPORT_KEYWORDS):
            return RouterDecision(
                intent=WorkflowIntent.REPORT, confidence=0.9, reason="輸入包含學習報告相關關鍵字"
            )

        if has_draft:
            return RouterDecision(
                intent=WorkflowIntent.DIAGNOSIS, confidence=0.95, reason="學生附上手寫草稿，進入卡點診斷"
            )

        if self._matches(text, DIAGNOSIS_KEYWORDS):
            return RouterDecision(
                intent=WorkflowIntent.DIAGNOSIS, confidence=0.75, reason="輸入包含解題卡關相關關鍵字"
            )

        if self._matches(text, CONCEPT_KEYWORDS):
            return RouterDecision(
                intent=WorkflowIntent.CONCEPT_RAG, confidence=0.8, reason="輸入詢問數學觀念或定義"
            )

        return RouterDecision(
            intent=WorkflowIntent.GENERAL_CHAT, confidence=0.5, reason="未匹配特定意圖，進入一般對話"
        )

    @staticmethod
    def _matches(text: str, keywords: tuple[str, ...]) -> bool:
        return any(kw in text for kw in keywords)
