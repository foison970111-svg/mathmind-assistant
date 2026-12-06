"""觀念檢索器：依題目文字與 LaTeX 算式的關鍵字，從觀念知識庫找出最相關的觀念。

知識庫為同目錄下的 `concept_db.json`。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "concept_db.json"

# 算式樣板關鍵字（含 ^）中的參數佔位符，如 `(y-k)^2` 的 k：可匹配任意正負數值，如 `(y-1)^2`、`(y+3)^2`
_PLACEHOLDER = re.compile(r"\\-[hk](?=\\\))")
_NUMBER_WITH_SIGN = r"[+-]\\d+(?:\\.\\d+)?"


class ConceptItem(BaseModel):
    """知識庫中的一個觀念。"""

    concept_id: str = Field(description="觀念唯一識別碼")
    title: str = Field(description="觀念標題")
    category: str = Field(description="單元分類，如 微積分、二次曲線")
    keywords: list[str] = Field(default_factory=list, description="檢索關鍵字（中文、英文或 LaTeX 算式樣板）")
    thought_path: list[str] = Field(default_factory=list, description="思考路徑：關鍵字 → 思考破口 → 解題路徑")
    related_concepts: list[str] = Field(default_factory=list, description="相關前置觀念與常見陷阱（2~3 項）")


class ConceptRetriever:
    """輕量化數甲觀念與 LaTeX 關鍵字檢索器。"""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.concepts: list[ConceptItem] = self._load_db()
        self._patterns: dict[str, list[re.Pattern[str]]] = {
            concept.concept_id: [_compile_keyword(kw) for kw in concept.keywords] for concept in self.concepts
        }

    def _load_db(self) -> list[ConceptItem]:
        if not self.db_path.exists():
            return []
        raw_data = json.loads(self.db_path.read_text(encoding="utf-8"))
        return [ConceptItem(**item) for item in raw_data]

    def score(self, concept: ConceptItem, query_text: str) -> int:
        """回傳題目文字命中該觀念的關鍵字數量。"""
        normalized_query = _normalize(query_text)
        return sum(1 for pattern in self._patterns[concept.concept_id] if pattern.search(normalized_query))

    def search(self, query_text: str, fallback: bool = True) -> ConceptItem | None:
        """依據題目文本與 LaTeX 算式匹配最相關的觀念。

        命中關鍵字最多者勝出（同分取知識庫中較前者）。
        無任何命中時，`fallback=True` 回傳知識庫第一個觀念，否則回傳 None。
        """
        if not self.concepts:
            return None

        best_match: ConceptItem | None = None
        max_score = 0
        for concept in self.concepts:
            score = self.score(concept, query_text)
            if score > max_score:
                max_score = score
                best_match = concept

        if best_match is not None:
            return best_match
        return self.concepts[0] if fallback else None


def _normalize(text: str) -> str:
    """轉小寫並移除空白，使 `(y - 1)^2` 與 `(y-1)^2` 一致。"""
    return "".join(text.lower().split())


def _compile_keyword(keyword: str) -> re.Pattern[str]:
    """將關鍵字轉為正規表示式；算式樣板中的 h、k 佔位符可匹配任意帶正負號的數值。"""
    pattern = re.escape(_normalize(keyword))
    if "^" in keyword:
        pattern = _PLACEHOLDER.sub(_NUMBER_WITH_SIGN, pattern)
    return re.compile(pattern)
