import json
from pathlib import Path

import pytest

from src.workflows.concept_rag.retriever import DEFAULT_DB_PATH, ConceptItem, ConceptRetriever


@pytest.fixture
def retriever() -> ConceptRetriever:
    return ConceptRetriever()


# ---------- 知識庫載入 ----------


def test_loads_concept_db(retriever: ConceptRetriever) -> None:
    assert DEFAULT_DB_PATH.exists()
    ids = [c.concept_id for c in retriever.concepts]
    assert ids == ["calculus_related_rates", "conics_parabola_def", "vectors_space_plane", "integral_area_volume"]
    for concept in retriever.concepts:
        assert isinstance(concept, ConceptItem)
        assert concept.keywords
        assert len(concept.thought_path) == 3
        assert 2 <= len(concept.related_concepts) <= 3


def test_concept_db_has_no_video_fields() -> None:
    raw = json.loads(DEFAULT_DB_PATH.read_text(encoding="utf-8"))
    assert all("video_recommendation" not in item for item in raw)
    assert "video" not in DEFAULT_DB_PATH.read_text(encoding="utf-8")


def test_concept_db_preserves_latex(retriever: ConceptRetriever) -> None:
    rates = retriever.concepts[0]
    assert r"$\frac{dx}{dt}$" in rates.thought_path[1]


def test_missing_db_returns_none(tmp_path: Path) -> None:
    retriever = ConceptRetriever(tmp_path / "missing.json")
    assert retriever.concepts == []
    assert retriever.search("拋物線") is None


def test_custom_db_path(tmp_path: Path) -> None:
    db = tmp_path / "db.json"
    item = {
        "concept_id": "custom",
        "title": "自訂",
        "category": "測試",
        "keywords": ["矩陣"],
        "related_concepts": ["行列式"],
    }
    db.write_text(json.dumps([item], ensure_ascii=False), encoding="utf-8")
    assert ConceptRetriever(db).search("求矩陣的反矩陣").concept_id == "custom"


# ---------- 關鍵字匹配 ----------


@pytest.mark.parametrize(
    "query",
    [
        "已知供給量與價格滿足 $x^2 + p^2 = 100$，當 dp/dt = 3 時，求 dx/dt",
        "某商品價格隨時間的變化率為何？",
        r"若 $\frac{dP}{dt}$ 已知...，dP/dt = 2",  # 大小寫不敏感
    ],
)
def test_related_rates_match(retriever: ConceptRetriever, query: str) -> None:
    assert retriever.search(query).concept_id == "calculus_related_rates"


@pytest.mark.parametrize(
    "query",
    [
        "求拋物線的對稱軸",
        "$(y-1)^2 = 4(x-2)$",
        "$(y - 1)^2 = 4(x - 2)$，求焦點與準線",
        "$(x+3)^2 = -8(y-1)$",  # 佔位符可匹配正負號與不同數值
    ],
)
def test_parabola_match(retriever: ConceptRetriever, query: str) -> None:
    assert retriever.search(query).concept_id == "conics_parabola_def"


def test_placeholder_does_not_match_letters(retriever: ConceptRetriever) -> None:
    """佔位符只代表數值：$(y-x)^2$ 不應被當成拋物線標準式。"""
    parabola = retriever.concepts[1]
    assert retriever.score(parabola, "$(y-x)^2$") == 0


def test_most_keywords_wins(retriever: ConceptRetriever) -> None:
    query = r"求曲線所圍區域繞 x 軸的旋轉體體積 $\pi \int_0^1 ...$，並寫出交點"
    assert retriever.search(query).concept_id == "integral_area_volume"


# ---------- 無匹配 ----------


def test_no_match_with_fallback_returns_default(retriever: ConceptRetriever) -> None:
    result = retriever.search("今天天氣如何")
    assert result is not None
    assert result.concept_id == retriever.concepts[0].concept_id


def test_no_match_without_fallback_returns_none(retriever: ConceptRetriever) -> None:
    assert retriever.search("今天天氣如何", fallback=False) is None
