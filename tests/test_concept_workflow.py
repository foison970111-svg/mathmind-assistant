from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from src.workflows.concept_rag.workflow import (
    GENERIC_RELATED_CONCEPTS,
    GENERIC_THOUGHT_PATH,
    HIDDEN_RELATED,
    HIDDEN_STEP,
    ConceptRAGWorkflow,
    ConceptSource,
    GeneratedConcept,
    PersonalizedThoughtPath,
)

RATES_QUERY = "供給量 $x$ 與價格 $p$ 滿足 $x^2 + 3xp + p^2 = 79$，已知 dp/dt = 2，求 dx/dt"
PARABOLA_QUERY = "已知拋物線 $(y-1)^2 = 4(x-2)$，求其焦點與準線"
MATRIX_QUERY = r"求矩陣 $A = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$ 的特徵值"

PERSONALIZED = [
    "1. 題目關鍵字：這題隨時間變化的是供給量 $x(t)$ 與價格 $p(t)$。",
    r"2. 思考破口：題目給的是 $\frac{dp}{dt}$，要求的是 $\frac{dx}{dt}$，別搞混了！",
    "3. 解題路徑：對 $x^2 + 3xp + p^2 = 79$ 兩邊對 $t$ 微分，記得乘積法則與鏈鎖律。",
]

GENERATED = GeneratedConcept(
    concept_title="矩陣：特徵值與特徵向量",
    category="矩陣",
    thought_path=[
        r"1. 題目關鍵字：題目要求的是使 $A\vec{v} = \lambda\vec{v}$ 成立的 $\lambda$。",
        r"2. 思考破口：把式子移項成 $(A - \lambda I)\vec{v} = \vec{0}$，什麼條件下有非零解？",
        r"3. 解題路徑：寫出 $\det(A - \lambda I) = 0$ ➔ 展開成 $\lambda$ 的方程式 ➔ 解方程式。",
    ],
    related_concepts=["行列式：$2 \\times 2$ 矩陣的行列式怎麼算？", "常見陷阱：$\\lambda I$ 只減在主對角線上"],
)


class FakeClaude:
    """模擬 Anthropic client：beta.messages.parse 依 output_format 回傳對應的預設結果或拋出錯誤。"""

    def __init__(self, outputs: dict[type, BaseModel] | None = None, error: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        outputs = outputs or {}

        def parse(*, output_format: type, **kwargs: Any) -> SimpleNamespace:
            self.calls.append({"output_format": output_format, **kwargs})
            if error is not None:
                raise error
            return SimpleNamespace(stop_reason="end_turn", stop_details=None, parsed_output=outputs[output_format])

        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=parse))


def workflow_with(client: FakeClaude) -> ConceptRAGWorkflow:
    workflow = ConceptRAGWorkflow(use_mock=True)
    workflow.client = client
    return workflow


def personalized(steps: list[str]) -> FakeClaude:
    return FakeClaude({PersonalizedThoughtPath: PersonalizedThoughtPath(thought_path=steps)})


def generated(concept: GeneratedConcept) -> FakeClaude:
    return FakeClaude({GeneratedConcept: concept})


def kb(workflow: ConceptRAGWorkflow, query: str) -> Any:
    return workflow.retriever.search(query)


# ---------- Mock 模式：知識庫檢索 ----------


def test_related_rates_match() -> None:
    workflow = ConceptRAGWorkflow(use_mock=True)
    result = workflow.run(RATES_QUERY)

    assert result.found
    assert result.concept_id == "calculus_related_rates"
    assert result.source == ConceptSource.KNOWLEDGE_BASE
    assert [s.split("：")[0] for s in result.thought_path] == ["1. 題目關鍵字", "2. 思考破口", "3. 解題路徑"]
    assert result.related_concepts == kb(workflow, RATES_QUERY).related_concepts
    assert result.guardrail_passed


def test_parabola_markdown_has_three_sections() -> None:
    result = ConceptRAGWorkflow(use_mock=True).run(PARABOLA_QUERY)
    md = result.formatted_markdown

    assert result.concept_id == "conics_parabola_def"
    assert md.startswith(f"### 🧠 {result.concept_title}")
    assert md.index("**📍 結構化思考路徑**") < md.index("**🔗 相關觀念聯想**")
    for line in [*result.thought_path, *result.related_concepts]:
        assert f"- {line}" in md
    for removed in ("🎬", "影片", "video", "http"):
        assert removed not in md


def test_result_has_no_video_fields() -> None:
    result = ConceptRAGWorkflow(use_mock=True).run(PARABOLA_QUERY)
    assert not any("video" in name for name in result.model_dump())


def test_unrelated_question_uses_generic_path_in_mock() -> None:
    result = ConceptRAGWorkflow(use_mock=True).run("矩陣特徵值怎麼算")

    assert not result.found
    assert result.concept_id is None
    assert result.source == ConceptSource.GENERIC
    assert result.thought_path == GENERIC_THOUGHT_PATH
    assert result.related_concepts == GENERIC_RELATED_CONCEPTS
    assert "微積分" not in result.formatted_markdown
    assert "題庫中暫無完全對應的單元" in result.formatted_markdown
    assert "**🔗 相關觀念聯想**" in result.formatted_markdown


def test_use_mock_ignores_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    assert ConceptRAGWorkflow(use_mock=True).client is None
    assert ConceptRAGWorkflow().client is not None


def test_no_api_key_falls_back_to_mock() -> None:
    assert ConceptRAGWorkflow().client is None


# ---------- Guardrail（知識庫 / 通用路徑） ----------


def test_guardrail_replaces_leaking_knowledge_base_step() -> None:
    """知識庫步驟若含最終解答（此處以 4c 模擬），該步驟以通用步驟取代，其餘保留。"""
    workflow = ConceptRAGWorkflow(use_mock=True)
    original = kb(workflow, PARABOLA_QUERY).thought_path

    result = workflow.run(PARABOLA_QUERY, final_answer="4c")

    assert not result.guardrail_passed
    assert result.thought_path[0] == GENERIC_THOUGHT_PATH[0]
    assert result.thought_path[1:] == original[1:]
    assert "4c" not in result.formatted_markdown  # 含 4c 的相關觀念也被移除


def test_guardrail_removes_leaking_related_concept() -> None:
    workflow = ConceptRAGWorkflow(use_mock=True)
    original = kb(workflow, PARABOLA_QUERY).related_concepts

    result = workflow.run(PARABOLA_QUERY, final_answer="拋物線定義")

    assert not result.guardrail_passed
    assert result.related_concepts == original[1:]


def test_guardrail_hides_related_when_all_leak() -> None:
    result = ConceptRAGWorkflow(use_mock=True).run("矩陣特徵值怎麼算", final_answer="常見陷阱")
    assert result.related_concepts[-1] != GENERIC_RELATED_CONCEPTS[-1]
    assert "常見陷阱" not in result.formatted_markdown


def test_guardrail_allows_answer_already_in_draft() -> None:
    result = ConceptRAGWorkflow(use_mock=True).run(PARABOLA_QUERY, final_answer="4c", draft_latex="我寫了 $4c = 4$")
    assert result.guardrail_passed


def test_guardrail_passes_when_answer_absent() -> None:
    result = ConceptRAGWorkflow(use_mock=True).run(PARABOLA_QUERY, final_answer="(3, 1)")
    assert result.guardrail_passed


def test_guardrail_on_generic_path() -> None:
    """通用路徑本身洩漏時，不能換上同樣洩漏的內容，改為隱藏該步提示。"""
    result = ConceptRAGWorkflow(use_mock=True).run("矩陣特徵值怎麼算", final_answer="已知條件")
    assert not result.guardrail_passed
    assert result.thought_path[0] == f"1. {HIDDEN_STEP}"
    assert result.thought_path[1:] == GENERIC_THOUGHT_PATH[1:]
    assert "已知條件" not in result.formatted_markdown


def test_hidden_related_placeholder() -> None:
    result = ConceptRAGWorkflow(use_mock=True).run("矩陣特徵值怎麼算", final_answer="：")
    assert result.related_concepts == [HIDDEN_RELATED]


# ---------- LLM 微調（題庫命中） ----------


def test_llm_personalizes_thought_path() -> None:
    client = personalized(PERSONALIZED)
    workflow = workflow_with(client)
    result = workflow.run(RATES_QUERY, final_answer="dx/dt = -2")

    assert result.source == ConceptSource.LLM_PERSONALIZED
    assert result.guardrail_passed
    assert result.thought_path == PERSONALIZED
    assert result.related_concepts == kb(workflow, RATES_QUERY).related_concepts  # 相關觀念維持題庫版本

    content = client.calls[0]["messages"][0]["content"]
    assert f"<question>\n{RATES_QUERY}\n</question>" in content
    assert "dx/dt = -2" not in content  # 最終解答不送給 LLM


def test_llm_personalized_leak_reverts_to_knowledge_base() -> None:
    leaking = [*PERSONALIZED[:2], r"3. 解題路徑：算完會得到 $\frac{dx}{dt} = -2$。"]
    workflow = workflow_with(personalized(leaking))

    result = workflow.run(RATES_QUERY, final_answer=r"\frac{dx}{dt} = -2")

    assert result.source == ConceptSource.KNOWLEDGE_BASE
    assert not result.guardrail_passed
    assert result.thought_path == kb(workflow, RATES_QUERY).thought_path
    assert "-2" not in result.formatted_markdown


@pytest.mark.parametrize(
    "client",
    [
        FakeClaude(error=RuntimeError("API 失敗")),
        personalized(PERSONALIZED[:2]),  # 步數不符
        personalized(["1. a", "", "3. c"]),  # 空步驟
    ],
)
def test_llm_personalize_failure_falls_back_to_knowledge_base(client: FakeClaude) -> None:
    workflow = workflow_with(client)
    result = workflow.run(RATES_QUERY)

    assert result.source == ConceptSource.KNOWLEDGE_BASE
    assert result.guardrail_passed
    assert result.thought_path == kb(workflow, RATES_QUERY).thought_path


# ---------- LLM 生成（題庫未命中） ----------


def test_llm_generates_concept_for_unmatched_unit() -> None:
    client = generated(GENERATED)
    result = workflow_with(client).run(MATRIX_QUERY, final_answer=r"\lambda = 1, 3")

    assert not result.found
    assert result.source == ConceptSource.LLM_GENERATED
    assert result.guardrail_passed
    assert result.concept_title == "矩陣：特徵值與特徵向量"
    assert result.category == "矩陣"
    assert result.thought_path == GENERATED.thought_path
    assert result.related_concepts == GENERATED.related_concepts

    md = result.formatted_markdown
    assert md.startswith("### 🧠 矩陣：特徵值與特徵向量")
    assert "由 AI 依題目整理" in md
    assert "**🔗 相關觀念聯想**" in md

    call = client.calls[0]
    assert call["output_format"] is GeneratedConcept
    assert call["messages"][0]["content"] == f"<question>\n{MATRIX_QUERY}\n</question>"


def test_llm_generated_related_concepts_are_capped() -> None:
    concept = GENERATED.model_copy(update={"related_concepts": ["a", " ", "b", "c", "d"]})
    result = workflow_with(generated(concept)).run(MATRIX_QUERY)
    assert result.related_concepts == ["a", "b", "c"]


@pytest.mark.parametrize(
    "field",
    ["concept_title", "category", "thought_path", "related_concepts"],
)
def test_llm_generated_leak_falls_back_to_generic(field: str) -> None:
    value: Any = "答案是 λ = 3"
    if field in ("thought_path", "related_concepts"):
        value = [*getattr(GENERATED, field)[:-1], value]
    concept = GENERATED.model_copy(update={field: value})

    result = workflow_with(generated(concept)).run(MATRIX_QUERY, final_answer="λ=3")

    assert result.source == ConceptSource.GENERIC
    assert not result.guardrail_passed
    assert result.thought_path == GENERIC_THOUGHT_PATH
    assert "λ = 3" not in result.formatted_markdown


@pytest.mark.parametrize(
    "client",
    [
        FakeClaude(error=RuntimeError("API 失敗")),
        generated(GENERATED.model_copy(update={"thought_path": GENERATED.thought_path[:2]})),
        generated(GENERATED.model_copy(update={"related_concepts": ["", " "]})),
        generated(GENERATED.model_copy(update={"concept_title": " "})),
    ],
)
def test_llm_generate_failure_falls_back_to_generic(client: FakeClaude) -> None:
    result = workflow_with(client).run(MATRIX_QUERY)

    assert result.source == ConceptSource.GENERIC
    assert result.guardrail_passed
    assert result.thought_path == GENERIC_THOUGHT_PATH


# ---------- LLM 自然觀念拆解（explanation） ----------

FORMULA_QUERY = "特徵方程式 $\det(A - \lambda I) = 0$ 這個公式是怎麼來的？"
EXPLAINED = GENERATED.model_copy(
    update={
        "explanation": r"特徵值的定義是 $A\vec{v} = \lambda\vec{v}$ 有非零解；移項後變成齊次方程組，"
        r"而齊次方程組有非零解的條件正好和行列式有關。",
        "thought_path": [
            r"1. 從定義出發：$A\vec{v} = \lambda\vec{v}$ 移項後，可以寫成什麼矩陣乘向量的形式？",
            r"2. 關鍵轉折：$(A - \lambda I)\vec{v} = \vec{0}$ 要有非零解，矩陣 $A - \lambda I$ 必須可逆嗎？",
            "3. 連到行列式：不可逆的矩陣，它的行列式會是多少？",
        ],
    }
)


def test_llm_generated_explanation_is_rendered_naturally() -> None:
    client = generated(EXPLAINED)
    result = workflow_with(client).run(FORMULA_QUERY)

    assert result.source == ConceptSource.LLM_GENERATED
    assert result.explanation == EXPLAINED.explanation
    md = result.formatted_markdown
    assert EXPLAINED.explanation in md
    assert md.index(EXPLAINED.explanation) < md.index("**📍 一步步推導看看**") < md.index("**🔗 相關觀念聯想**")
    # 不再是寫死的通用罐頭模板
    for canned in GENERIC_THOUGHT_PATH:
        assert canned not in md
    assert "題庫中暫無完全對應的單元" not in md


def test_generate_prompt_asks_for_tailored_explanation_not_fixed_template() -> None:
    client = generated(EXPLAINED)
    workflow_with(client).run(FORMULA_QUERY)

    system = client.calls[0]["system"]
    assert "explanation" in system
    assert "不要套用制式模板" in system
    assert "1. 題目關鍵字：" not in system  # 生成模式不強制固定標題
    assert client.calls[0]["messages"][0]["content"] == f"<question>\n{FORMULA_QUERY}\n</question>"


def test_llm_generated_explanation_leak_falls_back_to_generic() -> None:
    concept = EXPLAINED.model_copy(update={"explanation": "其實答案就是 λ = 3"})
    result = workflow_with(generated(concept)).run(FORMULA_QUERY, final_answer="λ=3")

    assert result.source == ConceptSource.GENERIC
    assert not result.guardrail_passed
    assert result.explanation == ""
    assert "λ = 3" not in result.formatted_markdown


def test_api_key_creates_real_client_for_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    """有 GEMINI_API_KEY 時 ConceptRAGWorkflow 會建立 LLM client 並真正呼叫 parse_structured。"""
    from src.core.llm_client import DualLLMClient
    from src.workflows.concept_rag import workflow as workflow_module

    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    calls: list[Any] = []

    def fake_parse(client: Any, *, system: str, content: Any, output_model: type) -> Any:
        calls.append((client, output_model))
        return EXPLAINED

    monkeypatch.setattr(workflow_module, "parse_structured", fake_parse)
    workflow = ConceptRAGWorkflow()

    assert isinstance(workflow.client, DualLLMClient) and workflow.client.provider == "gemini"
    result = workflow.run(FORMULA_QUERY)
    assert calls and calls[0][1] is GeneratedConcept
    assert result.source == ConceptSource.LLM_GENERATED
    assert EXPLAINED.explanation in result.formatted_markdown
