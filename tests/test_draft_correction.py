import pytest

from src.workflows.diagnosis.draft_correction import DraftCorrection, apply_correction, parse_correction

# ---------- parse_correction ----------


@pytest.mark.parametrize(
    ("message", "old", "new"),
    [
        ("把 4x = y^2 - 2y + 9 改成 4x = y^2 - 2y + 7", "4x = y^2 - 2y + 9", "4x = y^2 - 2y + 7"),
        ("辨識錯了，把 4x - 8 改成 4x - 7", "4x - 8", "4x - 7"),
        ("不是 4x - 8，是 4x - 7", "4x - 8", "4x - 7"),
        ("把 $x^2$ 換成 $x^3$", "x^2", "x^3"),
        ("我寫錯了，應該是 $4x = y^2 - 2y + 7$", "", "4x = y^2 - 2y + 7"),
        ("更正：4x = y^2 - 2y + 7", "", "4x = y^2 - 2y + 7"),
        ("應該是 4x = 7 才對", "", "4x = 7"),
        ("把４ｘ－８改成４ｘ－７", "4x-8", "4x-7"),  # 全形輸入
    ],
)
def test_parse_correction(message: str, old: str, new: str) -> None:
    assert parse_correction(message) == DraftCorrection(old_text=old, new_text=new)


@pytest.mark.parametrize(
    "message",
    [
        "答案應該是 (3, 1) 嗎？",  # 疑問句，不是更正
        "所以是先把兩邊對 t 微分嗎？",
        "我不是很懂，是要先微分嗎",  # 有「不是」但沒有數學內容
        "我寫錯了",  # 沒有給出更正內容
        "拋物線焦點怎麼找",
        "",
    ],
)
def test_non_corrections(message: str) -> None:
    assert parse_correction(message) is None


# ---------- apply_correction ----------


def test_replace_ignores_whitespace_and_keeps_dollars() -> None:
    correction = DraftCorrection(old_text="4x=y^2-2y+9", new_text="4x = y^2 - 2y + 7")
    assert apply_correction("草稿：$4x = y^2 - 2y + 9$", correction) == "草稿：$4x = y^2 - 2y + 7$"


def test_replace_only_matching_fragment_in_multi_step_draft() -> None:
    source = "$y^2 - 2y + 1 = 4x - 8$\n$4x = y^2 - 2y + 9$"
    corrected = apply_correction(source, DraftCorrection(old_text="4x - 8", new_text="4x - 7"))
    assert corrected == "$y^2 - 2y + 1 = 4x - 7$\n$4x = y^2 - 2y + 9$"


def test_old_fragment_not_found() -> None:
    assert apply_correction("$x + 1 = 2$", DraftCorrection(old_text="x - 1", new_text="x - 2")) is None


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("$4x = y^2 - 2y + 9$", "$4x = 7$"),
        ("  $4x = 9$  ", "$4x = 7$"),
        ("我算到一半卡住了", "4x = 7"),  # 純文字單行草稿
    ],
)
def test_replace_whole_single_formula(source: str, expected: str) -> None:
    assert apply_correction(source, DraftCorrection(new_text="4x = 7")) == expected


@pytest.mark.parametrize(
    "source",
    [
        "$y^2 = 4x - 8$，所以 $4x = y^2 + 8$",  # 多段算式：不知道要改哪一段
        "第一行\n第二行",
    ],
)
def test_ambiguous_whole_replacement_is_refused(source: str) -> None:
    assert apply_correction(source, DraftCorrection(new_text="4x = 7")) is None


# ---------- 口語更正（附圖情境） ----------

from types import SimpleNamespace  # noqa: E402
from typing import Any  # noqa: E402

from src.workflows.diagnosis.draft_correction import (  # noqa: E402
    CorrectionInterpreter,
    InterpretedCorrection,
    looks_like_correction,
    mentions_recognition_error,
)

SCREENSHOT_MESSAGE = "我那個其實寫的不是1/6x的平方 是三次方 識別有錯哦 話說我這樣這題是對的吧"
TRANSCRIPTION = r"學生草稿：$\frac{2}{3}x^3 + \frac{1}{6}x^2 - \frac{1}{2}x^4$"
CORRECTED = r"學生草稿：$\frac{2}{3}x^3 + \frac{1}{6}x^3 - \frac{1}{2}x^4$"


def test_rule_parser_cannot_handle_colloquial_correction() -> None:
    """附圖的口語更正以文字描述（「是三次方」），規則解析無法處理，需交由 Claude 解讀。"""
    assert parse_correction(SCREENSHOT_MESSAGE) is None
    assert looks_like_correction(SCREENSHOT_MESSAGE)
    assert mentions_recognition_error(SCREENSHOT_MESSAGE)


@pytest.mark.parametrize(
    ("message", "looks", "recognition"),
    [
        ("我不是很懂，是要先微分嗎", True, False),  # 「不是」常見，只算可能的更正
        ("那個 8 其實寫的是 7", True, True),
        ("辨識錯了", True, True),
        ("所以是先把兩邊對 t 微分嗎？", False, False),
    ],
)
def test_correction_hints(message: str, looks: bool, recognition: bool) -> None:
    assert looks_like_correction(message) is looks
    assert mentions_recognition_error(message) is recognition


class FakeClaude:
    def __init__(self, output: InterpretedCorrection | None = None, error: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []

        def parse(**kwargs: Any) -> SimpleNamespace:
            self.calls.append(kwargs)
            if error is not None:
                raise error
            return SimpleNamespace(stop_reason="end_turn", stop_details=None, parsed_output=output)

        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=parse))


def interpreter_with(client: FakeClaude) -> CorrectionInterpreter:
    interpreter = CorrectionInterpreter()
    interpreter.client = client
    return interpreter


def test_interpreter_unavailable_without_key() -> None:
    assert CorrectionInterpreter().interpret(SCREENSHOT_MESSAGE, TRANSCRIPTION) is None


def test_interpreter_applies_colloquial_correction() -> None:
    client = FakeClaude(
        InterpretedCorrection(
            is_correction=True, corrected_text=CORRECTED, change_summary=r"把 $\frac{1}{6}x^2$ 改為 $\frac{1}{6}x^3$"
        )
    )
    result = interpreter_with(client).interpret(SCREENSHOT_MESSAGE, TRANSCRIPTION)

    assert result == InterpretedCorrection(
        is_correction=True, corrected_text=CORRECTED, change_summary=r"把 $\frac{1}{6}x^2$ 改為 $\frac{1}{6}x^3$"
    )
    call = client.calls[0]
    assert call["output_format"] is InterpretedCorrection
    content = call["messages"][0]["content"]
    assert f"<transcription>\n{TRANSCRIPTION}\n</transcription>" in content
    assert f"<student_message>\n{SCREENSHOT_MESSAGE}\n</student_message>" in content
    assert "不要修正" in call["system"]  # 只改學生指出的地方，不替學生修正真正的計算錯誤


@pytest.mark.parametrize("corrected_text", ["", TRANSCRIPTION])
def test_interpreter_unchanged_text_means_unclear(corrected_text: str) -> None:
    client = FakeClaude(InterpretedCorrection(is_correction=True, corrected_text=corrected_text, change_summary="x"))
    assert interpreter_with(client).interpret(SCREENSHOT_MESSAGE, TRANSCRIPTION) == InterpretedCorrection(
        is_correction=True
    )


def test_interpreter_not_a_correction() -> None:
    client = FakeClaude(InterpretedCorrection(is_correction=False, corrected_text="亂改", change_summary="x"))
    assert interpreter_with(client).interpret("我不是很懂", TRANSCRIPTION) == InterpretedCorrection(is_correction=False)


def test_interpreter_failure_returns_none() -> None:
    client = FakeClaude(error=RuntimeError("API 逾時"))
    assert interpreter_with(client).interpret(SCREENSHOT_MESSAGE, TRANSCRIPTION) is None
