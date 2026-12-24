import pytest

from src.evaluation.answer_extractor import extract_flexible_answer, extract_strict_answer, is_correct


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<think>a</think><answer> 42 </answer>", "42"),
        ("<answer>\n7\n</answer> and later <answer>8</answer>", "7"),
        ("no tags 42", ""),
        ("<answer>unterminated 42", ""),
        ("", ""),
    ],
)
def test_extract_strict_answer(text, expected):
    assert extract_strict_answer(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<think>12 then 13</think><answer>13</answer> 99", "13"),
        ("Work shown.\n#### 1,234", "1234"),
        ("#### -7 apples", "-7"),
        ("First 3 apples, then 5, so the total is 18.", "18"),
        ("The cost is $1,250.50 in total.", "1250.50"),
        ("I cannot tell.", ""),
    ],
)
def test_extract_flexible_answer(text, expected):
    assert extract_flexible_answer(text) == expected


@pytest.mark.parametrize(
    ("pred", "gold", "expected"),
    [
        ("18", "18", True),
        ("18.0", "18", True),
        ("1,234", "1234", True),
        ("$18", "18", True),
        ("0.3333334", "0.3333333", True),
        ("-5", "-5", True),
        ("17", "18", False),
        ("18.01", "18", False),
        ("", "18", False),
        ("eighteen", "18", False),
    ],
)
def test_is_correct(pred, gold, expected):
    assert is_correct(pred, gold) is expected
