import pytest

from src.rewards.accuracy_reward import accuracy_reward
from src.rewards.format_reward import format_reward

VALID = "<think>\n7 + 13 = 20 parts; 120 / 20 * 7 = 42.\n</think>\n<answer>42</answer>"


def _chat(text: str) -> list[dict[str, str]]:
    return [{"role": "assistant", "content": text}]


@pytest.mark.parametrize(
    ("completion", "expected"),
    [
        (VALID, 0.2),
        ("  \n" + VALID + "\n  ", 0.2),
        (_chat(VALID), 0.2),
        ("<think>   </think><answer>42</answer>", 0.0),
        ("<think>reasoning</think><answer> </answer>", 0.0),
        ("<think>reasoning</think> The answer is 42.", 0.0),
        (VALID + " Hope this helps!", 0.0),
        ("Preamble. " + VALID, 0.0),
        ("<think>a</think><answer>1</answer><answer>2</answer>", 0.0),
        ("The answer is 42.", 0.0),
    ],
)
def test_format_reward(completion, expected):
    assert format_reward([completion]) == [expected]


@pytest.mark.parametrize(
    ("completion", "gold", "expected"),
    [
        (VALID, "42", 1.0),
        ("<think>x</think><answer>42.0</answer>", "42", 1.0),
        ("<think>x</think><answer>1,234</answer>", "1234", 1.0),
        ("<think>x</think><answer>-5</answer>", "-5", 1.0),
        ("<think>x</think><answer>36</answer>", "42", 0.0),
        ("<think>so the answer is 42</think>", "42", 0.0),
        ("The answer is 42.", "42", 0.0),
        (_chat(VALID), "42", 1.0),
    ],
)
def test_accuracy_reward(completion, gold, expected):
    assert accuracy_reward([completion], gold_answer=[gold]) == [expected]


@pytest.mark.parametrize(
    ("completion", "gold", "expected"),
    [
        (VALID, "42", 1.0),
        (_chat(VALID), "42", 1.0),
        ("<think>6 * 6 = 36</think><answer>36</answer>", "42", 0.0),
        (VALID + " Hope this helps!", "42", 0.0),
        ("<think>a</think><think>b</think><answer>42</answer>", "42", 0.0),
        ("Preamble. " + VALID, "42", 0.0),
        (_chat(VALID + " Hope this helps!"), "42", 0.0),
        ("<think>a</think><answer>36</answer> trailing prose", "42", 0.0),
        ("<think>a</think><think>b</think><answer>36</answer>", "42", 0.0),
    ],
)
def test_accuracy_reward_requires_valid_format(completion, gold, expected):
    assert accuracy_reward([completion], gold_answer=[gold]) == [expected]


def test_accuracy_reward_accepts_trl_kwargs():
    rewards = accuracy_reward(
        [_chat(VALID), _chat("<think>x</think><answer>7</answer>")],
        gold_answer=["42", "8"],
        prompts=[[], []],
        completion_ids=[[1], [2]],
        trainer_state=None,
    )
    assert rewards == [1.0, 0.0]


def test_accuracy_reward_requires_aligned_gold_answers():
    with pytest.raises(ValueError):
        accuracy_reward([VALID, VALID], gold_answer=["42"])
    with pytest.raises(ValueError):
        accuracy_reward([VALID])


def test_rollout_rewards_match_worked_example():
    """Spec Section 2.3, prompt #500: rollouts A-D score [1.2, 0.2, 0.0, 0.0]."""
    rollouts = [
        VALID,
        "<think>6 * 6 = 36</think><answer>36</answer>",
        "<think>7 * 6 = 41</think> final: 41",
        "It is probably about forty ounces.",
    ]
    gold = ["42"] * 4
    totals = [f + a for f, a in zip(format_reward(rollouts), accuracy_reward(rollouts, gold_answer=gold), strict=True)]
    assert totals == pytest.approx([1.2, 0.2, 0.0, 0.0])
