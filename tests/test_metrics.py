import pytest

from src.evaluation.metrics import aggregate_greedy, aggregate_sampled, pass_at_k, score_completion

GOOD = "<think>6 * 7 = 42</think><answer>42</answer>"
WRONG = "<think>6 * 6 = 36</think><answer>36</answer>"
UNFORMATTED = "6 * 7 = 42"


@pytest.mark.parametrize(
    ("n", "c", "k", "expected"),
    [(4, 0, 1, 0.0), (4, 1, 1, 0.25), (4, 1, 4, 1.0), (4, 0, 4, 0.0), (4, 2, 2, 5 / 6)],
)
def test_pass_at_k(n, c, k, expected):
    assert pass_at_k(n, c, k) == pytest.approx(expected)


def test_aggregate_greedy_format_slices():
    scored = [
        score_completion(GOOD, "42", num_tokens=10),
        score_completion(WRONG, "42", num_tokens=20),
        score_completion(UNFORMATTED, "42", num_tokens=30, clipped=True),
        score_completion("", "42", num_tokens=512, clipped=True),
    ]
    m = aggregate_greedy(scored)
    assert m["greedy_em"] == 0.5  # flexible parsing credits the unformatted correct answer
    assert m["greedy_em_strict"] == 0.25
    assert m["format_compliance"] == 0.5
    assert m["conditional_accuracy"] == 0.5
    assert m["format_valid_but_wrong_rate"] == 0.25
    assert m["clipped_ratio"] == 0.5
    assert m["mean_completion_length"] == pytest.approx(143)
    assert m["mean_length_correct"] == pytest.approx(20)


def test_aggregate_sampled_pass_at_k():
    samples = [
        [score_completion(t, "42") for t in (GOOD, WRONG, WRONG, WRONG)],
        [score_completion(t, "42") for t in (WRONG, WRONG, WRONG, WRONG)],
    ]
    m = aggregate_sampled(samples, ks=(1, 4))
    assert m["pass@1"] == pytest.approx(0.125)
    assert m["pass@4"] == pytest.approx(0.5)
    assert m["sampled_format_compliance"] == 1.0
