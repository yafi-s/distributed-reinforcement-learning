import pytest

from hedge.reproduce import _check_history

REFERENCE = '{"step":1,"train_s":50,"norm":8.2}\n{"step":2,"train_s":80,"norm":3.3}\n'


def test_distinguishes_elapsed_time_and_first_numerical_difference():
    _check_history("log", REFERENCE, REFERENCE.replace("50", "135"))
    bad = REFERENCE.replace("3.3", "3.1")
    with pytest.raises(
        ValueError, match=r"race/train.jsonl row 2 \(step 2\) norm: expected 3.3, observed 3.1"
    ):
        _check_history("race/train.jsonl", REFERENCE, bad)
    with pytest.raises(ValueError, match="row 1"):
        _check_history("log", REFERENCE, bad.replace("8.2", "8.1"))


@pytest.mark.parametrize(
    ("actual", "pattern"),
    [
        ("", "Missing log row 1"),
        (REFERENCE + REFERENCE, "unexpected row 3"),
        (REFERENCE.replace(',"norm":3.3', ""), "missing norm"),
        (REFERENCE.replace("3.3}", '3.3,"score":3}'), "unexpected score"),
    ],
)
def test_extra_and_missing_history(actual, pattern):
    with pytest.raises(ValueError, match=pattern):
        _check_history("log", REFERENCE, actual)
