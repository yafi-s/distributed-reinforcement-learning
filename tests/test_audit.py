import itertools

import numpy as np
import pytest

from hedge.audit import audit, compare, exact, render, summarize


def test_every_tie_pattern_vs_enumeration():
    # All five-ticket binary rewards, including ties at and around the cutoff.
    for lengths in [[1, 2, 3, 4, 5], [1, 1, 1, 1, 1], [3, 1, 3, 4, 1], [8, 9, 8, 2, 2]]:
        for n, k in [(4, 2), (3, 3), (5, 3), (4, 3)]:
            for y in itertools.product([0, 1], repeat=5):
                points = []
                for draw in itertools.permutations(range(5), n):
                    winners = sorted(draw, key=lengths.__getitem__)[:k]
                    r = sum(y[i] for i in winners)
                    t = lengths[winners[-1]]
                    cost = sum(min(t, lengths[i]) for i in draw)
                    points.append([r / k, int(0 < r < k), t, cost])
                np.testing.assert_allclose(
                    exact(lengths, y, n, k), np.mean(points, axis=0), atol=1e-12
                )


def test_cluster_sampling():
    v = compare([1, 2, 5, 6], [0, 0, 1, 1], 4, 2)
    s = summarize(np.stack([v, v]), [0, 0], draws=50)
    assert s["clusters"] == 1
    assert s["mixed"]["paired_95pct"] == pytest.approx([-2 / 3, -2 / 3])
    assert s["correct"]["delta"] == pytest.approx(-0.5)


def test_bad_samples():
    for length, reward in [
        ([1], [1, 1]),
        ([1, 0], [1, 1]),
        ([1.5, 2.0], [0, 1]),
        ([1, 2], [1, -1]),
    ]:
        with pytest.raises(ValueError):
            compare(length, reward, 2, 2)


def test_text_report_groups_ids_without_colliding_or_revealing_them(tmp_path):
    file = tmp_path / "logs.jsonl"
    file.write_text(
        '{"prompt_id":"29","lengths":[1,2,3,4],"rewards":[0,0,1,1]}\n'
        '{"prompt_id":29,"lengths":[1,2,3,4],"rewards":[0,0,1,1]}\n'
        '{"prompt_id":"private","lengths":[1,2,3,4],"rewards":[0,0,1,1]}\n'
        '{"prompt_id":"private","lengths":[1,2,3,4],"rewards":[0,0,1,1]}\n'
    )
    info = audit(file, n=4, k=2, draws=20)
    report = render(info)
    assert "4 groups / 3 prompt IDs / launch 4, keep 2" in report
    assert "private" not in report and "-66.67" in report and "-50.00" in report
    assert info["mixed"]["delta"] == pytest.approx(-2 / 3)


@pytest.mark.parametrize(
    "bad",
    [
        "{}",
        "{",
        '{"prompt_id":null,"lengths":[1,2],"rewards":[1,1]}',
        '{"prompt_id":true,"lengths":[1,2],"rewards":[1,1]}',
        '{"prompt_id":"X","lengths":[1,2],"rewards":[1]}',
        '{"prompt_id":1,"lengths":[1,2],"rewards":[0,-1]}',
    ],
)
def test_bad_log_identifies_the_row(tmp_path, bad):
    file = tmp_path / "broken.jsonl"
    file.write_text('{"prompt_id":1,"lengths":[1,2],"rewards":[1,1]}\n' + bad)
    with pytest.raises(ValueError, match="Row 2"):
        audit(file, n=2, k=2)


def test_exact_direct_input_validation():
    with pytest.raises(ValueError, match="positive"):
        exact([1, np.nan, 3], [1, 0, 0], 3, 2)
