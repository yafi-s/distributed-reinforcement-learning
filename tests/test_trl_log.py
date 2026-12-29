"""Tests for integrating with a separate trainer's numeric completion columns."""

import json

import pytest

from hedge.audit import audit
from hedge.trl_log import COLUMNS, groups, inspect, log_batch


def test_log_extra_is_rectangular_and_text_free():
    written = {}
    log_batch(written.__setitem__, 45, [10, 10], [[2, 3], [9]], [1.0, 0.0])
    assert tuple(written) == COLUMNS
    assert written["hr_tokens"] == [2, 1]
    assert written["hr_success"] == [1, 0]
    assert written["hr_generation"] == [45, 45]
    assert written["hr_prompt"] == [10, 10]
    for invalid in (None, 2, 0.5, float("nan")):
        untouched = {}
        with pytest.raises(ValueError):
            log_batch(untouched.__setitem__, 0, [1, 1], [[1], [2]], [1, invalid])
        assert not untouched
    with pytest.raises(ValueError):
        log_batch(written.__setitem__, 0, [1], [[]], [1])
    with pytest.raises(ValueError):
        log_batch(written.__setitem__, 0, [1, 2], [[1]], [1])


def test_siblings_checked_per_generation():
    a = [(0, 1, 1, 1), (0, 1, 3, 0)]
    b = [(1, 1, 2, 1), (1, 1, 4, 0)]
    rows = [a[0], b[0], a[1], b[1]]
    assert groups(rows, 2, [(0, 1), (1, 1)]) == [
        dict(generation=0, prompt_id=1, lengths=[1, 3], rewards=[1, 0]),
        dict(generation=1, prompt_id=1, lengths=[2, 4], rewards=[1, 0]),
    ]
    for invalid in (rows[:3], rows + rows, rows[:2], a + a, a + [(1, 1, None, 0)]):
        with pytest.raises(ValueError):
            groups(invalid, 2)
    with pytest.raises(ValueError, match="roster"):
        groups(b, 2, [(0, 1), (1, 1)])
    with pytest.raises(ValueError, match="roster"):
        groups(b, 2, [(1, 1), (1, 1)])


def test_read_parquet_and_recheck_numeric_rows(tmp_path):
    db = pytest.importorskip("duckdb")
    path = tmp_path / "completions_00002.parquet"
    with db.connect(config={"threads": 1}) as con:
        con.execute(
            """
            CREATE TABLE completions AS SELECT
              i//8 AS hr_generation, (i//4)%2 AS hr_prompt, 1+i%4 AS hr_tokens,
              (i%3=0)::DOUBLE AS hr_success, 'hidden text' AS prompt FROM range(16) t(i)
            """
        )
        con.execute("COPY completions TO ? (FORMAT PARQUET)", [str(path)])
    result, banks = inspect([path], expected=4, keep=2)
    assert result["clusters"] == 2
    assert result["prompts"] == 4
    assert "hidden text" not in str(banks)
    stream = tmp_path / "groups.jsonl"
    stream.write_text("".join(json.dumps(bank) + "\n" for bank in banks))
    assert result == audit(stream, 4, 2)
    with pytest.raises(ValueError, match="excess"):
        inspect([path, path], expected=4, keep=2)
