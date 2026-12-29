"""Guard the eligibility and scoring of the exploratory passage edit."""

import numpy as np

from hedge.qa import data, years


class CharacterTokens:
    all_special_ids = [0, 1, 2]
    eos_token_id = 1

    def __len__(self):
        return 128

    def encode(self, text, add_special_tokens=True):
        return list(text.encode()) + ([self.eos_token_id] if add_special_tokens else [])

    def decode(self, ids, clean_up_tokenization_spaces=False):
        return bytes(ids).decode()


def test_edit_targets_one_annotation_and_preserves_both_lengths():
    tk = CharacterTokens()
    context = "The museum opened in 1984 and had moved by 1997."
    question = "When did it open?"
    string = f"question: {question} context: {context}"
    row = data.Question("qid", "article", "passage", tk.encode(string), ["1984"])
    start = context.index("1984")

    def pick(text=context, q=question, labels=None, offsets=None):
        return years.edit_one(tk, row, 0, text, q, labels or ["1984"], offsets or [start])

    edit = pick()
    assert edit == pick()
    assert tk.decode(edit.full[:-1]) == string.replace("1984", str(edit.new))
    assert tk.decode(edit.blank[:-1]) == f"question: {question}"
    assert edit.new != 1997 and 1900 <= edit.new < 2000 and edit.width == 4
    assert 5 <= abs(edit.old - edit.new) <= 40
    assert len(edit.full) == len(row.ids)
    assert pick(context + " Again in 1984.") is None
    assert pick(context.replace("1984", "19840")) is None
    assert pick(q="What happened in the year 1984?") is None
    assert pick(q="What is its name?") is None
    assert pick(offsets=[start + 1]) is None
    assert pick(labels=["1984", "1985"], offsets=[start, start]) is None
    assert pick(labels=["1984", "1984"], offsets=[start, start + 1]) is None
    assert all(year <= 2019 for year in years.candidates("qid", 2017, "", ""))


def test_year_prediction_and_paired_switches():
    tk = CharacterTokens()
    year = tk.encode("1984")
    tokens = np.array([[year, [*year[:4], -1], [2, *year[:3], 1], tk.encode("1960")]])
    np.testing.assert_array_equal(years.predict(tk, tokens), [[1984, 0, 0, 1960]])
    outcomes = np.array([[[1984, 1984, 0, 0]], [[1960, 1984, 1960, 0]], [[0, 1984, 1984, 0]]])
    rates = years.rates(outcomes, np.array([1984]), np.array([1960]))
    assert rates == dict(
        original=50.0, updated=50.0, stale=25.0, unprompted=50.0, paired=25.0, new_on_original=0.0
    )
