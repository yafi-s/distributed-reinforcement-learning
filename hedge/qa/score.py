"""Scoring policy for unconstrained generations. No best-of-n evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Question, metrics, normalize


@dataclass
class Grades:
    reward: np.ndarray
    text_em: np.ndarray
    f1: np.ndarray
    truncated: np.ndarray
    special: np.ndarray
    empty: np.ndarray
    first: np.ndarray


def grade(tokenizer, rows: list[Question], tokens: np.ndarray) -> Grades:
    """Strict reward requires EOS, lexical output and no special IDs.

    Text EM and F1 give a second view, stripping specials and accepting
    whatever text was present at cutoff. Both use all reference answers.
    """
    shape = tokens.shape[:2]
    reward, text_em, truncated, special, empty = [np.zeros(shape, dtype=bool) for _ in range(5)]
    first = np.zeros(shape, dtype=bool)
    f1 = np.zeros(shape, dtype=np.float32)
    excluded = set(tokenizer.all_special_ids)
    size = len(tokenizer)
    for i, (item, group) in enumerate(zip(rows, tokens, strict=True)):
        for j, answer in enumerate(group):
            ids = answer[answer >= 0].tolist()
            if ids and ids[-1] == tokenizer.eos_token_id:
                ids.pop()
            else:
                truncated[i, j] = True
            safe = [token for token in ids if token < size and token not in excluded]
            special[i, j] = len(ids) != len(safe)
            text = normalize(tokenizer.decode(safe, clean_up_tokenization_spaces=False))
            empty[i, j] = not text
            hit, f1[i, j] = metrics(text, item.gold)
            text_em[i, j] = hit
            reward[i, j] = hit and bool(text) and not truncated[i, j] and not special[i, j]
            first[i, j] = reward[i, j] and text == item.gold[0]
    return Grades(reward, text_em, f1, truncated, special, empty, first)
