import hashlib
import itertools

import numpy as np
import pytest
import torch

from hedge.estimator import Rule, Selection, coefficients
from hedge.model import configure
from hedge.number_train import Bank, exact_loss, persist, project, restricted, sample, train
from hedge.numbers import MEANS, SAMPLED, credit, expected_coefficients, streams
from hedge.race import contracts


def test_order_polynomials_against_independent_cutoff_quadrature():
    mass = np.vstack((np.random.default_rng(544).dirichlet([0.2] * 3, 72), np.eye(3)))
    for flag in (True, False):
        expected = []
        for c, f, slow in mass:
            joint = np.array([[f, c * flag], [slow, c * (not flag)]])
            g, _ = contracts(joint)
            expected.append(np.stack([g[:, 0 if flag else 1, 1], g[:, 0, 0], g[:, 1, 0]], 1))
        for i, arm in enumerate(MEANS):
            actual = expected_coefficients(arm, mass, np.full(len(mass), flag))
            np.testing.assert_allclose(actual, np.stack(expected)[:, i], atol=1e-12, rtol=0)


@pytest.mark.parametrize("is_short", [True, False])
def test_exact_derivative_by_all_ordered_eight_ticket_pools(is_short):
    # Terms of equal duration are exchangeable in each block of iid draws.
    # Stable order is therefore equivalent here to integrating random ties.
    ids = np.array(list(itertools.product(range(3), repeat=8)))
    p = np.array([0.25, 0.45, 0.30])
    times = np.array([2 if is_short else 3, 2, 3])[ids]
    early = times.argsort(axis=1, kind="stable").argsort(axis=1) < 4
    plan = np.broadcast_to(np.arange(8) < 4, ids.shape)
    selection = Selection(early, plan, np.zeros(len(ids), bool))
    # Scores in a three-way logit model.
    score = np.eye(3)[ids] - p
    for arm, method in zip(MEANS, ("uniform", "race"), strict=True):
        w = coefficients((ids == 0).astype(int), selection, Rule(method))
        exact = np.einsum("b,bi,bij->j", p[ids].prod(1), w, score)
        c = expected_coefficients(arm, p[None], np.array([is_short]))[0]
        np.testing.assert_allclose(c @ (np.diag(p) - np.outer(p, p)), exact, atol=1e-12)


def test_numeric_order_and_compulsory_stops():
    first, follow, logp = restricted(torch.zeros(1, 10, 11, dtype=torch.double))
    np.testing.assert_allclose(logp.exp().numpy()[0], np.r_[0.1, np.full(99, 1 / 110)])
    u = np.array([[[0.01, 0.9], [0.11, 0.99], [0.19, 0.01], [0.99, 0.89], [0.65, 0.91]]])
    assert sample(first, follow, u).tolist() == [[0, 1, 10, 99, 6]]


def test_response_scores_by_full_grammar():
    configure(441)
    z = torch.randn(3, 10, 8, dtype=torch.double)
    gamma = torch.randn(8, requires_grad=True, dtype=torch.double)
    head = torch.randn(11, 8, dtype=torch.double)
    # Independent readout followed by explicit branching.
    logits = torch.einsum("bth,vh,h->btv", z, head, gamma)
    a = logits[:, 0, :10].log_softmax(-1)
    b = logits[:, 1:].log_softmax(-1)
    entries = [a[:, 0]]
    for i in range(1, 100):
        d = i if i < 10 else i // 10
        entries.append(a[:, d] + b[:, d - 1, 10 if i < 10 else i % 10])
    expected = torch.stack(entries, 1)
    _, _, logp = project(z, gamma, head)
    torch.testing.assert_close(logp, expected)
    f = torch.randn_like(expected)
    g = torch.autograd.grad(torch.sum(logp * f), gamma, retain_graph=True)[0]
    other = torch.autograd.grad(torch.sum(expected * f), gamma)[0]
    torch.testing.assert_close(g, other)
    for arm in MEANS:
        loss = exact_loss(logp, np.array([0, 8, 34]), arm)
        assert torch.isfinite(torch.autograd.grad(loss, gamma, retain_graph=True)[0]).all()


def test_on_policy_training_reproduces_tapes_and_parameter_deltas(tmp_path):
    configure(871)
    y = np.arange(18)
    # Give each prompt a moderately likely answer so every rule gets signal.
    z = torch.zeros(18, 10, 11, dtype=torch.double)
    for i in y:
        first = i if i < 10 else i // 10
        z[i, 0, first] = 3
        if first:
            z[i, first, 10 if i < 10 else i % 10] = 2
    bank = Bank(
        z, z, y, y, torch.ones(11, dtype=torch.double), torch.eye(11, dtype=torch.double), "test"
    )
    cfg = dict(batch=16, steps=7, rule=dict(n=8, k=4), train_size=len(y))
    idx, _, _ = streams(cfg, 45)
    firsts = []
    for arm in (*SAMPLED, *MEANS):
        a = train(bank, cfg, 45, arm, 0.01)
        path = tmp_path / (arm + ".npz")
        persist(path, a)
        assert np.linalg.norm(a["delta"]) > 0
        persist(path, train(bank, cfg, 45, arm, 0.01), compare=True)
        if arm in SAMPLED:
            firsts.append(a["answers"][0])
            trace = hashlib.sha256()
            _, _, schedule = streams(cfg, 45)
            for i, answers in enumerate(a["answers"]):
                credit(cfg, arm, answers, bank.train_gold[idx[i]], schedule, trace)
            assert trace.hexdigest() == a["trace"]
        else:
            assert a["answers"].size == 0
    assert all(np.array_equal(firsts[0], x) for x in firsts[1:])
    np.testing.assert_array_equal(y, np.arange(18))
    np.testing.assert_array_equal(bank.gamma, np.ones(11))


def test_branched_cache_matches_true_qwen_norm_after_updates():
    tr = pytest.importorskip("transformers")
    from hedge.number_cache import compare_model, compile_prefixes, readout

    configure(928)
    model = (
        tr.Qwen3ForCausalLM(
            tr.Qwen3Config(
                vocab_size=42,
                num_hidden_layers=2,
                hidden_size=32,
                num_attention_heads=4,
                head_dim=8,
                num_key_value_heads=2,
                intermediate_size=64,
                eos_token_id=2,
                pad_token_id=0,
                tie_word_embeddings=True,
            )
        )
        .eval()
        .requires_grad_(False)
    )
    vocab = list(range(5, 15)) + [2]
    prompts = [[8, 17, 3], [21, 19], [14, 7, 8, 23]]
    base, head = readout(model, vocab)
    # Include a real sequence of updates on this small network.
    z = torch.from_numpy(compile_prefixes(model, prompts, vocab, 0)).double()
    state = base.double().clone().requires_grad_(True)
    optimizer = torch.optim.AdamW([state], lr=0.05)
    for _ in range(4):
        optimizer.zero_grad(set_to_none=True)
        _, _, logp = project(z, state, head.double())
        exact_loss(logp, np.array([0, 4, 91]), "mean_race").backward()
        optimizer.step()
    delta = state.detach() - base
    assert delta.norm() > 0
    for offset in [torch.zeros_like(delta), delta]:
        record = compare_model(model, prompts, vocab, 0, offset.numpy())
        assert record["relative_score_error"] < 1e-5
        assert record["max_probability_error"] < 1e-6
        assert record["prefixes"] == 30
        torch.testing.assert_close(model.model.norm.weight, base)
        assert not model.model.norm.weight.requires_grad


def test_standalone_kit_and_offline_checks(tmp_path):
    from zipfile import ZipFile

    from hedge.numbers import _metrics
    from hedge.wire import dump, sha
    from scripts.numbers import pack, verify

    cache = tmp_path / "numbers"
    cache.mkdir()
    a = cache / "head.npy"
    np.save(a, np.ones((11, 20), np.float32), allow_pickle=False)
    dump(cache / "inputs.json", dict(arrays=dict(head=sha(a))))
    dest = tmp_path / "example.zip"
    n = pack(dest, cache, tmp_path)
    assert n == verify(dest, tmp_path)
    with ZipFile(dest, "a") as z:
        z.writestr("unexpected", "data")
    with pytest.raises(ValueError, match="manifest"):
        verify(dest, tmp_path)
    row = dict(
        correct=np.array([0.1, 0.5]), short=np.array([0.2, 0.1]), greedy=np.array([0, 33], np.uint8)
    )
    _, m = _metrics(row, np.array([5, 33]))
    assert m["one"] == 0.1 and m["two"] == 0.5
    row["short"][1] = 0.6
    with pytest.raises(ValueError, match="marginals"):
        _metrics(row, np.array([5, 33]))


def test_paired_resampling_matches_expanded_question_and_tape_indices():
    from hedge.numbers import _paired

    cfg = dict(bootstrap_seed=177, resamples=61)
    mat = np.array([[3.5, 4.4, -6], [8.8, -1, 3.3]])
    rng = np.random.default_rng(177)
    a = rng.multinomial(2, [0.5, 0.5], size=61)
    b = rng.multinomial(3, [1 / 3] * 3, size=61)
    values = [
        np.repeat(np.repeat(mat, left, axis=0), right, axis=1).mean()
        for left, right in zip(a, b, strict=True)
    ]
    np.testing.assert_allclose(_paired(mat, cfg), np.percentile(values, [2.5, 97.5]))


def test_question_normalization_detects_overlap():
    from hedge.number_cache import disjoint

    disjoint(["Add 2 and 3", "Add 1 and 2"], ["Add 12 and 3"])
    with pytest.raises(ValueError, match="Repeated"):
        disjoint(["Add １ and 2"], ["ADD 1 and 2?"])
