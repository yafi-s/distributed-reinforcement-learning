"""Download-free coverage of incremental generation, tape coupling and gradients."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from hedge.qa import data, design, learn, parity, policy, score

transformers = pytest.importorskip("transformers")


def tiny(seed=120):
    cfg = transformers.T5Config(
        vocab_size=37,
        d_model=24,
        d_kv=8,
        d_ff=48,
        num_layers=2,
        num_heads=3,
        feed_forward_proj="gated-gelu",
        tie_word_embeddings=False,
        dropout_rate=0.15,
        decoder_start_token_id=0,
        eos_token_id=1,
        pad_token_id=0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = transformers.T5ForConditionalGeneration(cfg).eval()
        policy.adapt(model, seed, 2, 4, 8)
    return model


class ToyTokens:
    eos_token_id = 1
    all_special_ids = (0, 1, 2)

    def __len__(self):
        return 37

    def decode(self, tokens, clean_up_tokenization_spaces=False):
        words = {3: "A", 4: "blue", 5: "flag", 6: "red"}
        return " ".join(words.get(k, str(k)) for k in tokens)


def test_squad_scoring_strict_and_text():
    assert data.normalize(" THE bLue,  Flag's--up. ") == "blue flagsup"
    assert data.metrics("blue blue", ["blue flag", "green"]) == (False, 0.5)
    row = data.Question("x", "a", "p", [3, 4, 5, 1], ["red", "blue flag"])
    tokens = np.array(
        [
            [
                [3, 4, 5, 1],
                [4, 5, 1, -1],
                [4, 0, 5, 1],
                [4, 5, 2, 1],
                [4, 99, 5, 1],
                [4, 5, -1, -1],
                [1, -1, -1, -1],
                [4, 4, 1, -1],
                [6, 1, -1, -1],
            ]
        ]
    )
    g = score.grade(ToyTokens(), [row], tokens)
    assert g.reward.tolist() == [[True, True, False, False, False, False, False, False, True]]
    assert g.text_em.tolist() == [[True] * 6 + [False, False, True]]
    assert g.f1[0, 7] == 0.5
    assert g.special.sum() == 3 and g.truncated.sum() == 1 and g.empty.sum() == 1
    assert np.array_equal((design.codes(g) & design.HIT).astype(bool), g.reward)


def test_incremental_and_reference_agree_for_branched_tapes():
    model = tiny()
    params = learn.trainable(model)
    with torch.no_grad():
        for k, v in params.items():
            if k.endswith(".b"):
                v.fill_(0.012)
    # Repeated tickets have a long shared history. A different prompt
    # receiving precisely that tape must still have its own attention state.
    tape = np.random.default_rng(203).random((3, 8, 9))
    tape[:, 1, :] = tape[:, 0, :]
    tape[1] = tape[0]
    ids = [[6, 7, 1], [3, 1], [10, 7, 3, 9, 1]]
    stats = parity.compare(policy.Decoder(model, 9), params, ids, tape, 1.85)
    assert stats["prefix_nodes"] < stats["tokens"]
    assert stats["changed_actions"] == 0 and stats["cosine"] > 0.99999


def test_termination_and_duplicate_scores():
    model = tiny()
    model.lm_head.weight.data.zero_()
    memo = policy.Memory.project(model, policy.encode(model, [[3, 1], [4, 5, 1]]))
    decoder = policy.Decoder(model, 4)
    tape = np.full((2, 4, 4), 0.25)
    tape[:, 0, 0] = 1.5 / 37
    tape[1, 1, 2] = 1.5 / 37
    d = policy.generate(decoder, memo, tape, 1.0)
    assert d.lengths.tolist() == [[1, 4, 4, 4], [1, 3, 4, 4]]
    assert np.all(d.tokens[:, 0] == [1, -1, -1, -1])
    assert d.nodes == 8
    np.testing.assert_allclose(d.logp.detach(), -np.log(37) * d.lengths, rtol=1e-6)
    greedy = policy.generate(decoder, memo, tape, 1.0, True)
    assert np.all(greedy.tokens[:, 0] == 0)
    assert np.array_equal(greedy.tokens[:, 1:], d.tokens[:, 1:])
    tape[0, 0, 0] = 1.0
    with pytest.raises(ValueError):
        policy.generate(decoder, memo, tape, 1.0)


def test_adapter_isolation_and_initialization():
    model = tiny()
    other = learn.copy_policy(model)
    assert learn.weight_id(model) == learn.weight_id(other)
    for p, q in zip(model.parameters(), other.parameters(), strict=True):
        assert (p is q) == (not p.requires_grad)
    with torch.no_grad():
        next(iter(learn.trainable(other).values())).add_(0.5)
    assert learn.weight_id(model) != learn.weight_id(other)
    with pytest.raises(ValueError):
        policy.adapt(model, 1, 1, 1, 1.0)
    model.decoder.block[-1].layer[1].EncDecAttention.k.requires_grad_(True)
    with pytest.raises(ValueError, match="Trainable cross"):
        policy.Memory.project(model, policy.encode(model, [[3, 1]]))


def test_one_step_couples_tickets_without_sharing_optimizer_state():
    cfg = dict(batch=2, tickets=8, limit=6, temperature=1.75, clip_norm=1.0)
    model = tiny()
    a = learn.Learner(model, cfg, 0.005)
    b = learn.Learner(model, cfg, 0.005)
    tk = ToyTokens()
    rows = [data.Question(str(i), "t", "p", [i + 7, 1], []) for i in range(2)]
    memory = learn.make_memory(model, rows)
    # Force a nondegenerate positive by using a sampled, terminated answer
    # from a deterministic tape as this unit test's only reference.
    for seed in range(80):
        draw = policy.generate(a.decoder, memory, design.roll(seed, 0, cfg), cfg["temperature"])
        for row, tokens in zip(rows, draw.tokens, strict=True):
            row.gold = [data.normalize(tk.decode(seq[(seq > 2)])) for seq in tokens if 1 in seq]
        reward = score.grade(tk, rows, draw.tokens).reward
        if np.any(design.decision(seed, 0, "uniform", draw.lengths, reward).weights):
            break
    initial = learn.weight_id(model)
    r = a.update(tk, seed, 0, "uniform", rows, memory)
    assert r["norm"] > 0
    assert learn.weight_id(b.model) == initial == learn.weight_id(model) != r["model"]
    assert b.optimizer.state == {}
    z = b.update(tk, seed, 0, "race", rows, memory)
    assert r["actions"] == z["actions"]
    assert np.array_equal(r["flags"], z["flags"])

    # Differentiate on one fixed graph, then check against the independent
    # Preselect and Race training paths, before clipping or the optimizer step.
    from hedge.qa import shift

    spec = dict(arms=["uniform", "race", "audit", "census"], tape=seed, repeats=2)
    trial = shift.collect(policy.Decoder(model, cfg["limit"]), tk, rows, spec, cfg, 0)
    gram = shift.audit(trial, spec, cfg, 0)
    assert trial["actions"][0] == r["actions"]
    np.testing.assert_allclose(
        np.sqrt(gram.diagonal()[:2]), [r["norm"], z["norm"]], rtol=1e-6, atol=1e-8
    )
    assert learn.weight_id(model) == initial


def test_merged_model_uses_native_transformers_weights():
    from hedge.qa.inference import merge

    model = tiny()
    with torch.no_grad():
        for name, p in learn.trainable(model).items():
            if name.endswith(".b"):
                p.fill_(0.04)
    ids = torch.tensor([[6, 7, 1]])
    inputs = torch.tensor([[0, 9, 6, 7]])
    ref = model(input_ids=ids, decoder_input_ids=inputs).logits.detach()
    merged = merge(learn.copy_policy(model))
    assert not any(isinstance(m, policy.Adapter) for m in merged.modules())
    assert not any(p.requires_grad for p in merged.parameters())
    assert set(merged.state_dict()) == set(
        transformers.T5ForConditionalGeneration(model.config).state_dict()
    )
    torch.testing.assert_close(
        merged(input_ids=ids, decoder_input_ids=inputs).logits, ref, rtol=2e-5, atol=2e-5
    )
    # Weight sharing between trial copies must never mutate the source model.
    assert torch.equal(model(input_ids=ids, decoder_input_ids=inputs).logits, ref)


def test_prefix_sharing_and_independent_decoding_agree():
    from hedge.qa.benchmark import independent

    model = tiny()
    params = tuple(learn.trainable(model).values())
    decoder = policy.Decoder(model, 11)
    memory = policy.Memory.project(model, policy.encode(model, [[3, 1], [4, 7, 8, 9, 1]]))
    tape = np.random.default_rng(987).random((2, 8, 11))
    tape[:, 2:4] = tape[:, 0:1]
    x = policy.generate(decoder, memory, tape, 1.5)
    y = independent(decoder, memory, tape, 1.5)
    assert x.nodes < y.nodes == y.lengths.sum()
    assert np.array_equal(x.tokens, y.tokens)
    torch.testing.assert_close(x.logp, y.logp)
    weights = torch.randn(2, 8, generator=torch.Generator().manual_seed(829))
    g, h = [torch.autograd.grad((seq.logp * weights).sum(), params) for seq in (x, y)]
    torch.testing.assert_close(g, h, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("arm", ("uniform", "race", "audit"))
def test_online_cancellation_matches_masked_loss_and_gradient(arm, monkeypatch):
    from hedge.qa import stream

    # Flat but non-constant logits let us place the uniforms safely inside the
    # chosen tokens' CDF bins and still obtain a nonzero adapter gradient.
    model = tiny()
    with torch.no_grad():
        model.lm_head.weight.mul_(0.00001)
        for name, p in learn.trainable(model).items():
            if name.endswith(".b"):
                p.fill_(0.015)
    params = tuple(learn.trainable(model).values())
    cfg = dict(batch=4, tickets=8, limit=8, temperature=1.0)
    lengths = np.array(
        [[2, 3, 4, 4, 4, 5, 7, 8], [8, 7, 6, 3, 3, 4, 3, 4], [8] * 8, [3, 3, 3, 2, 7, 6, 5, 7]]
    )
    actions = np.full((4, 8, 8), 3)
    actions[:, :, 0] = [4, 6] * 4
    np.put_along_axis(actions, lengths[:, :, None] - 1, 1, axis=2)
    actions[2, ::2, -1] = 3  # cap without EOS
    tape = (actions + 0.5) / 37.0
    monkeypatch.setattr(design, "roll", lambda *args: tape)
    decoder = policy.Decoder(model, 8)
    tk = ToyTokens()
    rows = [data.Question(str(i), "t", "p", [i + 9, 1], ["blue"]) for i in range(4)]
    memory = learn.make_memory(model, rows)
    full = policy.generate(decoder, memory, tape, 1.0)
    assert np.array_equal(full.lengths, lengths)
    gold = score.grade(tk, rows, full.tokens)
    oracle = design.decision(478, 0, arm, lengths, gold.reward)
    loss = -(full.logp * torch.tensor(oracle.weights, dtype=torch.float32)).sum() / len(rows)
    expected = torch.autograd.grad(loss, params)
    assert any(g.count_nonzero() for g in expected)

    # Canceled answers, including tied losers, never reach the verifier.
    original = score.grade
    seen = []

    def recorder(tokenizer, questions, tokens):
        seen.extend(tokens[:, 0])
        return original(tokenizer, questions, tokens)

    monkeypatch.setattr(score, "grade", recorder)
    live = stream.collect(decoder, memory, tk, rows, 478, 0, arm, cfg)
    assert np.array_equal(seen, full.tokens[oracle.observed])
    assert np.array_equal(live.observed, oracle.observed)
    assert np.array_equal(live.draw.lengths.sum(1), oracle.work)
    assert np.array_equal(live.draw.lengths.max(1), oracle.barrier)
    assert np.array_equal(live.weights, oracle.weights)
    assert (live.rewards[~live.observed] == -1).all()
    actual = torch.autograd.grad(live.loss, params)
    torch.testing.assert_close(live.loss, loss, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-4)


def test_live_timing_records_preserve_hidden_slots_and_all_charge_identities(monkeypatch):
    from hedge.qa import cancellation as timing

    cfg = dict(batch=4, tickets=8, limit=8, temperature=1.0)
    model = tiny()
    with torch.no_grad():
        model.lm_head.weight.mul_(0.00001)
    inputs = [data.Question(str(i), "a", "p", [3, i + 5, 1], ["blue"]) for i in range(4)]
    decoder = policy.Decoder(model, 8)
    memory = learn.make_memory(model, inputs)
    lengths = np.array([[2, 3, 4, 5, 6, 7, 8, 8]] * 4)
    actions = np.full((4, 8, 8), 3)
    actions[:, :, 0] = [4, 6] * 4
    np.put_along_axis(actions, lengths[:, :, None] - 1, 1, axis=2)
    tape = (actions + 0.5) / 37.0
    monkeypatch.setattr(design, "roll", lambda *args: tape)
    row = timing.measure(decoder, memory, ToyTokens(), inputs, 2, timing.order()[0], cfg)
    uniform, race, audit = [timing.compare(row, arm, cfg) for arm in timing.ARMS]
    assert uniform["labels"] == race["labels"] == 16
    assert audit["labels"] >= 16
    assert race["tokens"] == 4 * (2 + 3 + 4 + 5 * 5)
    assert race["tokens"] <= audit["tokens"]
    for result in (uniform, race, audit):
        assert result["changed"] == result["mismatched_batches"] == 0
    row["race"]["rewards"][0][0] ^= 1
    with pytest.raises(ValueError, match="Matched prefixes"):
        timing.compare(row, "race", cfg)


def test_station_demo_counterbalances_order_without_changing_facts():
    from examples.qa_generate import station_inputs

    rows = list(station_inputs())
    assert len({text for _, text in rows}) == 6
    expected = {
        "Alder station reported five delays on Friday",
        "Birch station reported two delays on Friday",
        "Cedar station reported seven delays on Friday",
    }
    orders = []
    for name, text in rows:
        facts = text.rstrip(".").split(". ")
        assert len(facts) == 3 and set(facts) == expected
        order = [s.split()[0] for s in facts]
        assert name == " / ".join(order)
        orders.append(order)
    for column in zip(*orders, strict=True):
        assert sorted(column) == ["Alder", "Alder", "Birch", "Birch", "Cedar", "Cedar"]


@pytest.fixture
def live_recipe(monkeypatch):
    # Exercise the public training path, including the checkpoint cap and
    # partial resume. Fixed draws keep both sides' first update nonzero.
    cfg = dict(
        collector="stream",
        fit_split="test",
        seeds=[671],
        arms=["uniform", "race"],
        updates=3,
        tickets=8,
        batch=4,
        limit=6,
        temperature=1.0,
        clip_norm=1.0,
        work_cap=80,
        lr=0.003,
    )
    n = cfg["batch"] * cfg["updates"]
    bank = dict(splits={"test": dict(count=n)})
    pool = [data.Question(f"{i:064x}", "a", "p", [4, 5 + i, 1], ["blue"]) for i in range(n)]

    def build(*args):
        model = tiny()
        with torch.no_grad():
            model.lm_head.weight.mul_(0.00001)
        return model

    tape = np.full((4, 8, 6), 1.5 / 37)
    tape[:, :, 0] = np.array([4.5, 6.5] * 4) / 37
    monkeypatch.setattr(design, "roll", lambda *args: tape)
    monkeypatch.setattr(data, "fetch", lambda root: None)
    monkeypatch.setattr(data, "tokenizer", lambda root: ToyTokens())
    monkeypatch.setattr(data, "bank_info", lambda root: bank)
    monkeypatch.setattr(data, "questions", lambda root, split, ix: [pool[i] for i in ix])
    monkeypatch.setattr(learn, "build", build)
    return cfg


def test_paired_rates_keep_independent_optimizer_trajectories(tmp_path, monkeypatch, live_recipe):
    from hedge.qa import archive, compare, train

    cfg, alt = live_recipe, dict(live_recipe, lr=0.001)
    high, low = tmp_path / "high", tmp_path / "low"
    project = learn.make_memory
    calls = []

    def counted(model, rows):
        calls.append([row.uid for row in rows])
        return project(model, rows)

    monkeypatch.setattr(learn, "make_memory", counted)
    train.train(tmp_path, high, cfg, 1, partner=(low, alt))
    assert len(calls) == cfg["updates"]
    for paired, recipe in [(high, cfg), (low, alt)]:
        solo = paired.with_name(paired.name + "-solo")
        train.train(tmp_path, solo, recipe, 1)
        compare.fits(paired, solo, recipe, cfg["seeds"], cfg["arms"])
    for arm in cfg["arms"]:
        a, b = [archive.arrays(p / "train" / f"671-{arm}.npz") for p in (high, low)]
        assert a["norm"][0] == b["norm"][0] > 0
        assert a["actions"][0] == b["actions"][0]
        assert a["model"][0] != b["model"][0]

    (low / "train" / "671-race.json").unlink()
    calls.clear()
    train.train(tmp_path, high, cfg, 1, partner=(low, alt))
    assert len(calls) == cfg["updates"]
    compare.fits(low, tmp_path / "low-solo", alt, cfg["seeds"], cfg["arms"])
    calls.clear()
    train.train(tmp_path, high, cfg, 1, partner=(low, alt))
    assert not calls
    with pytest.raises(ValueError, match="directories"):
        train.train(tmp_path, high, cfg, 1, partner=(high, alt))
    with pytest.raises(ValueError, match="only in learning rate"):
        train.train(tmp_path, high, cfg, 1, partner=(low, dict(alt, limit=5)))


def test_rescore_from_raw_annotations_checks_all_rows_and_flags():
    from examples.qa_replay import rescore

    tk = ToyTokens()
    tokens = np.array(
        [
            [[3, 4, 5, 1], [4, 5, 0, 1], [4, 4, 1, -1], [4, 4, 1, -1], [6, 1, -1, -1]],
            [[6, 1, -1, -1], [1, -1, -1, -1], [6, 99, 1, -1], [6, 6, 6, 6], [3, 1, -1, -1]],
        ]
    )
    draw = policy.Draw(tokens, torch.zeros(2, 5), 12)
    refs = [["The blue, FLAG!", "red"], ["red", "an"]]
    rows = [("source", "question", "context", gold) for gold in refs]
    inputs = [data.Question("id", "a", "p", [], list(map(data.normalize, r))) for r in refs]
    grades = score.grade(tk, inputs, tokens)
    scores = dict(
        flags=design.codes(grades)[None],
        f1=grades.f1[None],
        representative=design.same_answer(tokens)[None],
        lengths=draw.lengths[None],
        nodes=[12],
        actions=[learn.actions_id(tokens)],
    )
    shown = rescore(tk, rows, draw, scores, 0, 0)
    assert shown[0] == ("A blue flag", True)
    assert shown[1] == ("blue flag", False)
    assert shown[-1] == ("red", True)
    # Even an unprinted question has to pass.
    scores["flags"][0, 1, 3] ^= design.CAPPED
    with pytest.raises(ValueError, match="Row 1 ticket 3 differs in flags"):
        rescore(tk, rows, draw, scores, 0, 0)


@torch.inference_mode()
def test_replay_native_action_check_distinguishes_greedy_from_sampling():
    from examples.qa_replay import native_check

    model = tiny()
    model.lm_head.weight.zero_()
    tokens = np.array([[0, 0, 0], [8, 1, -1], [5, 4, 1]])
    tape = (tokens.clip(min=0) + 0.5) / 37
    tape[0] = 0.75
    assert native_check(model, [4, 1], tokens, tape, 0.25) == (0, 8)
    tape[1, 0] = 0.75
    assert native_check(model, [4, 1], tokens, tape, 0.25) == (1, 8)


@pytest.mark.parametrize("collector", ["stream", "full"])
def test_restore_qa_after_crash_between_policy_commits(
    tmp_path, monkeypatch, live_recipe, collector
):
    from hedge.journal import Journal
    from hedge.qa import compare, train

    cfg = live_recipe
    if collector == "full":
        del cfg["collector"]
        cfg["arms"] += ["audit", "census", "permuted"]
    cfg["work_cap"] = 40
    target = tmp_path / "recover"
    train.train(tmp_path, tmp_path / "control", cfg, 1)
    original = Journal.commit

    def abort():
        raise InterruptedError

    def interrupt(journal, adapter, optimizer, record):
        cut = record["end"] == 2 and journal.directory.name.endswith("-race")
        return original(journal, adapter, optimizer, record, before_head=abort if cut else None)

    with monkeypatch.context() as patch:
        patch.setattr(Journal, "commit", interrupt)
        with pytest.raises(InterruptedError):
            train.train(tmp_path, target, cfg, 1, checkpoint_every=1)
    assert not list((target / "train").iterdir())
    with pytest.raises(ValueError, match="settings"):
        train.train(tmp_path, target, dict(cfg, lr=0.004), 1, checkpoint_every=1)
    checkpoint = target / "adapters" / "671-uniform-work.npz"
    weights = checkpoint.read_bytes()
    checkpoint.write_bytes(weights[:-1])
    with pytest.raises(ValueError, match="Damaged work checkpoint"):
        train.train(tmp_path, target, cfg, 1, checkpoint_every=1)
    checkpoint.write_bytes(weights)

    # The first arm needs one update, the rest two each. Both changes to
    # the interval and ignoring the uncommitted slot must be harmless.
    updates = []
    step = train.Trajectory.step

    def count(trajectory, *args):
        updates.append((trajectory.arm, len(trajectory.logs) + 1))
        return step(trajectory, *args)

    monkeypatch.setattr(train.Trajectory, "step", count)
    train.train(tmp_path, target, cfg, 1, checkpoint_every=3)
    assert updates == [(a, 2) for a in cfg["arms"][1:]] + [(a, 3) for a in cfg["arms"]]
    compare.fits(target, tmp_path / "control", cfg, cfg["seeds"], cfg["arms"])
    # Lose the final trial receipt between the last journal and publication.
    (target / "train" / "671-race.json").unlink()
    updates.clear()
    train.train(tmp_path, target, cfg, 1, checkpoint_every=3)
    assert not updates
    compare.fits(target, tmp_path / "control", cfg, cfg["seeds"], cfg["arms"])
