"""Two local Gloo processes, including an empty shard and coordinated rejections."""

import os
from datetime import timedelta

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from hedge.distributed import distributed_loss
from hedge.estimator import Rule, Selection, coefficients, required


def _worker(rank, store):
    torch.set_num_threads(1)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        backend="gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=120)
    )
    try:
        y = np.array([[1, 0, 0, 1, 1, 0, 1, 1], [1, 0, 1, 0, 1, 0, 0, 1]])
        head = np.broadcast_to(np.arange(8) < 4, y.shape)
        planned = np.broadcast_to(np.arange(8) % 2 == 1, y.shape)
        s = Selection(head, planned, np.array([False, True]))
        prompts = (41, 89)
        kwargs = dict(batch_id="step-3", version=3, prompts=prompts, selection=s)
        model = torch.nn.Linear(3, 1, bias=False).double()
        ddp = DistributedDataParallel(model)
        gen = torch.Generator().manual_seed(73)
        x = torch.randn((2, 8, 3), generator=gen, dtype=torch.float64)
        for arm in ("audit", "uniform", "paired", "census", "race", "mixture"):
            rule = Rule(arm, p=0.37)
            weights = coefficients(y, s, rule)
            reference = -(torch.from_numpy(weights)[:, :, None] * x).sum((0, 1)) / 2
            g, i = np.nonzero(required(s, rule))
            batch = np.column_stack((np.full(len(g), 3), np.array(prompts)[g], i, y[g, i]))
            for split in (0, 2, len(g)):
                keep = slice(0, split) if rank == 0 else slice(split, None)
                local = batch[keep].copy()
                ddp.zero_grad(set_to_none=True)
                # A graph-connected empty slice still runs the DDP reduction hooks.
                data = x[g[keep], i[keep]] if len(local) else x[0, :1]
                lp = ddp(data)[: len(local), 0]
                loss = distributed_loss(lp, local, rule=rule, **kwargs)
                loss.backward()
                torch.testing.assert_close(model.weight.grad[0], reference, atol=1e-12, rtol=1e-12)
        # Verify a peer never waits on the reward reduction after the first
        # rank has rejected its local input or used a different configuration.
        rule = Rule("audit")
        g, i = np.nonzero(required(s, rule))
        batch = np.column_stack((np.full(len(g), 3), np.array(prompts)[g], i, y[g, i]))
        for case, message in (
            ("stale", "Invalid shard"),
            ("bad_reward", "Invalid shard"),
            ("bad_prompt", "Invalid shard"),
            ("different_rule", "disagree"),
            ("different_batch", "disagree"),
            ("different_plan", "disagree"),
            ("missing", "Duplicate, missing"),
            ("duplicate", "Duplicate, missing"),
            ("cross_rank_duplicate", "Duplicate, missing"),
            ("nonfinite", "Invalid shard"),
        ):
            local = batch[rank::2].copy()
            args = dict(kwargs, rule=rule)
            if rank == 0:
                if case == "stale":
                    local[0, 0] -= 1
                elif case == "bad_reward":
                    local[0, 3] = 2
                elif case == "bad_prompt":
                    local[0, 1] = 47
                elif case == "different_rule":
                    args["rule"] = Rule("paired")
                elif case == "different_batch":
                    args["batch_id"] = "wrong"
                elif case == "different_plan":
                    args["selection"] = Selection(head, ~planned, s.audit)
                elif case == "missing":
                    local = local[:-1]
                elif case == "duplicate":
                    local[1] = local[0]
                elif case == "cross_rank_duplicate":
                    local[0] = batch[1]
            values = torch.ones(len(local))
            if case == "nonfinite" and rank == 0:
                values[0] = torch.nan
            with pytest.raises(ValueError, match=message):
                distributed_loss(values.requires_grad_(), local, **args)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires local Gloo")
def test_real_ddp_backward_with_uneven_and_empty_ranks(tmp_path):
    torch.multiprocessing.spawn(_worker, nprocs=2, args=((tmp_path / "store").resolve().as_uri(),))
