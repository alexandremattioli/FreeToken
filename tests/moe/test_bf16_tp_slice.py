"""bf16 MoE expert bank TP slicing (#62 generic path)."""

from __future__ import annotations

import torch

import freetoken.distributed.info as info_mod
from freetoken.distributed import DistributedInfo
from freetoken.models.loader import _slice_bf16_expert_layer_for_tp


def _set_tp(size: int, rank: int = 0) -> None:
    info_mod._TP_INFO = DistributedInfo(rank, size)


def test_gate_up_and_down_shard_tp2_rank1():
    _set_tp(2, 1)
    e, i, h = 4, 8, 16
    gu = torch.arange(e * 2 * i * h, dtype=torch.float32).view(e, 2 * i, h)
    dn = torch.arange(e * h * i, dtype=torch.float32).view(e, h, i) + 1000

    gu_s = _slice_bf16_expert_layer_for_tp(gu, "gate_up_proj", intermediate_size=i)
    dn_s = _slice_bf16_expert_layer_for_tp(dn, "down_proj", intermediate_size=i)

    assert gu_s.shape == (e, i, h)
    assert dn_s.shape == (e, h, i // 2)
    assert torch.equal(gu_s[0, : i // 2], gu[0, i // 2 : i])
    assert torch.equal(gu_s[0, i // 2 :], gu[0, i + i // 2 : i + i // 2 + i // 2])
    assert torch.equal(dn_s[0], dn[0, :, i // 2 : i])


def test_tp1_is_noop():
    _set_tp(1)
    t = torch.randn(2, 4, 8)
    out = _slice_bf16_expert_layer_for_tp(t, "gate_up_proj", intermediate_size=2)
    assert out is t
