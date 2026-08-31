"""nvfp4 MoE expert bank TP slicing (#62 generic path)."""

from __future__ import annotations

import torch

import freetoken.distributed.info as info_mod
from freetoken.distributed import DistributedInfo
from freetoken.models.nvfp4_banks import (
    _nvfp4_intermediate_shard,
    _place_nvfp4_down_cols,
    _place_nvfp4_gate_up_rows,
)


def _set_tp(size: int, rank: int = 0) -> None:
    info_mod._TP_INFO = DistributedInfo(rank, size)


def test_intermediate_shard_tp2_rank1():
    _set_tp(2, 1)
    i_full, i_local, i_lo = _nvfp4_intermediate_shard(8)
    assert (i_full, i_local, i_lo) == (8, 4, 4)


def test_gate_up_and_down_place_tp2_rank1():
    _set_tp(2, 1)
    _, i_local, i_lo = _nvfp4_intermediate_shard(8)
    h = 16
    gu_dst = torch.zeros(2 * i_local, h // 2, dtype=torch.uint8)
    gate = torch.arange(i_local * (h // 2), dtype=torch.uint8).view(i_local, h // 2) + 1
    up = torch.arange(i_local * (h // 2), dtype=torch.uint8).view(i_local, h // 2) + 100
    full_gate = torch.cat([torch.zeros(i_lo, h // 2, dtype=torch.uint8), gate])
    full_up = torch.cat([torch.zeros(i_lo, h // 2, dtype=torch.uint8), up])
    _place_nvfp4_gate_up_rows(gu_dst, full_gate, i_lo=i_lo, i_local=i_local, role="gate")
    _place_nvfp4_gate_up_rows(gu_dst, full_up, i_lo=i_lo, i_local=i_local, role="up")
    assert torch.equal(gu_dst[:i_local], gate)
    assert torch.equal(gu_dst[i_local:], up)

    dn_dst = torch.zeros(h, i_local // 2, dtype=torch.uint8)
    dn_src = torch.arange(h * 4, dtype=torch.uint8).view(h, 4)
    _place_nvfp4_down_cols(dn_dst, dn_src, i_lo=i_lo, i_local=i_local)
    assert torch.equal(dn_dst, dn_src[:, i_lo // 2 : (i_lo + i_local) // 2])
