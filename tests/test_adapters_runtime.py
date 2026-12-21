"""Tests for shared Chapter 10 runtime cache, static weight version lock, ptxas parser, and cross-frontend MLA equivalence."""

from __future__ import annotations

import torch

from laypipe import A100_SPEC, H100_SPEC
from laypipe.runtime.cache import StaticWeightCache
from laypipe.runtime.ptxas import estimate_cta_per_sm, parse_ptx_and_log
from tests.test_mla_tilelang_extract import _make_tilelang_mla
from tests.test_mla_triton_extract import mla_triton_fp16


def test_static_weight_cache_version_lock_invalidation():
    """Verify PrepackHBM weight cache hits on unchanged tensor and invalidates immediately on in-place mutation."""
    cache = StaticWeightCache()
    calls = 0

    def repack(t: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return t.transpose(-1, -2).contiguous()

    w = torch.randn(32, 64)
    p1 = cache.get_or_repack("W", w, "prepack_v1", repack)
    p2 = cache.get_or_repack("W", w, "prepack_v1", repack)
    assert calls == 1 and cache.hits == 1 and p1 is p2

    # In-place mutation increments PyTorch `_version` -> MUST invalidate!
    w.add_(1.0)
    p3 = cache.get_or_repack("W", w, "prepack_v1", repack)
    assert calls == 2 and cache.misses == 2
    assert torch.allclose(p3, w.transpose(-1, -2))

    # Reallocation changes `data_ptr()` -> MUST invalidate!
    w_new = w.clone()
    p4 = cache.get_or_repack("W", w_new, "prepack_v1", repack)
    assert calls == 3 and p4 is not p3


def test_ptxas_parser_and_occupancy_cliff():
    log = (
        "ptxas info    : Used 128 registers, 16 bytes stack frame, "
        "8 bytes spill stores, 8 bytes spill loads\n"
        "ptxas info    : Used 114688 bytes smem, 384 bytes cmem[0]\n"
    )
    ptx = (
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [r1], [r2];\n"
        "cp.async.cg.shared.global [r3], [r4], 16;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 ...\n"
        "shfl.sync.bfly.b32 r5, r6, 1, 31, -1;\n"
    )
    ledger = parse_ptx_and_log(ptx_text=ptx, ptxas_log=log, threads_per_block=128, arch=H100_SPEC)
    assert ledger.regs_per_thread == 128
    assert ledger.spill_bytes == 16
    assert ledger.smem_bytes == 114688
    assert ledger.tma_cp_count == 1
    assert ledger.async_cp_count == 2
    assert ledger.wgmma_count == 1
    assert ledger.shfl_count == 1
    # Verify H100 113.5 KiB SMEM 2-CTA -> 1-CTA cliff!
    assert estimate_cta_per_sm(128, 113 * 1024, 128, H100_SPEC) == 2
    assert estimate_cta_per_sm(128, 117 * 1024, 128, H100_SPEC) == 1
    assert estimate_cta_per_sm(128, 81 * 1024, 128, A100_SPEC) == 2
    assert estimate_cta_per_sm(128, 84 * 1024, 128, A100_SPEC) == 1


def test_cross_frontend_mla_structural_equivalence():
    """TileLang MLA and Triton MLA must extract the exact same core algebraic topology."""
    g_tl = _make_tilelang_mla("float16").extract_graph()
    sig = {"Q": "*fp16", "QP": "*fp16", "C": "*fp16", "KP": "*fp16", "Y": "*fp16", "N": "i32"}
    consts = {"H": 128, "D": 128, "M": 64, "T_BLK": 64}
    g_tr = mla_triton_fp16.extract_graph(sig, consts)

    for g in (g_tl, g_tr):
        assert len(g.loops) == 1
        assert len([n for n in g.nodes.values() if n.kind == "load" and n.phase == "prologue"]) == 2
        assert len([n for n in g.nodes.values() if n.kind == "load" and n.phase == "in_loop"]) == 2
        assert len([n for n in g.nodes.values() if n.kind == "store" and n.phase == "epilogue"]) == 1
        assert len([n for n in g.nodes.values() if n.kind == "wgmma"]) == 3
        assert len([n for n in g.nodes.values() if n.kind == "reduce"]) == 2
        assert len([n for n in g.nodes.values() if n.kind == "phi"]) == 3
        assert len([e for e in g.edges.values() if e.is_loop_carried]) == 3

        # Verify shared KV/C fan-out structure matches across both compilers!
        fanout_loads = [
            (n, oe) for n, oe in g.fanout_nodes()
            if n.kind == "load" and n.phase == "in_loop"
        ]
        assert len(fanout_loads) == 1
        _, kv_edges = fanout_loads[0]
        assert len(kv_edges) == 2
        assert sum(1 for e in kv_edges if e.view_perm == (1, 0) and e.dst_port == "rhs") == 1
        assert sum(1 for e in kv_edges if e.view_perm is None and e.view_matrix is None and e.dst_port == "rhs") == 1
