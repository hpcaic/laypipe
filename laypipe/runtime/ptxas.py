"""Shared T4: Parse real PTX / ptxas compiler telemetry for ptxas-First dead-family pruning."""

from __future__ import annotations

import hashlib
import re

from laypipe.core.ir import ArchSpec, H100_SPEC, PtxasLedger

_RE_REGS = re.compile(r"Used\s+(\d+)\s+registers")
_RE_SPILL_STORE = re.compile(r"(\d+)\s+bytes\s+spill\s+stores")
_RE_SPILL_LOAD = re.compile(r"(\d+)\s+bytes\s+spill\s+loads")
_RE_SMEM = re.compile(r"(\d+)\s+bytes\s+smem")
_RE_PTX_CP_ASYNC = re.compile(r"\bcp\.async\.(?:ca|cg|bulk)\b")
_RE_PTX_TMA = re.compile(r"\bcp\.async\.bulk\.tensor\b")
_RE_PTX_WGMMA = re.compile(r"\bwgmma\.mma_async\b")
_RE_PTX_SHFL = re.compile(r"\bshfl\.sync\b")


def estimate_cta_per_sm(
    regs_per_thread: int,
    smem_bytes: int,
    threads_per_block: int,
    arch: ArchSpec = H100_SPEC,
) -> int:
    """Compute physical CTA/SM occupancy ceiling from real ptxas regs and smem."""
    if threads_per_block <= 0:
        return 1
    warps_per_cta = max(1, (threads_per_block + 31) // 32)
    cta_by_warps = min(32, 64 // warps_per_cta)
    if regs_per_thread > 0:
        # NVIDIA SM allocates registers at 256-reg/warp granularity (8 regs/thread)
        aligned_regs = ((regs_per_thread + 7) // 8) * 8
        regs_per_cta = aligned_regs * warps_per_cta * 32
        cta_by_regs = arch.reg_file_per_sm // max(1, regs_per_cta)
    else:
        cta_by_regs = cta_by_warps
    if smem_bytes > 0:
        cta_by_smem = arch.smem_cap_bytes // smem_bytes
    else:
        cta_by_smem = cta_by_warps
    return max(0, min(cta_by_warps, cta_by_regs, cta_by_smem))


def parse_ptx_and_log(
    ptx_text: str = "",
    ptxas_log: str = "",
    *,
    regs: int | None = None,
    spill_bytes: int | None = None,
    smem_bytes: int | None = None,
    threads_per_block: int = 128,
    arch: ArchSpec = H100_SPEC,
) -> PtxasLedger:
    """Parse PTX assembly text + optional ptxas -v stderr log into PtxasLedger."""
    r = regs
    sp = spill_bytes
    sm = smem_bytes

    if ptxas_log:
        if r is None and (m := _RE_REGS.search(ptxas_log)):
            r = int(m.group(1))
        if sp is None:
            s_st = int(m.group(1)) if (m := _RE_SPILL_STORE.search(ptxas_log)) else 0
            s_ld = int(m.group(1)) if (m := _RE_SPILL_LOAD.search(ptxas_log)) else 0
            sp = s_st + s_ld
        if sm is None and (m := _RE_SMEM.search(ptxas_log)):
            sm = int(m.group(1))

    r = int(r or 0)
    sp = int(sp or 0)
    sm = int(sm or 0)

    tma_cnt = len(_RE_PTX_TMA.findall(ptx_text)) if ptx_text else 0
    async_cnt = len(_RE_PTX_CP_ASYNC.findall(ptx_text)) if ptx_text else 0
    wgmma_cnt = len(_RE_PTX_WGMMA.findall(ptx_text)) if ptx_text else 0
    shfl_cnt = len(_RE_PTX_SHFL.findall(ptx_text)) if ptx_text else 0
    sha = hashlib.sha256(ptx_text.encode("utf-8")).hexdigest() if ptx_text else ""

    cta_sm = estimate_cta_per_sm(r, sm, threads_per_block, arch)
    return PtxasLedger(
        regs_per_thread=r,
        spill_bytes=sp,
        smem_bytes=sm,
        cta_per_sm=cta_sm,
        async_cp_count=async_cnt,
        tma_cp_count=tma_cnt,
        wgmma_count=wgmma_cnt,
        shfl_count=shfl_cnt,
        raw_ptx_sha256=sha,
    )
