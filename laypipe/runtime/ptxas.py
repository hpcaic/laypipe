"""Shared T4: Parse real PTX / ptxas compiler telemetry for ptxas-First dead-family pruning."""

from __future__ import annotations

import hashlib
import re

from laypipe.core.ir import ArchSpec, H100_SPEC, MI250_SPEC, PtxasLedger

_RE_REGS = re.compile(r"Used\s+(\d+)\s+registers")
_RE_SPILL_STORE = re.compile(r"(\d+)\s+bytes\s+spill\s+stores")
_RE_SPILL_LOAD = re.compile(r"(\d+)\s+bytes\s+spill\s+loads")
_RE_SMEM = re.compile(r"(\d+)\s+bytes\s+smem")
_RE_PTX_CP_ASYNC = re.compile(r"\bcp\.async\.(?:ca|cg|bulk)\b")
_RE_PTX_TMA = re.compile(r"\bcp\.async\.bulk\.tensor\b")
_RE_PTX_WGMMA = re.compile(r"\bwgmma\.mma_async\b")
_RE_PTX_SHFL = re.compile(r"\bshfl\.sync\b")

# AMDGCN (CDNA2 MI250 / CDNA3 MI300) YAML metadata & ISA instruction telemetry patterns
_RE_AMD_VGPR = re.compile(r"\.vgpr_count:\s*(\d+)|\bvgpr_count\s*[:=]\s*(\d+)")
_RE_AMD_AGPR = re.compile(r"\.agpr_count:\s*(\d+)|\bagpr_count\s*[:=]\s*(\d+)")
_RE_AMD_LDS = re.compile(r"\.group_segment_fixed_size:\s*(\d+)|\blds_size\s*[:=]\s*(\d+)")
_RE_AMD_SPILL = re.compile(r"\.private_segment_fixed_size:\s*(\d+)|\bscratch_size\s*[:=]\s*(\d+)")
_RE_AMD_MFMA = re.compile(r"\bv_mfma_[a-z0-9_]+\b")
_RE_AMD_ASYNC_LDS = re.compile(r"\bbuffer_load_[^\n]*\blds\b")
_RE_AMD_SHFL = re.compile(r"\b(?:ds_bpermute\w*|ds_permute\w*|ds_swizzle\w*|v_permlane\w*|v_readlane\w*|v_readfirstlane\w*)\b")


def estimate_cta_per_sm(
    regs_per_thread: int,
    smem_bytes: int,
    threads_per_block: int,
    arch: ArchSpec = H100_SPEC,
) -> int:
    """Compute physical CTA/SM (or Workgroup/CU on AMD CDNA) occupancy ceiling from real regs and smem/LDS."""
    if threads_per_block <= 0:
        return 1
    if arch.mma_isa == "mfma":
        # AMD CDNA2 (MI250, gfx90a) / CDNA3 (MI300, gfx942):
        # 4 SIMDs/CU, wave64, max 32 wavefronts/CU (8 waves/SIMD), max 16 workgroups/CU,
        # unified 512 VGPRs (ArchVGPR + AccVGPR) allocated in 8-VGPR blocks per wave64.
        wsz = arch.warp_size
        waves_per_wg = max(1, (threads_per_block + wsz - 1) // wsz)
        wg_by_waves = min(16, 32 // waves_per_wg)
        if regs_per_thread > 0:
            aligned_vgprs = ((regs_per_thread + 7) // 8) * 8
            waves_per_simd = min(8, 512 // max(1, aligned_vgprs))
            wg_by_regs = (waves_per_simd * 4) // waves_per_wg
        else:
            wg_by_regs = wg_by_waves
        wg_by_lds = (arch.smem_cap_bytes // smem_bytes) if smem_bytes > 0 else wg_by_waves
        return max(0, min(wg_by_waves, wg_by_regs, wg_by_lds))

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


def parse_amdgcn_and_log(
    isa_text: str = "",
    metadata_log: str = "",
    *,
    vgprs: int | None = None,
    agprs: int | None = None,
    spill_bytes: int | None = None,
    lds_bytes: int | None = None,
    threads_per_block: int = 256,
    arch: ArchSpec = MI250_SPEC,
) -> PtxasLedger:
    """Parse AMDGCN ISA assembly (`llvm-objdump -d`) + AMDHSA YAML metadata into unified `PtxasLedger`.

    Ready-to-plug telemetry interface for AMD CDNA2 (MI250, `gfx90a`) and CDNA3 (MI300, `gfx942`) backends:
    - Sums unified `vgpr_count + agpr_count` into `regs_per_thread` (matching `gfx90a`/`gfx942` unified 512-VGPR pool).
    - Maps `.private_segment_fixed_size` -> `spill_bytes`, `.group_segment_fixed_size` -> `smem_bytes`.
    - Counts `v_mfma_*` -> `wgmma_count`, `buffer_load_* lds` -> `async_cp_count`, `ds_bpermute`/`ds_swizzle` -> `shfl_count`.
    """
    src_meta = metadata_log or isa_text

    def _first_int(pat: re.Pattern[str], txt: str) -> int | None:
        m = pat.search(txt)
        if not m:
            return None
        for g in m.groups():
            if g is not None:
                return int(g)
        return None

    v_cnt = vgprs if vgprs is not None else (_first_int(_RE_AMD_VGPR, src_meta) or 0)
    a_cnt = agprs if agprs is not None else (_first_int(_RE_AMD_AGPR, src_meta) or 0)
    total_regs = int(v_cnt) + int(a_cnt)
    sp = int(spill_bytes if spill_bytes is not None else (_first_int(_RE_AMD_SPILL, src_meta) or 0))
    lds = int(lds_bytes if lds_bytes is not None else (_first_int(_RE_AMD_LDS, src_meta) or 0))

    mfma_cnt = len(_RE_AMD_MFMA.findall(isa_text)) if isa_text else 0
    async_lds_cnt = len(_RE_AMD_ASYNC_LDS.findall(isa_text)) if isa_text else 0
    shfl_cnt = len(_RE_AMD_SHFL.findall(isa_text)) if isa_text else 0
    sha = hashlib.sha256(isa_text.encode("utf-8")).hexdigest() if isa_text else ""

    wg_per_cu = estimate_cta_per_sm(total_regs, lds, threads_per_block, arch)
    return PtxasLedger(
        regs_per_thread=total_regs,
        spill_bytes=sp,
        smem_bytes=lds,
        cta_per_sm=wg_per_cu,
        async_cp_count=async_lds_cnt,
        tma_cp_count=0,
        wgmma_count=mfma_cnt,
        shfl_count=shfl_cnt,
        raw_ptx_sha256=sha,
    )
