"""TileLang thin 3-function adapter (Chapter 10.1 & 10.2: T1 + T3).

Implements the exact 3 flat functions with zero OOP plugin scaffolding:
1. extract_graph(prim_func, static_weights, arch) -> Graph
2. lower_and_compile(prim_func, plan, arch) -> TileLangCompiledArtifact
3. TileLangOptimizedKernel.runtime_dispatch(*args, **kwargs)
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import subprocess
import tempfile
import threading
from dataclasses import dataclass, replace
from typing import Any, Callable

from laypipe.backends.tilelang.lower import (
    has_inloop_global_to_frag_copy,
    lower_tilelang_layout_plan,
)
from laypipe.backends.tilelang.pipeline_lower import lower_tilelang_pipeline_plan
from laypipe.core.compose import solve_graph_layouts
from laypipe.core.ir import (
    ArchSpec,
    Graph,
    JointPlan,
    LayoutPlan,
    PipelinePlan,
    PtxasLedger,
    detect_arch_spec,
)
from laypipe.core.tuner import TuneResult, ptxas_guided_tune
from laypipe.frontends.tilelang import extract_tilelang_graph
from laypipe.runtime.cache import (
    CachedCompiledEntry,
    RuntimeKernelCache,
    expand_tile_space,
    make_dispatch_key,
)
from laypipe.runtime.ptxas import estimate_cta_per_sm, parse_amdgcn_and_log, parse_ptx_and_log


@dataclass
class TileLangCompiledArtifact:
    """Result of deterministic TileLang compilation + ptxas telemetry extraction."""

    plan: JointPlan
    ir_str: str
    ir_sha256: str
    kernel: Any
    cuda_source: str
    ledger: PtxasLedger
    repack_fns: dict[str, Callable[[Any], Any]]


def extract_graph(
    prim_func: Any,
    *,
    static_weights: tuple[str, ...] = (),
    arch: ArchSpec | None = None,
    normalize: bool = True,
) -> Graph:
    """Adapter function 1: TileLang PrimFunc -> LayPipe flat Graph."""
    spec = arch or detect_arch_spec()
    return extract_tilelang_graph(
        prim_func,
        static_weights=static_weights,
        arch=spec,
        normalize=normalize,
    )


def _extract_tilelang_hip_ledger(
    compiled: Any,
    hip_src: str,
    dyn_smem: int,
    threads: int,
    arch: ArchSpec,
    *,
    extract_isa: bool = False,
) -> PtxasLedger:
    """AMD ROCm/HIP telemetry hook (`MI250` gfx90a / `MI300` gfx942) mapping TileLang `resource_usage` & HIP/ISA -> `PtxasLedger`.

    Reads clang `-Rpass-analysis=kernel-resource-usage` (`compiled.resource_usage`) exposed by TileLang 0.1.16+
    to capture unified `VGPRs + AGPRs`, `ScratchSize [bytes/lane]` / `n_spills`, static + dynamic LDS,
    and HIP MFMA/shuffle counts, always computing CDNA occupancy via `estimate_cta_per_sm`.
    """
    isa_text = ""
    if extract_isa:
        for attr in ("_get_amdgcn", "get_amdgcn", "_get_asm"):
            fn = getattr(compiled, attr, None)
            if callable(fn):
                try:
                    isa_text = str(fn())
                    break
                except Exception:
                    pass

    vgprs: int | None = None
    agprs: int | None = None
    spill_bytes: int | None = None
    static_lds = 0

    res_usage = getattr(compiled, "resource_usage", None)
    if isinstance(res_usage, dict) and res_usage:
        primary = next(iter(res_usage.values()))
        extra = getattr(primary, "extra", {}) or {}
        if "VGPRs" in extra:
            try:
                vgprs = int(extra["VGPRs"])
            except (TypeError, ValueError):
                pass
        if vgprs is None:
            v_reg = getattr(primary, "n_regs", None)
            if v_reg is not None:
                vgprs = int(v_reg)
        if "AGPRs" in extra:
            try:
                agprs = int(extra["AGPRs"])
            except (TypeError, ValueError):
                pass
        scr = int(getattr(primary, "scratch_bytes", 0) or 0)
        nsp = int(getattr(primary, "n_spills", 0) or 0)
        spill_bytes = max(scr, nsp * 4)
        if "LDS Size [bytes/block]" in extra:
            try:
                static_lds = int(extra["LDS Size [bytes/block]"])
            except (TypeError, ValueError):
                static_lds = 0

    if vgprs is None:
        v_raw = getattr(compiled, "n_regs", None)
        vgprs = int(v_raw) if v_raw else None
    if spill_bytes is None:
        nsp_raw = getattr(compiled, "n_spills", None)
        spill_bytes = int(nsp_raw) * 4 if nsp_raw else None

    base = parse_amdgcn_and_log(
        isa_text=isa_text or hip_src,
        metadata_log=isa_text,
        vgprs=vgprs,
        agprs=agprs,
        spill_bytes=spill_bytes,
        lds_bytes=None if isa_text else (dyn_smem + static_lds),
        threads_per_block=threads,
        arch=arch,
    )
    total_lds = max(dyn_smem + static_lds, base.smem_bytes)
    mfma_cnt = base.wgmma_count
    shfl_cnt = base.shfl_count
    if hip_src and not isa_text:
        mfma_cnt = max(mfma_cnt, len(re.findall(r"\b__builtin_amdgcn_mfma_[a-z0-9_]+\b", hip_src)))
        shfl_cnt = max(shfl_cnt, len(re.findall(r"\b__shfl(?:_xor|_down|_up)?\b|\btl::shfl_", hip_src)))
    return replace(
        base,
        smem_bytes=total_lds,
        wgmma_count=mfma_cnt,
        shfl_count=shfl_cnt,
        cta_per_sm=estimate_cta_per_sm(base.regs_per_thread, total_lds, threads, arch),
    )


def _extract_tilelang_ledger(
    compiled: Any,
    cuda_src: str,
    arch: ArchSpec,
    *,
    extract_ptx: bool = False,
) -> PtxasLedger:
    """Extract real SMEM / register / spill / instruction telemetry from a compiled TileLang JITKernel."""
    dyn_smem = 0
    threads = 128

    # 1. Exact dynamic SMEM & thread count directly from lowered TIR device_mod attrs (0ms, always exact!)
    artifact = getattr(compiled, "artifact", None)
    dev_mod = getattr(artifact, "device_mod", None) if artifact is not None else None
    if dev_mod is not None:
        try:
            for _, fn in dev_mod.functions.items():
                attrs = fn.attrs or {}
                if "dyn_shared_memory_buf" in attrs:
                    val = getattr(attrs["dyn_shared_memory_buf"], "value", attrs["dyn_shared_memory_buf"])
                    dyn_smem = max(dyn_smem, int(val))
                if "thread_extent" in attrs:
                    te = attrs["thread_extent"]
                    tx = te.get("threadIdx.x", None) if hasattr(te, "get") else None
                    if tx is not None:
                        threads = int(getattr(tx, "value", tx))
        except Exception:
            pass

    if dyn_smem == 0 and hasattr(compiled, "get_host_source"):
        try:
            host_src = str(compiled.get_host_source())
            m = re.search(r"(?:cuda|hip)FuncAttributeMaxDynamicSharedMemorySize\s*,\s*(\d+)", host_src)
            if m:
                dyn_smem = int(m.group(1))
            elif (m2 := re.search(r"smem_size\s*=\s*(\d+)", host_src)):
                dyn_smem = int(m2.group(1))
            elif "buf_dyn_shmem" in cuda_src:
                # TVM-FFI cached host wrapper passes exact dynamic SMEM as the last stack_ffi_any[N-1] int64 arg!
                mc = re.search(r"TVMFFIFunctionCall\(\s*\w+_kernel_packed\s*,[^,]+,\s*(\d+)\s*,", host_src)
                if mc:
                    last_idx = int(mc.group(1)) - 1
                    ms = re.findall(rf"\[{last_idx}\]\.v_int64\)\s*=\s*\(\(int64_t\)(\d+)\)", host_src[:mc.start()])
                    if ms:
                        dyn_smem = int(ms[-1])
        except Exception:
            pass
    if dyn_smem == 0 and cuda_src:
        offs = [int(x) for x in re.findall(r"buf_dyn_shmem\s*\+\s*(\d+)", cuda_src)]
        if offs:
            dyn_smem = max(offs)

    if cuda_src and threads == 128:
        mt = re.search(r"__launch_bounds__\(\s*(\d+)", cuda_src)
        if mt:
            threads = int(mt.group(1))

    if arch.backend_target == "hip":
        return _extract_tilelang_hip_ledger(
            compiled, cuda_src, dyn_smem, threads, arch, extract_isa=extract_ptx
        )

    ptx_text = ""
    ptxas_log = ""
    if extract_ptx and hasattr(compiled, "_get_ptx"):
        try:
            ptx_text = str(compiled._get_ptx())
        except Exception:
            ptx_text = ""
        if ptx_text:
            arch_flag = arch.isa_target if arch.isa_target.startswith("sm_") else (
                "sm_90a" if ("90" in arch.name or "h100" in arch.name.lower()) else "sm_80"
            )
            fd, ptx_path = tempfile.mkstemp(prefix="lp_", suffix=".ptx")
            os.close(fd)
            cubin_path = ptx_path + ".cubin"
            try:
                with open(ptx_path, "w", encoding="utf-8") as f:
                    f.write(ptx_text)
                proc = subprocess.run(
                    ["ptxas", "-v", f"-arch={arch_flag}", ptx_path, "-o", cubin_path],
                    capture_output=True, text=True, timeout=30,
                )
                ptxas_log = (proc.stderr or "") + "\n" + (proc.stdout or "")
            except Exception:
                ptxas_log = ""
            finally:
                for fp in (ptx_path, cubin_path):
                    if os.path.exists(fp):
                        os.unlink(fp)

    if ptx_text:
        base_led = parse_ptx_and_log(
            ptx_text=ptx_text,
            ptxas_log=ptxas_log,
            regs=(getattr(compiled, "n_regs", None) or None),
            smem_bytes=None,
            threads_per_block=threads,
            arch=arch,
        )
        total_smem = dyn_smem + base_led.smem_bytes
        return replace(
            base_led,
            smem_bytes=total_smem,
            cta_per_sm=estimate_cta_per_sm(base_led.regs_per_thread, total_smem, threads, arch),
        )

    ledger = parse_ptx_and_log(
        ptx_text=cuda_src,
        regs=(getattr(compiled, "n_regs", None) or None),
        spill_bytes=(getattr(compiled, "n_spills", 0) or 0) * 4,
        smem_bytes=dyn_smem,
        threads_per_block=threads,
        arch=arch,
    )
    if cuda_src:
        wgmma_c = len(re.findall(r"\btl::wgmma_(?:rs|ss)\b|\bwgmma\.mma_async\b", cuda_src))
        async_c = len(re.findall(r"\btl::cp_async_gs\b|\btl::tma_load\b", cuda_src))
        tma_c = len(re.findall(r"\btl::tma_load\b|\bcp\.async\.bulk\.tensor\b", cuda_src))
        shfl_c = len(re.findall(r"\b__shfl_xor_sync\b|\bshfl\.sync\b", cuda_src))
        ledger = PtxasLedger(
            regs_per_thread=ledger.regs_per_thread,
            spill_bytes=ledger.spill_bytes,
            smem_bytes=dyn_smem,
            cta_per_sm=ledger.cta_per_sm,
            async_cp_count=max(ledger.async_cp_count, async_c),
            tma_cp_count=max(ledger.tma_cp_count, tma_c),
            wgmma_count=max(ledger.wgmma_count, wgmma_c),
            shfl_count=max(ledger.shfl_count, shfl_c),
            raw_ptx_sha256=ledger.raw_ptx_sha256,
        )
    return ledger


_IR_COMPILE_CACHE: dict[tuple[str, str, str, tuple[tuple[str, Any], ...], bool], tuple[Any, str, PtxasLedger]] = {}
_IR_COMPILE_CACHE_LOCK = threading.Lock()


def lower_and_compile(
    prim_func: Any,
    plan: JointPlan,
    *,
    graph: Graph | None = None,
    static_weights: tuple[str, ...] = (),
    arch: ArchSpec | None = None,
    pass_configs: dict[str, Any] | None = None,
    annotate_swizzle: bool = True,
    lock_fragments: bool | None = None,
    extract_ptx: bool = False,
) -> TileLangCompiledArtifact:
    """Adapter function 2: Deterministically apply (Φ, P) to PrimFunc (Route B1 strict layout_map lock-in ON by default),
    compile via native TileLang, and parse hardware ledger.
    """
    import tilelang

    spec = arch or detect_arch_spec()
    host_spec = detect_arch_spec()
    cfg = dict(pass_configs or {})
    ws_disabled = (
        bool(cfg.get("tl.disable_warp_specialized", False))
        or (not plan.pipeline.warp_specialize and plan.pipeline.num_groups == 1)
    )
    # Only lock ISA-specific Fragment layouts when target `spec` matches the host GPU's MMA ISA
    # (prevents cross-testing `A100_SPEC` on an H100 host from locking `mma.sync` 2x2 onto `wgmma` 4x1!).
    same_mma_isa = (spec.mma_isa == host_spec.mma_isa)
    use_frag_lock = (ws_disabled and same_mma_isa) if lock_fragments is None else bool(lock_fragments)

    # Step 1: Apply automatic TileLang TIR layout lowering (native_equivalent keeps original layout untouched)
    target_func = prim_func
    repack_fns: dict[str, Callable[[Any], Any]] = {}
    g_use = graph
    if not plan.layout.native_equivalent:
        if g_use is None:
            g_use = extract_tilelang_graph(prim_func, static_weights=static_weights, arch=spec)
        target_func, repack_fns = lower_tilelang_layout_plan(
            prim_func,
            g_use,
            plan.layout,
            spec,
            annotate_swizzle=annotate_swizzle,
            lock_fragments=use_frag_lock,
        )

    # Step 2: Apply fine-grained PipelinePlan lowering (1-Group tl_pipeline_stage/order OR 2-Group T.WSSchedule)
    from laypipe.backends.tilelang.lower import _tir_dtype_bits

    has_subbyte_global = any(
        _tir_dtype_bits(str(b.dtype)) < 8 for b in target_func.buffer_map.values()
    )
    has_g2r = has_inloop_global_to_frag_copy(target_func)
    eff_pipe = plan.pipeline
    if (has_g2r or has_subbyte_global or not spec.supports_ws) and eff_pipe.warp_specialize:
        eff_pipe = replace(
            eff_pipe,
            sync_edges=(),
            warp_specialize=False,
            num_consumer_groups=1,
            ping_pong=False,
            cross_iter_compute_overlap=False,
        )
    target_func, used_ws_sched = lower_tilelang_pipeline_plan(
        target_func, eff_pipe, reg_profile=plan.reg_profile, arch=spec
    )

    # Step 3: Configure deterministic TileLang pass_configs matching P
    if has_subbyte_global and spec.supports_tma:
        cfg.setdefault("tl.disable_tma_lower", True)
    if has_g2r or has_subbyte_global or not spec.supports_ws:
        cfg["tl.disable_warp_specialized"] = True
    elif not eff_pipe.warp_specialize and eff_pipe.num_groups == 1:
        cfg.setdefault("tl.disable_warp_specialized", True)
    elif (eff_pipe.warp_specialize or used_ws_sched) and spec.supports_ws:
        cfg.setdefault("tl.disable_warp_specialized", False)

    ir_str = str(target_func.script(show_meta=True)) + f"\n// ws={not cfg.get('tl.disable_warp_specialized', False)}\n"
    ir_sha = hashlib.sha256(ir_str.encode("utf-8")).hexdigest()

    compile_target = spec.backend_target
    cache_key = (spec.name, compile_target, ir_sha, tuple(sorted((str(k), repr(v)) for k, v in cfg.items())), bool(extract_ptx))
    with _IR_COMPILE_CACHE_LOCK:
        cached = _IR_COMPILE_CACHE.get(cache_key)
    if cached is not None:
        compiled, cuda_src, ledger = cached
    else:
        compiled = tilelang.compile(target_func, target=compile_target, pass_configs=cfg)
        cuda_src = ""
        if hasattr(compiled, "get_kernel_source"):
            try:
                cuda_src = str(compiled.get_kernel_source())
            except Exception:
                cuda_src = ""
        ledger = _extract_tilelang_ledger(compiled, cuda_src, spec, extract_ptx=extract_ptx)
        with _IR_COMPILE_CACHE_LOCK:
            _IR_COMPILE_CACHE[cache_key] = (compiled, cuda_src, ledger)
    return TileLangCompiledArtifact(
        plan=plan,
        ir_str=ir_str,
        ir_sha256=ir_sha,
        kernel=compiled,
        cuda_source=cuda_src,
        ledger=ledger,
        repack_fns=repack_fns,
    )


def _bench_cuda_ms(fn: Callable[[], Any], *, warmup: int = 8, rep: int = 30) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st = torch.cuda.Event(enable_timing=True)
    ed = torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(rep):
        fn()
    ed.record()
    torch.cuda.synchronize()
    return float(st.elapsed_time(ed)) / float(rep)


def _prim_func_param_pairs(prim_func: Any) -> tuple[tuple[str, str], ...]:
    """Extract positional `(buffer_name, param_name)` pairs once to avoid rebuilding PrimFunc on hot dispatch."""
    return tuple(
        (
            str(prim_func.buffer_map[p].name) if p in prim_func.buffer_map else str(p.name),
            str(p.name),
        )
        for p in prim_func.params
    )


def _substitute_tilelang_repacks(
    prim_func: Any,
    args: tuple[Any, ...],
    repack_fns: dict[str, Callable[[Any], Any]],
    prepacked: dict[str, Any] | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """Map `repack_fns` (by buffer_map name or param name) onto positional TileLang call args."""
    exec_args = list(args)
    out_prepacked: dict[str, Any] = dict(prepacked or {})
    if not repack_fns:
        return exec_args, out_prepacked
    for idx, (bname, pname) in enumerate(_prim_func_param_pairs(prim_func)):
        if idx >= len(exec_args):
            break
        key_name = bname if bname in repack_fns else (pname if pname in repack_fns else None)
        if key_name is not None:
            if key_name not in out_prepacked:
                out_prepacked[key_name] = repack_fns[key_name](exec_args[idx])
            exec_args[idx] = out_prepacked[key_name]
    return exec_args, out_prepacked


def tune_tilelang_kernel(
    prim_func_or_factory: Any,
    sample_args: tuple[Any, ...],
    factory_kwargs: dict[str, Any] | None = None,
    *,
    tile_space: dict[str, list[int]] | None = None,
    static_weights: tuple[str, ...] = (),
    reuse_R: float = float("inf"),
    arch: ArchSpec | None = None,
    max_stages: int = 4,
    include_native: bool = True,
    include_ws_profiles: bool = True,
    per_bucket: int = 3,
    max_measure: int = 12,
    verify_fn: Callable[[Any, dict[str, Any]], float] | None = None,
    max_err_tol: float | None = None,
    pass_configs: dict[str, Any] | None = None,
    extract_ptx: bool = True,
    bench_warmup: int = 8,
    bench_rep: int = 30,
    compile_workers: int | None = None,
) -> TuneResult:
    """End-to-end LayPipe `ptxas`-First joint tuning directly on a TileLang `@T.prim_func` or kernel factory!

    Mirrors `laypipe.backends.triton.tune_triton_kernel` 1-to-1 using the exact same DSL-agnostic
    core pipeline (`solve_graph_layouts -> build_conditional_joint_pool -> stratified_shortlist -> ptxas_guided_tune`).
    """
    import torch

    spec = arch or detect_arch_spec()
    base_kw = dict(factory_kwargs or {})
    is_pf = hasattr(prim_func_or_factory, "buffer_map") and hasattr(prim_func_or_factory, "body")
    tile_cfgs = [{}] if is_pf else expand_tile_space(tile_space or {})

    pf_by_tile: dict[tuple[tuple[str, int], ...], Any] = {}
    graph_by_tile: dict[tuple[tuple[str, int], ...], tuple[Graph, list[LayoutPlan]]] = {}

    for tdict in tile_cfgs:
        tkey = tuple(sorted(tdict.items()))
        pf = prim_func_or_factory if is_pf else prim_func_or_factory(**{**base_kw, **tdict})
        g = extract_graph(pf, static_weights=static_weights, arch=spec)
        _, lplans = solve_graph_layouts(g, spec)
        g2s_plans = [
            lp for lp in lplans
            if all(
                not (
                    c.loop_depth > 0
                    and c.scope == "reg"
                    and (
                        g.nodes[g.edges[eid].src_op].kind == "load"
                        or "g2r" in c.call_action
                        or "ldg" in c.call_action
                        or "prepack_hbm_reg" in c.call_action
                    )
                )
                for eid, c in lp.contracts.items()
            )
        ]
        pf_by_tile[tkey] = pf
        graph_by_tile[tkey] = (g, g2s_plans if g2s_plans else lplans)

    def _compile_cb(jp: JointPlan) -> tuple[TileLangCompiledArtifact, PtxasLedger, str]:
        tkey = tuple(sorted(jp.tile.items()))
        pf_cur = pf_by_tile[tkey]
        g_cur = graph_by_tile[tkey][0]
        art = lower_and_compile(
            pf_cur,
            jp,
            graph=g_cur,
            static_weights=static_weights,
            arch=spec,
            pass_configs=pass_configs,
            extract_ptx=extract_ptx,
        )
        return art, art.ledger, art.ir_sha256

    def _bench_cb(art: TileLangCompiledArtifact, jp: JointPlan) -> tuple[float, float, float, bool]:
        tkey = tuple(sorted(jp.tile.items()))
        pf_cur = pf_by_tile[tkey]
        t_prep_ms = 0.0
        prepacked: dict[str, Any] = {}
        if art.repack_fns:
            # First invocation warms up PyTorch repack kernels/allocations and yields exec_args;
            # time steady-state one-time repack latency over 3 warmed repeats.
            exec_args, prepacked = _substitute_tilelang_repacks(pf_cur, sample_args, art.repack_fns)
            t_prep_ms = _bench_cuda_ms(
                lambda: _substitute_tilelang_repacks(pf_cur, sample_args, art.repack_fns),
                warmup=0,
                rep=3,
            )
        else:
            exec_args = list(sample_args)

        max_err = 0.0
        if verify_fn is not None:
            art.kernel(*exec_args)
            torch.cuda.synchronize()
            max_err = float(verify_fn(art.kernel, prepacked))
            if (not math.isfinite(max_err)) or (max_err_tol is not None and max_err > max_err_tol):
                return 0.0, t_prep_ms, max_err, False

        t_call_ms = _bench_cuda_ms(
            lambda: art.kernel(*exec_args),
            warmup=bench_warmup,
            rep=bench_rep,
        )
        return t_call_ms, t_prep_ms, max_err, True

    eff_workers = (
        min(4, max(1, os.cpu_count() or 1))
        if compile_workers is None
        else max(1, int(compile_workers))
    )
    return ptxas_guided_tune(
        graph_by_tile,
        compile_fn=_compile_cb,
        bench_fn=_bench_cb,
        arch=spec,
        reuse_R=None if reuse_R == float("inf") else reuse_R,
        budget=max_measure,
        max_stages=max_stages,
        per_bucket=per_bucket,
        include_native=include_native,
        include_ws_profiles=include_ws_profiles,
        compile_workers=eff_workers,
    )


class TileLangOptimizedKernel:
    """Callable wrapper returned by `@laypipe.optimize(...)` for TileLang kernel factories or PrimFuncs."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        tile_space: dict[str, list[int]] | None = None,
        static_weights: tuple[str, ...] = (),
        reuse_R: int | None = None,
        arch: ArchSpec | None = None,
        cache_dir: str | None = None,
        planner: Callable[[Graph, list[dict[str, int]], ArchSpec], list[JointPlan]] | None = None,
    ) -> None:
        self.fn = fn
        self.tile_space = tile_space or {}
        self.static_weights = tuple(static_weights)
        self.reuse_R = reuse_R
        self.arch = arch or detect_arch_spec()
        self.cache = RuntimeKernelCache(cache_dir=cache_dir)
        self.planner = planner
        self.last_graph: Graph | None = None
        self.last_artifact: TileLangCompiledArtifact | None = None
        self.last_tune_result: TuneResult | None = None
        self._is_prim_func = hasattr(fn, "buffer_map") and hasattr(fn, "body")
        self._kernel_id = getattr(fn, "__qualname__", getattr(fn, "__name__", "tilelang_kernel"))
        self.__name__ = getattr(fn, "__name__", "tilelang_kernel")

    def instantiate_prim_func(self, factory_kwargs: dict[str, Any] | None = None) -> Any:
        if self._is_prim_func:
            return self.fn
        kw = dict(factory_kwargs or {})
        tiles = expand_tile_space(self.tile_space)
        for k, v in tiles[0].items():
            kw.setdefault(k, v)
        return self.fn(**kw)

    def extract_graph(self, factory_kwargs: dict[str, Any] | None = None, *, normalize: bool = True) -> Graph:
        """Extract LayPipe Graph directly from the decorated TileLang DSL kernel."""
        pf = self.instantiate_prim_func(factory_kwargs)
        g = extract_graph(pf, static_weights=self.static_weights, arch=self.arch, normalize=normalize)
        self.last_graph = g
        return g

    def lower_and_compile(
        self,
        plan: JointPlan,
        *,
        factory_kwargs: dict[str, Any] | None = None,
        graph: Graph | None = None,
        pass_configs: dict[str, Any] | None = None,
        extract_ptx: bool = False,
    ) -> TileLangCompiledArtifact:
        """Lower and compile a specific `JointPlan` (symmetric with `TritonOptimizedKernel.lower_and_compile`)."""
        kw = dict(factory_kwargs or {})
        if not self._is_prim_func and plan.tile:
            kw.update(plan.tile)
        pf = self.instantiate_prim_func(kw)
        art = lower_and_compile(
            pf,
            plan,
            graph=graph,
            static_weights=self.static_weights,
            arch=self.arch,
            pass_configs=pass_configs,
            extract_ptx=extract_ptx,
        )
        self.last_artifact = art
        return art

    @staticmethod
    def _normalize_reuse_key(reuse_R: int | float | None) -> int | float | None:
        if reuse_R is None:
            return None
        val = float(reuse_R)
        if math.isinf(val):
            return None
        return int(val) if val.is_integer() else val

    def tune(
        self,
        sample_args: tuple[Any, ...],
        factory_kwargs: dict[str, Any] | None = None,
        *,
        reuse_R: float | None = None,
        **kwargs: Any,
    ) -> TuneResult:
        """Run `ptxas`-First joint tuning and cache the winning artifact (symmetric with `TritonOptimizedKernel.tune`)."""
        base_kw = dict(factory_kwargs or {})
        eff_r = (float(self.reuse_R) if self.reuse_R is not None else float("inf")) if reuse_R is None else float(reuse_R)
        res = tune_tilelang_kernel(
            self.fn,
            sample_args,
            base_kw,
            tile_space=kwargs.pop("tile_space", self.tile_space or None),
            static_weights=kwargs.pop("static_weights", self.static_weights),
            reuse_R=eff_r,
            arch=self.arch,
            **kwargs,
        )
        self.last_tune_result = res
        if res.best is not None and res.best.artifact is not None:
            best_art: TileLangCompiledArtifact = res.best.artifact
            self.last_artifact = best_art
            arg_specs = tuple(
                (tuple(a.shape), str(a.dtype)) if hasattr(a, "shape") and hasattr(a, "dtype") else (type(a).__name__, str(a))
                for a in sample_args
            )
            key_r = self._normalize_reuse_key(self.reuse_R if reuse_R is None else reuse_R)
            key = make_dispatch_key(
                self._kernel_id, self.arch.name, key_r,
                (arg_specs, tuple(sorted((k, str(v)) for k, v in base_kw.items()))),
            )
            pf_best = self.instantiate_prim_func({**base_kw, **best_art.plan.tile})
            entry = CachedCompiledEntry(
                plan_tag=best_art.plan.tag or best_art.plan.layout.tag,
                compiled_kernel=best_art.kernel,
                ir_sha256=best_art.ir_sha256,
                repack_fns=best_art.repack_fns,
                metadata={
                    "tile": best_art.plan.tile,
                    "arch": self.arch.name,
                    "param_names": _prim_func_param_pairs(pf_best),
                },
            )
            self.cache.put(key, entry)
        return res

    @property
    def native(self) -> Any:
        """Direct handle to the unmodified original TileLang PrimFunc or kernel factory."""
        return self.fn

    def compile_and_cache(
        self,
        factory_kwargs: dict[str, Any] | None = None,
        *,
        extra_plans: list[JointPlan] | None = None,
        cache_key: str | None = None,
    ) -> CachedCompiledEntry:
        """Compile Native-Equivalent baseline (+ any solver/planner plans) and cache best entry."""
        tile_cfgs = expand_tile_space(self.tile_space)
        base_kw = dict(factory_kwargs or {})
        first_kw = {**base_kw, **tile_cfgs[0]}
        pf0 = self.instantiate_prim_func(first_kw)
        graph = extract_graph(pf0, static_weights=self.static_weights, arch=self.arch)
        self.last_graph = graph

        # Mandatory Native-Equivalent fallback candidate (Chapter 10.4 safety invariant)
        native_warps = int(graph.attrs.get("num_warps", 4)) if self.arch.mma_isa == "mfma" else 4
        native_plan = JointPlan(
            tile=tile_cfgs[0],
            layout=LayoutPlan(tag="native_equivalent", native_equivalent=True),
            pipeline=PipelinePlan(num_stages=2, num_warps=native_warps, warp_specialize=self.arch.supports_ws),
            tag="native_equivalent",
        )
        candidates = [native_plan]
        if self.planner is not None:
            candidates.extend(self.planner(graph, tile_cfgs, self.arch))
        if extra_plans:
            candidates.extend(extra_plans)

        # Compile Native-Equivalent floor plus any planner candidates (deduplicated by IR SHA-256)
        compiled_arts: list[TileLangCompiledArtifact] = []
        seen_hashes: set[str] = set()
        for plan in candidates:
            pf = self.instantiate_prim_func({**base_kw, **plan.tile}) if not self._is_prim_func else self.fn
            g_cur = graph if plan.tile == tile_cfgs[0] else extract_graph(pf, static_weights=self.static_weights, arch=self.arch)
            art = lower_and_compile(pf, plan, graph=g_cur, static_weights=self.static_weights, arch=self.arch)
            if art.ir_sha256 in seen_hashes:
                continue
            seen_hashes.add(art.ir_sha256)
            compiled_arts.append(art)

        # If a planner supplied non-native candidates that compiled cleanly, select the best valid one
        # (Module 5 benchmark selector will plug in here; keep native_equivalent as fallback floor).
        chosen_art = compiled_arts[-1] if len(compiled_arts) > 1 else compiled_arts[0]
        self.last_artifact = chosen_art
        key = cache_key or make_dispatch_key(
            self._kernel_id, self.arch.name, self.reuse_R,
            tuple(sorted((k, str(v)) for k, v in base_kw.items())),
        )
        entry = CachedCompiledEntry(
            plan_tag=chosen_art.plan.tag or chosen_art.plan.layout.tag,
            compiled_kernel=chosen_art.kernel,
            ir_sha256=chosen_art.ir_sha256,
            repack_fns=chosen_art.repack_fns,
            metadata={
                "tile": chosen_art.plan.tile,
                "arch": self.arch.name,
                "param_names": _prim_func_param_pairs(pf0),
            },
        )
        self.cache.put(key, entry)
        return entry

    def __call__(
        self,
        *args: Any,
        factory_kwargs: dict[str, Any] | None = None,
        reuse_R: int | float | None = None,
        **kwargs: Any,
    ) -> Any:
        """Adapter function 3: Runtime dispatch with shape/dtype caching and version-locked PrepackHBM."""
        if not self._is_prim_func and not args and (kwargs or reuse_R is not None):
            # Allow calling factory style: kernel(M=..., N=..., K=...) -> returns bound dispatcher
            bound_kw = dict(kwargs)
            bound_r = reuse_R
            return lambda *t_args, **t_kw: self(*t_args, factory_kwargs=bound_kw, reuse_R=bound_r, **t_kw)

        arg_specs = tuple(
            (tuple(a.shape), str(a.dtype)) if hasattr(a, "shape") and hasattr(a, "dtype") else (type(a).__name__, str(a))
            for a in args
        )
        key_r = self._normalize_reuse_key(self.reuse_R if reuse_R is None else reuse_R)
        key = make_dispatch_key(
            self._kernel_id, self.arch.name, key_r,
            (arg_specs, tuple(sorted((k, str(v)) for k, v in (factory_kwargs or {}).items()))),
        )
        entry = self.cache.get(key)
        if entry is None:
            entry = self.compile_and_cache(factory_kwargs=factory_kwargs, cache_key=key)

        # Transparent version-locked PrepackHBM weight substitution (using cached param names; 0 PrimFunc rebuild)
        exec_args = list(args)
        if entry.repack_fns:
            param_names = entry.metadata.get("param_names")
            if param_names is None:
                param_names = _prim_func_param_pairs(self.instantiate_prim_func(factory_kwargs))
                entry.metadata["param_names"] = param_names
            for idx, (bname, pname) in enumerate(param_names):
                if idx >= len(exec_args):
                    break
                key_name = bname if bname in entry.repack_fns else (pname if pname in entry.repack_fns else None)
                if key_name is not None:
                    exec_args[idx] = self.cache.weights.get_or_repack(
                        key_name, exec_args[idx], entry.plan_tag, entry.repack_fns[key_name]
                    )

        return entry.compiled_kernel(*exec_args, **kwargs)
