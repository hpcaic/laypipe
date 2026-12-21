"""TileLang thin 3-function adapter (Chapter 10.1 & 10.2: T1 + T3).

Implements the exact 3 flat functions with zero OOP plugin scaffolding:
1. extract_graph(prim_func, static_weights, arch) -> Graph
2. lower_and_compile(prim_func, plan, arch) -> TileLangCompiledArtifact
3. TileLangOptimizedKernel.runtime_dispatch(*args, **kwargs)
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, replace
from typing import Any, Callable

from laypipe.backends.tilelang.lower import (
    has_inloop_global_to_frag_copy,
    lower_tilelang_layout_plan,
)
from laypipe.backends.tilelang.pipeline_lower import lower_tilelang_pipeline_plan
from laypipe.core.ir import (
    ArchSpec,
    Graph,
    JointPlan,
    LayoutPlan,
    PipelinePlan,
    PtxasLedger,
    detect_arch_spec,
)
from laypipe.frontends.tilelang import extract_tilelang_graph
from laypipe.runtime.cache import (
    CachedCompiledEntry,
    RuntimeKernelCache,
    expand_tile_space,
    make_dispatch_key,
)
from laypipe.runtime.ptxas import estimate_cta_per_sm, parse_ptx_and_log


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
            m = re.search(r"cudaFuncAttributeMaxDynamicSharedMemorySize\s*,\s*(\d+)", host_src)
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

    ptx_text = ""
    ptxas_log = ""
    if extract_ptx and hasattr(compiled, "_get_ptx"):
        try:
            ptx_text = str(compiled._get_ptx())
        except Exception:
            ptx_text = ""
        if ptx_text:
            arch_flag = "sm_90a" if ("90" in arch.name or "h100" in arch.name.lower()) else "sm_80"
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


_IR_COMPILE_CACHE: dict[tuple[str, tuple[tuple[str, Any], ...], bool], tuple[Any, str, PtxasLedger]] = {}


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
    cfg = dict(pass_configs or {})
    ws_disabled = (
        bool(cfg.get("tl.disable_warp_specialized", False))
        or (not plan.pipeline.warp_specialize and plan.pipeline.num_groups == 1)
    )
    use_frag_lock = ws_disabled if lock_fragments is None else bool(lock_fragments)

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
    has_g2r = has_inloop_global_to_frag_copy(target_func)
    eff_pipe = plan.pipeline
    if has_g2r and eff_pipe.warp_specialize:
        eff_pipe = PipelinePlan(
            groups=eff_pipe.groups, stages=eff_pipe.stages, orders=eff_pipe.orders,
            versions=eff_pipe.versions, sync_edges=(),
            num_stages=eff_pipe.num_stages, num_warps=eff_pipe.num_warps,
            warp_specialize=False,
        )
    target_func, used_ws_sched = lower_tilelang_pipeline_plan(
        target_func, eff_pipe, reg_profile=plan.reg_profile
    )

    # Step 3: Configure deterministic TileLang pass_configs matching P
    if has_g2r:
        cfg["tl.disable_warp_specialized"] = True
    elif not eff_pipe.warp_specialize and eff_pipe.num_groups == 1:
        cfg.setdefault("tl.disable_warp_specialized", True)
    elif (eff_pipe.warp_specialize or used_ws_sched) and spec.supports_ws:
        cfg.setdefault("tl.disable_warp_specialized", False)

    ir_str = str(target_func.script(show_meta=True)) + f"\n// ws={not cfg.get('tl.disable_warp_specialized', False)}\n"
    ir_sha = hashlib.sha256(ir_str.encode("utf-8")).hexdigest()

    cache_key = (ir_sha, tuple(sorted((str(k), repr(v)) for k, v in cfg.items())), bool(extract_ptx))
    cached = _IR_COMPILE_CACHE.get(cache_key)
    if cached is not None:
        compiled, cuda_src, ledger = cached
    else:
        compiled = tilelang.compile(target_func, target="cuda", pass_configs=cfg)
        cuda_src = ""
        if hasattr(compiled, "get_kernel_source"):
            try:
                cuda_src = str(compiled.get_kernel_source())
            except Exception:
                cuda_src = ""
        ledger = _extract_tilelang_ledger(compiled, cuda_src, spec, extract_ptx=extract_ptx)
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
        native_plan = JointPlan(
            tile=tile_cfgs[0],
            layout=LayoutPlan(tag="native_equivalent", native_equivalent=True),
            pipeline=PipelinePlan(num_stages=2, warp_specialize=self.arch.supports_ws),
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
            metadata={"tile": chosen_art.plan.tile, "arch": self.arch.name},
        )
        self.cache.put(key, entry)
        return entry

    def __call__(self, *args: Any, factory_kwargs: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        """Adapter function 3: Runtime dispatch with shape/dtype caching and version-locked PrepackHBM."""
        if not self._is_prim_func and not args and kwargs:
            # Allow calling factory style: kernel(M=..., N=..., K=...) -> returns bound dispatcher
            bound_kw = dict(kwargs)
            return lambda *t_args, **t_kw: self(*t_args, factory_kwargs=bound_kw, **t_kw)

        arg_specs = tuple(
            (tuple(a.shape), str(a.dtype)) if hasattr(a, "shape") and hasattr(a, "dtype") else (type(a).__name__, str(a))
            for a in args
        )
        key = make_dispatch_key(
            self._kernel_id, self.arch.name, self.reuse_R,
            (arg_specs, tuple(sorted((k, str(v)) for k, v in (factory_kwargs or {}).items()))),
        )
        entry = self.cache.get(key)
        if entry is None:
            entry = self.compile_and_cache(factory_kwargs=factory_kwargs, cache_key=key)

        # Transparent version-locked PrepackHBM weight substitution (match buffer_map name OR param name!)
        exec_args = list(args)
        if entry.repack_fns:
            pf = self.instantiate_prim_func(factory_kwargs)
            for idx, p in enumerate(pf.params):
                if idx >= len(exec_args):
                    break
                bname = str(pf.buffer_map[p].name) if p in pf.buffer_map else str(p.name)
                key_name = bname if bname in entry.repack_fns else (str(p.name) if str(p.name) in entry.repack_fns else None)
                if key_name is not None:
                    exec_args[idx] = self.cache.weights.get_or_repack(
                        key_name, exec_args[idx], entry.plan_tag, entry.repack_fns[key_name]
                    )

        return entry.compiled_kernel(*exec_args, **kwargs)
