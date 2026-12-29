"""Triton/Gluon Thin 3-Function Adapter & `ptxas`-First Joint Tuner (`laypipe/backends/triton/driver.py`).

Mirrors `laypipe/backends/tilelang/driver.py` 1-to-1 with ZERO Triton C++ modifications:
1. `extract_graph(jit_fn, sample_args, constexprs, ...)` -> LayPipe flat `Graph` (with exact strides & trip counts)
2. `lower_and_compile(jit_fn, plan, ...)` -> `TritonCompiledArtifact` (routes non-native plans through
   `@gluon.jit` `gluon_to_ttgir -> make_llir -> make_ptx -> make_cubin`, 100% bypassing `make_ttgir`!)
3. `tune_triton_kernel(...)` & `TritonOptimizedKernel` -> end-to-end `ptxas`-First joint tuning +
   version-locked `PrepackHBM` weight caching + `R`-amortized piecewise dispatch.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import re
import tempfile
import threading
from dataclasses import dataclass, replace
from typing import Any, Callable

from laypipe.backends.triton.lower import (
    GluonDescSpec,
    GluonLoweringResult,
    lower_triton_to_gluon,
)
from laypipe.core.compose import solve_graph_layouts
from laypipe.core.ir import (
    ArchSpec,
    Graph,
    JointPlan,
    LayoutPlan,
    PtxasLedger,
    detect_arch_spec,
)
from laypipe.core.tuner import (
    TuneResult,
    ptxas_guided_tune,
)
from laypipe.frontends.triton import (
    TritonGraphHandle,
    extract_triton_graph,
    extract_ttir_graph,
    parse_triton_compiled_kernel,
)
from laypipe.runtime.cache import (
    RuntimeKernelCache,
    StaticWeightCache,
    expand_tile_space,
)


@dataclass
class TritonCompiledArtifact:
    """Result of deterministic Triton/Gluon compilation + ptxas telemetry extraction."""

    plan: JointPlan
    gluon_source: str
    ir_str: str
    ir_sha256: str
    kernel: Callable[..., Any]
    compiled: Any
    ledger: PtxasLedger
    repack_fns: dict[str, Callable[[Any], Any]]
    desc_specs: dict[str, GluonDescSpec]
    is_gluon: bool
    lowering: GluonLoweringResult | None = None
    prepare_launch: Callable[..., Callable[[], Any]] | None = None


_GLUON_MODULE_CACHE: dict[str, Any] = {}
_COMPILE_CACHE: dict[tuple[Any, ...], TritonCompiledArtifact] = {}
_CACHE_LOCK = threading.Lock()
_DEFAULT_GLUON_CACHE_DIR = os.path.join(tempfile.gettempdir(), "laypipe_gluon_cache")


def _unwrap_tensor(arg: Any) -> Any:
    """Extract underlying `torch.Tensor` if `arg` is a Triton/Gluon `TensorDescriptor`."""
    if hasattr(arg, "base") and hasattr(arg.base, "stride"):
        return arg.base
    return arg


def _make_gluon_descriptor(tensor: Any, spec: GluonDescSpec) -> Any:
    """Build a Hopper `GlTensorDesc` matching the exact SMEM `NVMMASharedLayout` emitted in `@gluon.jit`."""
    import triton.experimental.gluon.language as gl
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as GlTensorDesc

    layout = gl.NVMMASharedLayout(
        swizzle_byte_width=spec.swizzle_bytes,
        element_bitwidth=spec.elem_bits,
        rank=len(spec.block_shape),
        transposed=spec.transposed_layout,
    )
    return GlTensorDesc.from_tensor(tensor, list(spec.block_shape), layout)


def _bind_arg_map(
    jit_fn: Any,
    args: tuple[Any, ...],
    constexprs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Map `jit_fn.arg_names` to positional `args` + `constexprs`."""
    arg_names = list(getattr(jit_fn, "arg_names", ()))
    bound: dict[str, Any] = {}
    for i, val in enumerate(args):
        if i < len(arg_names):
            bound[arg_names[i]] = val
    if constexprs:
        bound.update(constexprs)
    return bound


def _load_gluon_function(
    res: GluonLoweringResult,
    cache_dir: str | None = None,
) -> Any:
    """Write content-addressed `@gluon.jit` source file and import its kernel function (cached by SHA-256)."""
    with _CACHE_LOCK:
        cached = _GLUON_MODULE_CACHE.get(res.source_sha256)
    if cached is not None:
        return getattr(cached, res.func_name)

    cdir = cache_dir or _DEFAULT_GLUON_CACHE_DIR
    os.makedirs(cdir, exist_ok=True)
    mod_name = f"lp_gluon_{res.source_sha256[:16]}"
    fpath = os.path.join(cdir, f"{mod_name}.py")
    if not os.path.exists(fpath):
        tmp_path = f"{fpath}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(res.source)
        os.replace(tmp_path, fpath)

    spec = importlib.util.spec_from_file_location(mod_name, fpath)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load generated Gluon module from {fpath}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with _CACHE_LOCK:
        _GLUON_MODULE_CACHE[res.source_sha256] = mod
    return getattr(mod, res.func_name)


def _eval_simple_int_expr(expr: str, env: dict[str, int]) -> int | None:
    """Safely evaluate integer bound expressions like `'K'`, `'4096'`, `'0'` from TTIR loop bounds."""
    s = expr.strip()
    if s in env:
        return env[s]
    try:
        return int(s)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# 1. Adapter Function 1: `extract_graph`
# ---------------------------------------------------------------------------

def extract_graph(
    jit_fn: Any,
    sample_args: tuple[Any, ...],
    constexprs: dict[str, Any] | None = None,
    *,
    static_weights: tuple[str, ...] = (),
    arch: ArchSpec | None = None,
    grid: tuple[int, ...] = (1,),
    fuse_elem_chains: bool = True,
    num_warps: int = 4,
) -> Graph:
    """Adapter function 1: `@triton.jit` + sample args -> LayPipe flat `Graph` via TTIR extraction.

    Automatically extracts exact tensor strides (for non-pow2 `can_tile_g2s_tma()` checks) and
    resolves runtime loop trip counts (e.g. `K // BK`) for analytical scoring & hard-gate checks.
    """
    spec = arch or detect_arch_spec()
    ce = dict(constexprs or {})
    ck = jit_fn.warmup(*sample_args, **ce, grid=grid, num_warps=num_warps)
    ttir = ck.asm["ttir"]

    arg_map = _bind_arg_map(jit_fn, sample_args, ce)
    tensor_strides: dict[str, tuple[int, ...]] = {}
    int_env: dict[str, int] = {}
    for name, val in arg_map.items():
        base = _unwrap_tensor(val)
        if hasattr(base, "stride") and callable(base.stride):
            tensor_strides[name] = tuple(int(s) for s in base.stride())
        elif isinstance(val, int) and not isinstance(val, bool):
            int_env[name] = int(val)

    graph = extract_ttir_graph(
        ttir,
        static_weights=static_weights,
        arch=spec,
        fuse_elem_chains=fuse_elem_chains,
        tensor_strides=tensor_strides,
    )
    graph.attrs["ttir_sha256"] = hashlib.sha256(ttir.encode("utf-8")).hexdigest()
    graph.attrs["num_warps"] = num_warps

    # Populate exact trip_count_est when loop bounds reference runtime integer args (e.g., `K`)
    lbounds = graph.attrs.get("loop_bounds") or {}
    for lid, lp in list(graph.loops.items()):
        if lp.trip_count_est is None and lid in lbounds:
            lb_v = _eval_simple_int_expr(str(lbounds[lid].get("lb_expr", "0")), int_env)
            ub_v = _eval_simple_int_expr(str(lbounds[lid].get("ub_expr", "")), int_env)
            st_v = int(lbounds[lid].get("step", lp.step or 1))
            if lb_v is not None and ub_v is not None and st_v > 0 and ub_v >= lb_v:
                trip = (ub_v - lb_v + st_v - 1) // st_v
                graph.loops[lid] = replace(lp, trip_count_est=trip)

    return graph


# ---------------------------------------------------------------------------
# 2. Adapter Function 2: `lower_and_compile`
# ---------------------------------------------------------------------------

def _make_gluon_launcher(
    gl_fn: Any,
    jit_fn: Any,
    res: GluonLoweringResult,
    default_grid: tuple[int, ...] | Callable[..., tuple[int, ...]],
    weight_cache: StaticWeightCache | None = None,
    plan_tag: str = "",
) -> tuple[Callable[..., Any], Callable[..., Callable[[], Any]]]:
    """Build a fast callable matching `jit_fn`'s signature PLUS a zero-overhead `prepare_launch`
    that pre-constructs `GlTensorDesc` wrappers ONCE outside benchmark loops."""
    arg_names = list(getattr(jit_fn, "arg_names", ()))
    name_to_pos = {name: i for i, name in enumerate(arg_names)}
    param_plan = [
        (pname, name_to_pos.get(pname, -1), res.desc_specs.get(pname), res.repack_fns.get(pname))
        for pname in res.runtime_params
    ]
    desc_cache: dict[tuple[str, int, tuple[int, ...], tuple[int, ...]], Any] = {}
    wcache = weight_cache if weight_cache is not None else StaticWeightCache()
    ptag = plan_tag or res.source_sha256[:12]
    nw = res.num_warps

    def _resolve_gl_args(
        call_args: tuple[Any, ...],
        prepacked: dict[str, Any] | None,
        call_kwargs: dict[str, Any],
    ) -> list[Any]:
        gl_call_args: list[Any] = []
        ptr_tensors: dict[str, Any] = {}
        n_pos = len(call_args)
        for pname, pos_i, spec, rfn in param_plan:
            if 0 <= pos_i < n_pos:
                val = call_args[pos_i]
            elif pname in call_kwargs:
                val = call_kwargs[pname]
            else:
                raise KeyError(f"Missing runtime argument '{pname}' for Gluon kernel '{res.func_name}'")
            if spec is not None:
                if prepacked is not None and pname in prepacked:
                    t = prepacked[pname]
                else:
                    t = _unwrap_tensor(val)
                    if rfn is not None:
                        t = wcache.get_or_repack(pname, t, ptag, rfn)
                if spec.is_pointer:
                    gl_call_args.append(t)
                    ptr_tensors[pname] = t
                else:
                    ckey = (pname, int(t.data_ptr()), t.shape, t.stride())
                    desc = desc_cache.get(ckey)
                    if desc is None:
                        desc = _make_gluon_descriptor(t, spec)
                        if len(desc_cache) > 64:
                            desc_cache.clear()
                        desc_cache[ckey] = desc
                    gl_call_args.append(desc)
            else:
                gl_call_args.append(val)
        for pname in res.pointer_params:
            t = ptr_tensors[pname]
            gl_call_args.extend((int(t.stride(-2)), int(t.stride(-1)), int(t.shape[-2]), int(t.shape[-1])))
        return gl_call_args

    def _run(*call_args: Any, grid: Any = None, prepacked: dict[str, Any] | None = None, **call_kwargs: Any) -> Any:
        gl_args = _resolve_gl_args(call_args, prepacked, call_kwargs)
        use_grid = grid if grid is not None else default_grid
        return gl_fn[use_grid](*gl_args, num_warps=nw)

    def _prepare_launch(
        *call_args: Any, grid: Any = None, prepacked: dict[str, Any] | None = None, **call_kwargs: Any
    ) -> Callable[[], Any]:
        gl_args = tuple(_resolve_gl_args(call_args, prepacked, call_kwargs))
        use_grid = grid if grid is not None else default_grid
        runner = gl_fn[use_grid]
        return lambda: runner(*gl_args, num_warps=nw)

    return _run, _prepare_launch


def lower_and_compile(
    jit_fn: Any,
    plan: JointPlan,
    *,
    graph: Graph | None = None,
    sample_args: tuple[Any, ...],
    constexprs: dict[str, Any] | None = None,
    grid: tuple[int, ...] = (1,),
    static_weights: tuple[str, ...] = (),
    arch: ArchSpec | None = None,
    cache_dir: str | None = None,
    weight_cache: StaticWeightCache | None = None,
) -> TritonCompiledArtifact:
    """Adapter function 2: Deterministically lower `(Graph, LayoutPlan, PipelinePlan)` -> `@gluon.jit`
    (or compile unmodified `@triton.jit` for `native_equivalent`), compile via Triton 3.7.1, and
    return exact `PtxasLedger` + launcher + `PrepackHBM` repackers.
    """
    spec = arch or detect_arch_spec()
    ce = dict(constexprs or {})
    ce.update({k: v for k, v in plan.tile.items() if k != "num_warps"})

    # --- Path A: Native-Equivalent baseline floor (unmodified @triton.jit via make_ttgir) ---
    if plan.layout.native_equivalent:
        ns = max(1, int(plan.pipeline.num_stages))
        nw = max(1, int(plan.pipeline.num_warps or 4))
        ws_flag = bool(plan.pipeline.warp_specialize)
        # Warmup native @triton.jit cleanly (pass warp_specialize only if supported by installed Triton)
        try:
            if ws_flag:
                ck = jit_fn.warmup(*sample_args, **ce, grid=grid, num_stages=ns, num_warps=nw, warp_specialize=True)
            else:
                ck = jit_fn.warmup(*sample_args, **ce, grid=grid, num_stages=ns, num_warps=nw)
        except (TypeError, KeyError):
            ck = jit_fn.warmup(*sample_args, **ce, grid=grid, num_stages=ns, num_warps=nw)

        if hasattr(ck, "_init_handles"):
            ck._init_handles()
        ttgir = str(ck.asm.get("ttgir", ""))
        isa_asm = str(ck.asm.get("amdgcn", "")) if spec.backend_target == "hip" else str(ck.asm.get("ptx", ""))
        ir_sha = hashlib.sha256(
            f"native|{plan.tile}|s={ns}|w={nw}|ws={ws_flag}|{isa_asm}".encode("utf-8")
        ).hexdigest()
        ledger = parse_triton_compiled_kernel(ck, spec)

        default_grid = grid

        def _native_run(*call_args: Any, grid: Any = None, prepacked: Any = None, **call_kwargs: Any) -> Any:
            use_grid = grid if grid is not None else default_grid
            kw = dict(ce)
            kw.update(call_kwargs)
            kw["num_stages"] = ns
            kw["num_warps"] = nw
            if ws_flag:
                try:
                    return jit_fn[use_grid](*call_args, **kw, warp_specialize=True)
                except (TypeError, KeyError):
                    pass
            return jit_fn[use_grid](*call_args, **kw)

        def _native_prepare(
            *call_args: Any, grid: Any = None, prepacked: Any = None, **call_kwargs: Any
        ) -> Callable[[], Any]:
            use_grid = grid if grid is not None else default_grid
            kw = dict(ce)
            kw.update(call_kwargs)
            kw["num_stages"] = ns
            kw["num_warps"] = nw
            runner = jit_fn[use_grid]
            if ws_flag:
                try:
                    runner(*call_args, **kw, warp_specialize=True)
                    return lambda: runner(*call_args, **kw, warp_specialize=True)
                except (TypeError, KeyError):
                    pass
            return lambda: runner(*call_args, **kw)

        return TritonCompiledArtifact(
            plan=plan,
            gluon_source="",
            ir_str=ttgir,
            ir_sha256=ir_sha,
            kernel=_native_run,
            compiled=ck,
            ledger=ledger,
            repack_fns={},
            desc_specs={},
            is_gluon=False,
            lowering=None,
            prepare_launch=_native_prepare,
        )

    # --- Path B: LayPipe-Triton (Gluon) — 100% bypasses make_ttgir! ---
    g_use = graph
    if g_use is None:
        g_use = extract_graph(
            jit_fn, sample_args, ce, static_weights=static_weights, arch=spec, grid=grid,
            num_warps=int(plan.pipeline.num_warps or 4),
        )

    res = lower_triton_to_gluon(g_use, plan, arch=spec)
    arg_sig = tuple(
        (tuple(_unwrap_tensor(a).shape), str(_unwrap_tensor(a).dtype))
        if hasattr(_unwrap_tensor(a), "shape") and hasattr(_unwrap_tensor(a), "dtype")
        else (type(a).__name__, str(a))
        for a in sample_args
    )
    repack_sig = (
        tuple(sorted(res.repack_fns.keys())),
        tuple((rp.get("tensor_name"), rp.get("P_rows"), rp.get("c_off")) for rp in plan.layout.repacks),
        tuple((rw.get("kind"), rw.get("P_k_rows"), rw.get("c_k")) for rw in plan.layout.rewrites),
    )
    ckey = (spec.name, res.source_sha256, res.num_warps, arg_sig, tuple(grid), repack_sig)
    if ckey in _COMPILE_CACHE:
        prev = _COMPILE_CACHE[ckey]
        if weight_cache is not None:
            gl_fn = _load_gluon_function(res, cache_dir=cache_dir)
            new_launcher, new_prep = _make_gluon_launcher(
                gl_fn, jit_fn, res, default_grid=grid, weight_cache=weight_cache,
                plan_tag=plan.tag or res.source_sha256[:12],
            )
            return replace(prev, plan=plan, repack_fns=res.repack_fns, kernel=new_launcher, prepare_launch=new_prep)
        return replace(prev, plan=plan, repack_fns=res.repack_fns)

    gl_fn = _load_gluon_function(res, cache_dir=cache_dir)

    # Build warmup arguments (GlTensorDesc on Hopper TMA; raw/repacked Tensor + stride/dim scalars on Ampere)
    bound = _bind_arg_map(jit_fn, sample_args, ce)
    gl_warmup_args: list[Any] = []
    warmup_ptr_tensors: dict[str, Any] = {}
    for pname in res.runtime_params:
        val = bound[pname]
        if pname in res.desc_specs:
            dspec = res.desc_specs[pname]
            t = _unwrap_tensor(val)
            if pname in res.repack_fns:
                t = res.repack_fns[pname](t)
            if dspec.is_pointer:
                gl_warmup_args.append(t)
                warmup_ptr_tensors[pname] = t
            else:
                gl_warmup_args.append(_make_gluon_descriptor(t, dspec))
        else:
            gl_warmup_args.append(val)
    for pname in res.pointer_params:
        t = warmup_ptr_tensors[pname]
        gl_warmup_args.extend((int(t.stride(-2)), int(t.stride(-1)), int(t.shape[-2]), int(t.shape[-1])))

    ck = gl_fn.warmup(*gl_warmup_args, grid=grid, num_warps=res.num_warps)
    if hasattr(ck, "_init_handles"):
        ck._init_handles()
    ttgir = str(ck.asm.get("ttgir", ""))
    ledger = parse_triton_compiled_kernel(ck, spec)

    launcher, prepare_launch = _make_gluon_launcher(
        gl_fn,
        jit_fn,
        res,
        default_grid=grid,
        weight_cache=weight_cache,
        plan_tag=plan.tag or res.source_sha256[:12],
    )

    art = TritonCompiledArtifact(
        plan=plan,
        gluon_source=res.source,
        ir_str=ttgir,
        ir_sha256=res.source_sha256,
        kernel=launcher,
        compiled=ck,
        ledger=ledger,
        repack_fns=res.repack_fns,
        desc_specs=res.desc_specs,
        is_gluon=True,
        lowering=res,
        prepare_launch=prepare_launch,
    )
    with _CACHE_LOCK:
        _COMPILE_CACHE[ckey] = art
    return art


# ---------------------------------------------------------------------------
# 3. End-to-End `ptxas`-First Joint Tuning on Triton/Gluon Backend
# ---------------------------------------------------------------------------

def _bench_cuda_ms(fn: Callable[[], Any], *, warmup: int = 10, rep: int = 40) -> float:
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


def tune_triton_kernel(
    jit_fn: Any,
    sample_args: tuple[Any, ...],
    constexprs: dict[str, Any] | None = None,
    *,
    grid_fn: Callable[[dict[str, int]], tuple[int, ...]] | tuple[int, ...],
    tile_space: dict[str, list[int]] | None = None,
    static_weights: tuple[str, ...] = (),
    reuse_R: float = float("inf"),
    arch: ArchSpec | None = None,
    max_stages: int = 4,
    include_native: bool = True,
    include_ws_profiles: bool = True,
    per_bucket: int = 3,
    max_measure: int = 12,
    verify_fn: Callable[[Callable[..., Any], dict[str, Any]], float] | None = None,
    max_err_tol: float | None = None,
    args_fn: Callable[[dict[str, int]], tuple[Any, ...]] | None = None,
    cache_dir: str | None = None,
    bench_warmup: int = 8,
    bench_rep: int = 30,
    compile_workers: int = 1,
) -> TuneResult:
    """End-to-end LayPipe `ptxas`-First joint tuning directly on a user's `@triton.jit` kernel!

    Runs the EXACT same DSL-agnostic core solver (`solve_graph_layouts -> build_conditional_joint_pool
    -> stratified_shortlist -> ptxas_guided_tune`) as the TileLang backend, compiling LayPipe plans
    via `@gluon.jit` (bypassing `make_ttgir`) and comparing against Native `@triton.jit` on the
    exact same Triton LLVM/PTX/`ptxas` compiler!
    """
    import torch

    spec = arch or detect_arch_spec()
    base_ce = dict(constexprs or {})
    tile_cfgs = expand_tile_space(tile_space or {})

    def _grid_for_tile(tdict: dict[str, int]) -> tuple[int, ...]:
        return grid_fn(tdict) if callable(grid_fn) else tuple(grid_fn)

    # Probe base TTIR once to map each TensorDescriptor axis cleanly to its constexpr tile symbol
    # (general value + role-based resolution: works for arbitrary user tile param names!).
    arg_names = list(getattr(jit_fn, "arg_names", ()))
    desc_axis_keys: dict[str, list[str | None]] = {}
    has_desc_arg = any(hasattr(a, "base") and hasattr(a, "block_shape") for a in sample_args)
    if args_fn is None and has_desc_arg and any(bool(td) for td in tile_cfgs):
        base_g = extract_graph(
            jit_fn, sample_args, base_ce, static_weights=static_weights, arch=spec, grid=_grid_for_tile({})
        )
        tile_keys_set = {k for td in tile_cfgs for k in td}
        all_ce_int_keys = [k for k, v in base_ce.items() if isinstance(v, int) and not isinstance(v, bool)]
        arg_by_name = {arg_names[i]: sample_args[i] for i in range(min(len(arg_names), len(sample_args)))}

        def _pick_axis_key(role_pat: str, dim_val: int) -> str | None:
            val_matches = [k for k in all_ce_int_keys if int(base_ce[k]) == dim_val]
            if len(val_matches) == 1:
                return val_matches[0] if val_matches[0] in tile_keys_set else None
            pool = val_matches if val_matches else all_ce_int_keys
            for k in pool:
                if re.search(role_pat, k, re.IGNORECASE):
                    return k if k in tile_keys_set else None
            return None

        loop_ivars = [
            str(lb_d["ivar"])
            for lb_d in (base_g.attrs.get("loop_bounds") or {}).values()
            if isinstance(lb_d, dict) and lb_d.get("ivar")
        ]
        for node in base_g.nodes.values():
            if node.kind in ("load", "store") and node.attrs.get("is_descriptor") and node.hbm_boundary is not None:
                pname = node.hbm_boundary.tensor_name
                c_exprs = node.attrs.get("coord_exprs", ())
                desc_obj = arg_by_name.get(pname)
                bshape = getattr(desc_obj, "block_shape", node.shape)
                ax_keys: list[str | None] = []
                for ax_i, ce_str in enumerate(c_exprs):
                    s = str(ce_str)
                    d_val = int(bshape[ax_i]) if ax_i < len(bshape) else -1
                    if "program_id(0)" in s:
                        ax_keys.append(_pick_axis_key(r"(?:^|_)(?:b?m|row|q)$", d_val))
                    elif "program_id(1)" in s:
                        ax_keys.append(_pick_axis_key(r"(?:^|_)(?:b?n|col)$", d_val))
                    elif any(iv in s for iv in loop_ivars):
                        ax_keys.append(_pick_axis_key(r"(?:^|_)(?:b?k|n_kv|kv|red)$", d_val))
                    else:
                        uniq = [k for k in all_ce_int_keys if int(base_ce[k]) == d_val]
                        ax_keys.append(uniq[0] if (len(uniq) == 1 and uniq[0] in tile_keys_set) else None)
                desc_axis_keys[pname] = ax_keys

    def _args_for_tile(tdict: dict[str, int]) -> tuple[Any, ...]:
        if args_fn is not None:
            return args_fn(tdict)
        if not tdict:
            return sample_args
        from triton.tools.tensor_descriptor import TensorDescriptor

        out_args: list[Any] = []
        for idx, a in enumerate(sample_args):
            pname = arg_names[idx] if idx < len(arg_names) else ""
            if hasattr(a, "base") and hasattr(a, "block_shape") and pname in desc_axis_keys:
                ax_keys = desc_axis_keys[pname]
                new_bs = [
                    int(tdict[ak]) if (ak is not None and ak in tdict) else int(d)
                    for d, ak in zip(a.block_shape, ax_keys)
                ]
                out_args.append(TensorDescriptor.from_tensor(a.base, new_bs))
            else:
                out_args.append(a)
        return tuple(out_args)

    graph_by_tile: dict[tuple[tuple[str, int], ...], tuple[Graph, list[LayoutPlan]]] = {}
    args_by_tile: dict[tuple[tuple[str, int], ...], tuple[Any, ...]] = {}

    for tdict in tile_cfgs:
        tkey = tuple(sorted(tdict.items()))
        ce_t = {**base_ce, **{k: v for k, v in tdict.items() if k != "num_warps"}}
        t_args = _args_for_tile(tdict)
        explicit_nw = int(tdict["num_warps"]) if "num_warps" in tdict else None
        g = extract_graph(
            jit_fn,
            t_args,
            ce_t,
            static_weights=static_weights,
            arch=spec,
            grid=_grid_for_tile(tdict),
            num_warps=(explicit_nw or 4),
        )
        # Auto-select 2-warpgroup Consumer (8 warps = 256 threads) on NVIDIA warp32 unless explicit;
        # on AMD CDNA2 wave64, 4 warps is already 256 threads so keep 4 warps by default to avoid VGPR pressure.
        if explicit_nw is None and spec.mma_isa != "mfma":
            max_wgmma_mn = max(
                ((int(n.shape[0]), int(n.shape[1])) for n in g.nodes.values() if n.kind in ("wgmma", "mma") and len(n.shape) == 2),
                default=(64, 64),
                key=lambda s: s[0] * s[1],
            )
            if max_wgmma_mn[0] >= 128 and max_wgmma_mn[1] >= 128:
                g.attrs["num_warps"] = 8
        _, lplans = solve_graph_layouts(g, spec)
        # Filter to G2S/TMA-compatible plans on Hopper TMA descriptors and A100 in-loop 2D cp.async loads;
        # on AMD CDNA2 (`mfma`), keep all Pareto plans (prepacked MFMA-B uses zero-LDS G2R Direct; dynamic 2D loads stage via LDS).
        def _is_async_g2s_load(src_n: Any, contract: Any) -> bool:
            if src_n.attrs.get("is_descriptor"):
                return True
            if spec.mma_isa == "mfma":
                return False
            return (not spec.supports_tma) and (src_n.loop_id is not None) and (len(src_n.shape) == 2)

        g2s_plans = [
            lp for lp in lplans
            if all(
                (c.scope == "shared" or not _is_async_g2s_load(g.nodes[g.edges[eid].src_op], c))
                for eid, c in lp.contracts.items()
                if g.nodes[g.edges[eid].src_op].kind == "load"
            )
        ]
        graph_by_tile[tkey] = (g, g2s_plans if g2s_plans else lplans)
        args_by_tile[tkey] = t_args

    wcache = StaticWeightCache()

    def _compile_cb(jp: JointPlan) -> tuple[TritonCompiledArtifact, PtxasLedger, str]:
        tkey = tuple(sorted(jp.tile.items()))
        g_cur = graph_by_tile[tkey][0]
        t_args = args_by_tile[tkey]
        ce_t = {**base_ce, **{k: v for k, v in jp.tile.items() if k != "num_warps"}}
        art = lower_and_compile(
            jit_fn,
            jp,
            graph=g_cur,
            sample_args=t_args,
            constexprs=ce_t,
            grid=_grid_for_tile(jp.tile),
            static_weights=static_weights,
            arch=spec,
            cache_dir=cache_dir,
            weight_cache=wcache,
        )
        return art, art.ledger, art.ir_sha256

    def _bench_cb(art: TritonCompiledArtifact, jp: JointPlan) -> tuple[float, float, float, bool]:
        tkey = tuple(sorted(jp.tile.items()))
        t_args = args_by_tile[tkey]
        g_tuple = _grid_for_tile(jp.tile)
        bound = _bind_arg_map(jit_fn, t_args, {**base_ce, **jp.tile})

        # Measure steady-state one-time PrepackHBM cost (`t_prep_ms`) after 1 warmup pass
        prepacked: dict[str, Any] = {}
        t_prep_ms = 0.0
        if art.repack_fns:
            raw_by_name = {pname: _unwrap_tensor(bound[pname]) for pname in art.repack_fns}
            for pname, rfn in art.repack_fns.items():
                prepacked[pname] = rfn(raw_by_name[pname])

            def _run_repacks() -> None:
                for pname, rfn in art.repack_fns.items():
                    rfn(raw_by_name[pname])

            t_prep_ms = _bench_cuda_ms(_run_repacks, warmup=0, rep=3)

        launch_fn = (
            art.prepare_launch(*t_args, grid=g_tuple, prepacked=prepacked)
            if art.prepare_launch is not None
            else (lambda: art.kernel(*t_args, grid=g_tuple, prepacked=prepacked))
        )
        # Verify numerical accuracy before timing if verify_fn provided
        max_err = 0.0
        if verify_fn is not None:
            launch_fn()
            torch.cuda.synchronize()
            max_err = float(verify_fn(art.kernel, prepacked))
            if (not math.isfinite(max_err)) or (max_err_tol is not None and max_err > max_err_tol):
                return 0.0, t_prep_ms, max_err, False

        t_call_ms = _bench_cuda_ms(
            launch_fn,
            warmup=bench_warmup,
            rep=bench_rep,
        )
        return t_call_ms, t_prep_ms, max_err, True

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
        compile_workers=compile_workers,
    )


# ---------------------------------------------------------------------------
# 4. `@laypipe.optimize(...)` Unified Triton Kernel Wrapper (Backward-Compatible!)
# ---------------------------------------------------------------------------

class TritonOptimizedKernel(TritonGraphHandle):
    """Wrapper returned by `@laypipe.optimize(...)` for `@triton.jit` kernels.

    Inherits from `TritonGraphHandle` for 100% backward compatibility with `extract_graph(signature, constexprs)`
    AND adds full LayPipe-Triton (Gluon) compilation, `ptxas`-First tuning, and cached execution!
    """

    def __init__(
        self,
        jit_fn: Any,
        *,
        tile_space: dict[str, list[int]] | None = None,
        static_weights: tuple[str, ...] = (),
        reuse_R: int | None = None,
        arch: ArchSpec | None = None,
        cache_dir: str | None = None,
        planner: Callable[[Graph, list[dict[str, int]], ArchSpec], list[JointPlan]] | None = None,
    ) -> None:
        super().__init__(
            jit_fn,
            tile_space=tile_space,
            static_weights=static_weights,
            arch=arch,
        )
        self.reuse_R = float(reuse_R) if reuse_R is not None else float("inf")
        self.cache_dir = cache_dir
        self.planner = planner
        self.cache = RuntimeKernelCache(cache_dir=cache_dir)
        self.last_graph: Graph | None = None
        self.last_artifact: TritonCompiledArtifact | None = None
        self.last_tune_result: TuneResult | None = None

    def extract_graph(
        self,
        signature_or_args: dict[str, str] | tuple[Any, ...],
        constexprs: dict[str, Any] | None = None,
        *,
        grid: tuple[int, ...] = (1,),
        fuse_elem_chains: bool = True,
    ) -> Graph:
        """Extract LayPipe Graph from TTIR — supports BOTH `(signature_dict, constexprs)` (legacy)
        AND `(sample_args_tuple, constexprs)` (live TensorDescriptor warmup with strides & trip counts)."""
        if isinstance(signature_or_args, dict):
            g = extract_triton_graph(
                self.jit_fn,
                signature_or_args,
                constexprs or {},
                static_weights=self.static_weights,
                arch=self.arch,
            )
        else:
            g = extract_graph(
                self.jit_fn,
                tuple(signature_or_args),
                constexprs or {},
                static_weights=self.static_weights,
                arch=self.arch,
                grid=grid,
                fuse_elem_chains=fuse_elem_chains,
            )
        self.last_graph = g
        return g

    def lower_and_compile(
        self,
        plan: JointPlan,
        *,
        sample_args: tuple[Any, ...],
        constexprs: dict[str, Any] | None = None,
        grid: tuple[int, ...] = (1,),
        graph: Graph | None = None,
    ) -> TritonCompiledArtifact:
        art = lower_and_compile(
            self.jit_fn,
            plan,
            graph=graph,
            sample_args=sample_args,
            constexprs=constexprs,
            grid=grid,
            static_weights=self.static_weights,
            arch=self.arch,
            cache_dir=self.cache_dir,
            weight_cache=self.cache.weights,
        )
        self.last_artifact = art
        return art

    def tune(
        self,
        sample_args: tuple[Any, ...],
        constexprs: dict[str, Any] | None = None,
        *,
        grid_fn: Callable[[dict[str, int]], tuple[int, ...]] | tuple[int, ...],
        reuse_R: float | None = None,
        **kwargs: Any,
    ) -> TuneResult:
        res = tune_triton_kernel(
            self.jit_fn,
            sample_args,
            constexprs,
            grid_fn=grid_fn,
            tile_space=kwargs.pop("tile_space", self.tile_space or None),
            static_weights=kwargs.pop("static_weights", self.static_weights),
            reuse_R=self.reuse_R if reuse_R is None else float(reuse_R),
            arch=self.arch,
            cache_dir=self.cache_dir,
            **kwargs,
        )
        self.last_tune_result = res
        if res.best is not None and res.best.artifact is not None:
            self.last_artifact = res.best.artifact
        return res

    @property
    def native(self) -> Any:
        """Direct handle to the unmodified original `@triton.jit` kernel."""
        return self.jit_fn

    def __getitem__(self, grid: Any) -> Any:
        """Launch tuned LayPipe-Gluon artifact if available (with cached PrepackHBM), else unmodified `@triton.jit`."""
        art = self.last_artifact
        if art is not None:
            return lambda *args, **kwargs: art.kernel(*args, grid=grid, **kwargs)
        return self.jit_fn[grid]


__all__ = [
    "TritonCompiledArtifact",
    "TritonOptimizedKernel",
    "extract_graph",
    "lower_and_compile",
    "tune_triton_kernel",
]
