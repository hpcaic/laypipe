"""Unified 1-line `@laypipe.optimize(...)` entry point dispatching by DSL."""

from __future__ import annotations

from typing import Any, Callable

from laypipe.backends.tilelang import TileLangOptimizedKernel
from laypipe.backends.triton import TritonOptimizedKernel
from laypipe.core.ir import ArchSpec, Graph, JointPlan
from laypipe.frontends.triton import TritonGraphHandle


def _is_triton_jit(fn: Any) -> bool:
    cls_name = type(fn).__name__
    mod_name = getattr(type(fn), "__module__", "")
    return "JITFunction" in cls_name or "triton.runtime" in mod_name


def optimize(
    fn: Callable[..., Any] | None = None,
    *,
    tile_space: dict[str, list[int]] | None = None,
    static_weights: tuple[str, ...] = (),
    reuse_R: int | None = None,
    arch: ArchSpec | None = None,
    cache_dir: str | None = None,
    planner: Callable[[Graph, list[dict[str, int]], ArchSpec], list[JointPlan]] | None = None,
) -> Any:
    """Zero-boilerplate LayPipe decorator for TileLang (`@T.prim_func`) and Triton (`@triton.jit` via Gluon)."""

    def _wrap(target_fn: Callable[..., Any]) -> Any:
        if _is_triton_jit(target_fn):
            return TritonOptimizedKernel(
                target_fn,
                tile_space=tile_space,
                static_weights=static_weights,
                reuse_R=reuse_R,
                arch=arch,
                cache_dir=cache_dir,
                planner=planner,
            )
        return TileLangOptimizedKernel(
            target_fn,
            tile_space=tile_space,
            static_weights=static_weights,
            reuse_R=reuse_R,
            arch=arch,
            cache_dir=cache_dir,
            planner=planner,
        )

    return _wrap(fn) if fn is not None else _wrap


__all__ = [
    "TileLangOptimizedKernel",
    "TritonGraphHandle",
    "TritonOptimizedKernel",
    "optimize",
]
