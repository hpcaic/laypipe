"""Shared runtime cache & version-locked PrepackHBM static weight cache (Chapter 10.1 & 10.4)."""

from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


def expand_tile_space(tile_space: dict[str, list[int]] | None) -> list[dict[str, int]]:
    """Expand a parameter grid `{key: [vals...]}` into a deterministic list of tile config dicts."""
    if not tile_space:
        return [{}]
    keys = list(tile_space.keys())
    return [dict(zip(keys, vals)) for vals in itertools.product(*(tile_space[k] for k in keys))]


@dataclass
class CachedCompiledEntry:
    """Cached winning kernel artifact + optional static weight repack functions."""

    plan_tag: str
    compiled_kernel: Any
    ir_sha256: str
    repack_fns: dict[str, Callable[[Any], Any]]
    metadata: dict[str, Any]


def tensor_version_key(tensor: Any) -> tuple[int, int, tuple[int, ...], tuple[int, ...], str]:
    """Strict version lock key for PrepackHBM: (data_ptr, _version, shape, stride, dtype).

    Any in-place mutation of a PyTorch tensor increments `_version`, and any reallocation
    changes `data_ptr`, guaranteeing zero silent stale-weight bugs.
    """
    ptr = int(tensor.data_ptr()) if hasattr(tensor, "data_ptr") else id(tensor)
    ver = int(getattr(tensor, "_version", -1))
    shape = tuple(int(s) for s in getattr(tensor, "shape", ()))
    stride = tuple(int(s) for s in tensor.stride()) if hasattr(tensor, "stride") else ()
    dtype = str(getattr(tensor, "dtype", type(tensor).__name__))
    return (ptr, ver, shape, stride, dtype)


def make_dispatch_key(
    kernel_id: str,
    arch_name: str,
    reuse_R: int | None,
    arg_specs: tuple[Any, ...],
) -> str:
    """Deterministic SHA-256 cache key for (kernel, arch, reuse_R, runtime shapes/dtypes)."""
    payload = json.dumps(
        {"kernel": kernel_id, "arch": arch_name, "R": reuse_R, "args": arg_specs},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class StaticWeightCache:
    """Version-locked cache for offline PrepackHBM repacked weight tensors."""

    def __init__(self, max_entries: int = 128) -> None:
        self._store: dict[tuple[Any, ...], Any] = {}
        self._max_entries = max_entries
        self.hits = 0
        self.misses = 0

    def get_or_repack(
        self,
        param_name: str,
        tensor: Any,
        plan_tag: str,
        repack_fn: Callable[[Any], Any],
    ) -> Any:
        key = (param_name, plan_tag, tensor_version_key(tensor))
        if key in self._store:
            self.hits += 1
            return self._store[key]
        self.misses += 1
        repacked = repack_fn(tensor)
        if len(self._store) >= self._max_entries:
            self._store.pop(next(iter(self._store)))
        self._store[key] = repacked
        return repacked

    def clear(self) -> None:
        self._store.clear()


class RuntimeKernelCache:
    """In-memory + optional disk-manifest cache for tuned winning kernels."""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        self._mem: dict[str, CachedCompiledEntry] = {}
        self.weights = StaticWeightCache()
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)

    def get(self, key: str) -> CachedCompiledEntry | None:
        return self._mem.get(key)

    def put(self, key: str, entry: CachedCompiledEntry) -> None:
        self._mem[key] = entry
        if self._cache_dir is not None:
            manifest = {
                "key": key,
                "plan_tag": entry.plan_tag,
                "ir_sha256": entry.ir_sha256,
                "metadata": entry.metadata,
            }
            (self._cache_dir / f"{key}.json").write_text(
                json.dumps(manifest, indent=2, default=str), encoding="utf-8"
            )

    def clear(self) -> None:
        self._mem.clear()
        self.weights.clear()
