"""Triton/Gluon Backend for LayPipe (Zero Triton C++ Changes, 100% Bypassing Native `make_ttgir`)."""

from laypipe.backends.triton.driver import (
    TritonCompiledArtifact,
    TritonOptimizedKernel,
    extract_graph,
    lower_and_compile,
    tune_triton_kernel,
)
from laypipe.backends.triton.lower import (
    GluonDescSpec,
    GluonLoweringResult,
    GluonLoweringUnsupported,
    lower_triton_to_gluon,
)
from laypipe.backends.triton.repack import (
    build_f2_axis_perm_gluon_expr,
    build_f2_shared_linear_bases,
    build_w8a16_128b_shared_linear_bases,
    make_f2_2d_repacker,
    make_f2_axis_repacker,
    make_transpose_repacker,
    make_w8a16_128b_repacker,
)

__all__ = [
    "GluonDescSpec",
    "GluonLoweringResult",
    "GluonLoweringUnsupported",
    "TritonCompiledArtifact",
    "TritonOptimizedKernel",
    "build_f2_axis_perm_gluon_expr",
    "build_f2_shared_linear_bases",
    "build_w8a16_128b_shared_linear_bases",
    "extract_graph",
    "lower_and_compile",
    "lower_triton_to_gluon",
    "make_f2_2d_repacker",
    "make_f2_axis_repacker",
    "make_transpose_repacker",
    "make_w8a16_128b_repacker",
    "tune_triton_kernel",
]
