"""Unified fair best-vs-best suite manifest and policy gate (TileLang + Triton/Gluon).

Why this file is a manifest/gate instead of a list of runnable speedup cases
----------------------------------------------------------------------------
The full screening round (see ``layout_test/scripts/build_candidate_index.py`` and
``layout_test/results/layout_candidate_index.json``) found **no new, non-overlapping,
cross-config-fair best-vs-best CUDA-Graph case with speedup >= 1.1x**.

The five previously known TileLang speedup cases (Marlin decode/prefill/128,
FP8 dual-out, Gated GEMM) already overlap the existing benchmarks
(``bench_layout_only.py``, ``bench_joint_ablation.py``,
``bench_triton_gluon_2x2.py``) and were reverted from this PR.  Other apparent
wins fail at least one fairness requirement:

* ``test_convert`` (4096^2 / 8192^2): single-config wins are 1.2867x / 1.1559x,
  but over ALL tested configurations the fair best-vs-best ratios are only
  0.9914x / 0.9968x (native and laypipe both choose ``bn64_bk128``).
* ``matmul_decorator`` (4096^3): best over five configs is 1.0798x.
* ``mha_bwd_b1h8s1024d64``: the 1.1743x kernel-only single-config number is
  superseded by a full ``(block, stages, plans)`` scan plus end-to-end
  preprocess/bwd/postprocess retest (bwd kernel max 1.0290x, preprocess 0.9894x,
  postprocess fails in both native and laypipe).
* varlen attention, backward preprocess, and Triton/Gluon external cases are all
  < 1.1x (or failed lowering / correctness).
* ``mla_decode_b1h128kv8192d512`` event search 1.111x is superseded by CUDA-Graph
  retest where every plan fails lowering.
* SM100 backward preprocess cases fail correctness in BOTH native and laypipe
  (``max_err=0.0869``), so they are not valid candidates.

This script therefore acts as the single policy gate for the suite:

1. It reads ``best_vs_best_screening.json``, a verbatim snapshot of every
   CUDA-Graph record from the candidate index (no hand-written timings).
2. It re-applies the strict eligibility predicate independently of the stored
   ``verdict`` labels.
3. It reports the currently eligible independent cases (currently none) and the
   disclosed negative / fairness counterexamples.

Fairness rules enforced for every eligible case
-----------------------------------------------
* ``timing == "cuda_graph"`` on synchronized kernel-only CUDA Graph replay.
* Correctness checked and passed (``verified is True``, no ``error``).
* Same deterministic inputs and same semantics for native and laypipe.
* Both sides independently select their best layout plan over all tested plans.
* **Cross-config fairness**: ``multi_config_best_vs_best`` is true and
  ``cross_config_summary`` picks native's best over ALL tested configs and
  laypipe's best over ALL tested configs; that cross-config ratio must be >= 1.1x.
  A single-configuration win cannot be promoted to an eligible case.
* Full speedup >= 1.1x.
* Not superseded by a later retest.
* Not one of the old five cases and not overlapping an existing benchmark.

Usage
-----
::

    python benchmarks/bench_best_vs_best_suite.py
    python benchmarks/bench_best_vs_best_suite.py --json
    python benchmarks/bench_best_vs_best_suite.py --backend triton
    python benchmarks/bench_best_vs_best_suite.py --show-all
    python benchmarks/bench_best_vs_best_suite.py --require-eligible
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

MIN_SPEEDUP = 1.1

# Reverted old workbook cases: already covered by existing benchmarks, so they
# must never be re-added to this independent suite.
OLD_FIVE_CASES: Set[str] = {
    "tl_marlin_w8a16_decode",
    "tl_marlin_w8a16_prefill",
    "tl_marlin_w8a16_128",
    "tl_fp8_dual_out",
    "tl_gated_gemm",
}

DEFAULT_MANIFEST = Path(__file__).with_name("best_vs_best_screening.json")


def load_manifest(path: Path = DEFAULT_MANIFEST) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def eligibility_failures(rec: Dict[str, Any]) -> List[str]:
    """Return every fairness/eligibility rule violated by a CUDA-Graph record."""
    failures: List[str] = []

    if rec.get("timing") != "cuda_graph":
        failures.append(f"timing={rec.get('timing')!r} != 'cuda_graph'")
    if rec.get("verified") is not True:
        failures.append("not correctness-verified")
    if rec.get("measured") is not True:
        failures.append("not measured")
    if rec.get("error"):
        failures.append(f"error={rec.get('error')}")
    if rec.get("failure_reason"):
        failures.append(f"failure_reason={rec.get('failure_reason')}")
    if rec.get("superseded_by"):
        failures.append(f"superseded_by={rec.get('superseded_by')}")

    speedup = rec.get("speedup")
    if speedup is None:
        failures.append("speedup is None")
    elif speedup < MIN_SPEEDUP:
        failures.append(f"speedup {speedup:.4f}x < {MIN_SPEEDUP}x")

    overlap = rec.get("overlap_existing_benchmarks") or []
    if overlap:
        failures.append(f"overlaps existing benchmarks: {overlap}")
    if rec.get("in_old_5_case_workbook") is True or rec.get("name") in OLD_FIVE_CASES:
        failures.append("old five-case workbook entry (reverted / overlapping)")

    # A single-config result is NOT a fair best-vs-best suite candidate.
    if rec.get("multi_config_best_vs_best") is not True:
        failures.append("not a multi-config cross-config best-vs-best result")
    cross = rec.get("cross_config_summary") or {}
    cross_speedup = cross.get("speedup")
    if cross.get("n_configs") is None or int(cross.get("n_configs", 0)) < 2:
        failures.append("cross_config_summary lacks >=2 configs")
    if cross_speedup is None:
        failures.append("cross-config speedup missing")
    elif cross_speedup < MIN_SPEEDUP:
        failures.append(f"cross-config speedup {cross_speedup:.4f}x < {MIN_SPEEDUP}x")
    if rec.get("fairness_status") == "cross_config_below_1.1":
        failures.append("explicitly marked cross_config_below_1.1")

    return failures


def is_eligible(rec: Dict[str, Any]) -> bool:
    return not eligibility_failures(rec)


def _filter_backend(records: Iterable[Dict[str, Any]], backend: str) -> List[Dict[str, Any]]:
    if backend == "any":
        return list(records)
    return [r for r in records if r.get("backend") == backend]


def build_report(manifest: Dict[str, Any]) -> Dict[str, Any]:
    records = manifest.get("records", [])
    recomputed = [r for r in records if is_eligible(r)]

    # Cross-check the snapshot's declared eligible list against the predicate.
    declared = manifest.get("eligible_cases", [])
    declared_ids = [c.get("id") if isinstance(c, dict) else c for c in declared]
    recomputed_ids = [r.get("id") for r in recomputed]

    violations: List[str] = []
    if sorted(declared_ids) != sorted(recomputed_ids):
        violations.append(
            "manifest.eligible_cases does not match recomputed eligibility: "
            f"declared={declared_ids} recomputed={recomputed_ids}"
        )
    for rec in recomputed:
        if rec.get("name") in OLD_FIVE_CASES:
            violations.append(f"old five case became eligible: {rec.get('name')}")

    by_verdict: Dict[str, int] = {}
    by_backend: Dict[str, int] = {}
    for rec in records:
        verdict = str(rec.get("verdict", "unknown"))
        by_verdict[verdict] = by_verdict.get(verdict, 0) + 1
        backend = str(rec.get("backend", "unknown"))
        by_backend[backend] = by_backend.get(backend, 0) + 1

    disclosed_examples: List[Dict[str, Any]] = []
    for rec in records:
        name = rec.get("name")
        if name in OLD_FIVE_CASES:
            continue
        if rec.get("verdict") in ("excluded_cross_config<1.1", "superseded_by_cuda_graph"):
            disclosed_examples.append(
                {
                    "backend": rec.get("backend"),
                    "name": name,
                    "op": rec.get("op"),
                    "source": rec.get("source"),
                    "single_config_speedup": rec.get("speedup"),
                    "verdict": rec.get("verdict"),
                    "cross_config_summary": rec.get("cross_config_summary"),
                    "superseded_note": rec.get("superseded_note"),
                }
            )

    return {
        "manifest": manifest.get("title"),
        "source_index": manifest.get("source_index"),
        "criteria": manifest.get("criteria"),
        "total_cuda_graph_records": len(records),
        "by_backend": by_backend,
        "by_verdict": by_verdict,
        "eligible_ids": recomputed_ids,
        "eligible_count": len(recomputed),
        "manifest_consistent": not violations,
        "violations": violations,
        "disclosed_examples": disclosed_examples,
        "old_five_overlap_records": sorted(
            r.get("name") for r in records if r.get("name") in OLD_FIVE_CASES
        ),
    }


def _print_table(records: Iterable[Dict[str, Any]], limit: Optional[int] = None) -> None:
    rows = list(records)
    if limit is not None:
        rows = rows[:limit]
    header = (
        f"{'backend':9s} {'verdict':26s} {'sp':>7s} {'xcfg':>7s} "
        f"{'overlap':7s} name / op"
    )
    print(header)
    print("-" * min(len(header) + 48, 140))
    for rec in rows:
        sp = rec.get("speedup")
        xcfg = (rec.get("cross_config_summary") or {}).get("speedup")
        overlap = bool(rec.get("overlap_existing_benchmarks")) or bool(
            rec.get("in_old_5_case_workbook")
        )
        sp_s = f"{sp:.4f}" if isinstance(sp, (int, float)) else "-"
        xcfg_s = f"{xcfg:.4f}" if isinstance(xcfg, (int, float)) else "-"
        label = rec.get("name") or ""
        op = rec.get("op")
        if op and op != label:
            label = f"{label} :: {op}"
        print(
            f"{str(rec.get('backend')):9s} {str(rec.get('verdict')):26s} "
            f"{sp_s:>7s} {xcfg_s:>7s} {('yes' if overlap else 'no'):7s} {label}"
        )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate and report the unified fair best-vs-best suite manifest. "
            "Currently there are zero eligible new independent cases; see --show-all."
        )
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--backend", choices=("any", "tilelang", "triton"), default="any")
    parser.add_argument("--json", action="store_true", help="emit JSON report")
    parser.add_argument("--show-all", action="store_true", help="print every CUDA-Graph record")
    parser.add_argument("--top", type=int, default=20, help="rows in default table (0 = all)")
    parser.add_argument(
        "--require-eligible",
        action="store_true",
        help="exit non-zero when no eligible case exists (for tracking future progress)",
    )
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    report = build_report(manifest)
    records = _filter_backend(manifest.get("records", []), args.backend)

    if args.json:
        report = dict(report)
        report["displayed_backend"] = args.backend
        report["displayed_records"] = len(records)
        report["displayed_eligible_ids"] = [
            r.get("id") for r in records if is_eligible(r)
        ]
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print("LayPipe unified best-vs-best suite (TileLang + Triton/Gluon)")
        print(f"manifest: {args.manifest}")
        print(f"source:   {report['source_index']}")
        print("criteria: CUDA Graph | correctness verified | multi-config cross-config")
        print(f"          best-vs-best >= {MIN_SPEEDUP}x | not superseded | no benchmark overlap")
        print()
        print(f"CUDA-Graph records: {report['total_cuda_graph_records']} {report['by_backend']}")
        print(f"verdicts: {report['by_verdict']}")
        print(f"eligible independent cases: {report['eligible_count']}")
        if report["eligible_ids"]:
            for cid in report["eligible_ids"]:
                print(f"  ELIGIBLE: {cid}")
        else:
            print("  (none: all apparent >=1.1x results are overlapping old cases or")
            print("   fail cross-config fairness / superseding / correctness checks)")
        print(f"manifest consistent: {report['manifest_consistent']}")
        for v in report["violations"]:
            print(f"  VIOLATION: {v}")
        if report["old_five_overlap_records"]:
            print(
                "old five-case workbook entries (overlap existing benchmarks, excluded): "
                + ", ".join(report["old_five_overlap_records"])
            )
        print()
        print("Disclosed negative / fairness counterexamples (showing single >= 1.1x or superseded):")
        for ex in report["disclosed_examples"]:
            sp = ex.get("single_config_speedup")
            if not (ex["verdict"] == "superseded_by_cuda_graph" or (
                isinstance(sp, (int, float)) and sp >= MIN_SPEEDUP
            )):
                continue
            sp = ex.get("single_config_speedup")
            sp_s = f"{sp:.4f}x" if isinstance(sp, (int, float)) else "n/a"
            xcfg = (ex.get("cross_config_summary") or {}).get("speedup")
            xcfg_s = f"{xcfg:.4f}x" if isinstance(xcfg, (int, float)) else "n/a"
            print(
                f"  - [{ex['backend']}] {ex['name']}: single={sp_s}, "
                f"cross-config={xcfg_s}, verdict={ex['verdict']}"
            )
            if ex.get("superseded_note"):
                print(f"      note: {ex['superseded_note']}")
        print()
        if args.show_all or args.top:
            rows = records
            if not args.show_all and args.top > 0:
                rows = sorted(
                    records,
                    key=lambda r: (
                        r.get("speedup") is None,
                        -(r.get("speedup") or -1.0),
                        r.get("name") or "",
                    ),
                )[: args.top]
            print(f"CUDA-Graph records (backend={args.backend}):")
            _print_table(rows)

    if not report["manifest_consistent"]:
        return 1
    if args.require_eligible and report["eligible_count"] == 0:
        print("ERROR: no eligible independent best-vs-best case exists.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
