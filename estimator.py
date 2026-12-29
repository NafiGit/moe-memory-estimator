#!/usr/bin/env python3
"""Estimate whether mixture-of-experts model weights fit per GPU (weights only)."""

import argparse
import math
import sys

GIB = 2 ** 30
BF16_BYTES = 2.0
PRECISIONS = {"bf16": 2.0, "fp8": 1.0, "fp4": 0.5}  # bytes per routed parameter

# MAGI-2 published figures.
DEFAULTS = {
    "total_params_b": 482.26,
    "routed_params_b": 463.86,
    "gpus": 8,
    "gpu_gib": 240.0,
    "overhead_pct": 20.0,
}


def validate(total_params_b, routed_params_b, gpus, gpu_gib, overhead_pct):
    values = (total_params_b, routed_params_b, gpus, gpu_gib, overhead_pct)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("all inputs must be finite numbers")
    if total_params_b <= 0:
        raise ValueError("total params must be greater than 0")
    if routed_params_b < 0 or routed_params_b > total_params_b:
        raise ValueError("routed params must be between 0 and total params")
    if gpus < 1 or gpus != int(gpus):
        raise ValueError("gpus must be a whole number, at least 1")
    if gpu_gib <= 0:
        raise ValueError("GPU GiB must be greater than 0")
    if overhead_pct < 0:
        raise ValueError("overhead percent cannot be negative")


def estimate(total_params_b, routed_params_b, gpus, gpu_gib, overhead_pct):
    """Return one result dict per routed precision."""
    validate(total_params_b, routed_params_b, gpus, gpu_gib, overhead_pct)
    fixed_b = total_params_b - routed_params_b  # non-routed, always BF16
    results = {}
    for name, routed_bytes in PRECISIONS.items():
        total_bytes = (fixed_b * BF16_BYTES + routed_params_b * routed_bytes) * 1e9
        total_gib = total_bytes / GIB
        per_gpu = total_gib / gpus
        required = per_gpu * (1 + overhead_pct / 100)
        results[name] = {
            "total_gib": total_gib,
            "per_gpu_gib": per_gpu,
            "required_gib": required,
            "fits": required <= gpu_gib,
        }
    return results


def format_table(results):
    lines = [f"{'routed':<8}{'total GiB':>12}{'per-GPU GiB':>14}{'required GiB':>15}  result"]
    for name, r in results.items():
        lines.append(
            f"{name:<8}{r['total_gib']:>12.2f}{r['per_gpu_gib']:>14.2f}"
            f"{r['required_gib']:>15.2f}  {'FIT' if r['fits'] else 'NO FIT'}"
        )
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--total-b", type=float, default=DEFAULTS["total_params_b"],
                   help="total parameters, billions (default: %(default)s)")
    p.add_argument("--routed-b", type=float, default=DEFAULTS["routed_params_b"],
                   help="routed (expert) parameters, billions (default: %(default)s)")
    p.add_argument("--gpus", type=int, default=DEFAULTS["gpus"],
                   help="number of GPUs (default: %(default)s)")
    p.add_argument("--gpu-gib", type=float, default=DEFAULTS["gpu_gib"],
                   help="memory per GPU, GiB (default: %(default)s)")
    p.add_argument("--overhead-pct", type=float, default=DEFAULTS["overhead_pct"],
                   help="headroom added to per-GPU weights, percent (default: %(default)s)")
    a = p.parse_args(argv)
    try:
        results = estimate(a.total_b, a.routed_b, a.gpus, a.gpu_gib, a.overhead_pct)
    except ValueError as e:
        p.error(str(e))
    print(f"total {a.total_b}B, routed {a.routed_b}B, {a.gpus} GPUs x {a.gpu_gib} GiB, "
          f"overhead {a.overhead_pct}%")
    print(format_table(results))
    print("Weights only: excludes activations, KV/latent state and fragmentation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
