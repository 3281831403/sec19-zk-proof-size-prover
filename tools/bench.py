"""Deterministic benchmark for sec19-zk-proof-size-prover.

Runs one benchmark workload at the chosen circuit size scale, prints the proof
size estimate quality and the model size, and compares both with the thresholds.
"""

import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sec19_zk_proof_size_prover as mod

QUALITY_MIN = 0.94
SIZE_MAX = 160

SCENES = {
    "small": {"low": 256, "high": 1024, "points": 160},
    "large": {"low": 4096, "high": 1 << 20, "points": 200},
}


def make_workload(seed, low=4096, high=1 << 20, points=200, base=180.0, per_sqrt=0.35,
                  per_n=0.06, rel=0.02, queries=60):
    rnd = random.Random(seed)
    samples = []
    for index in range(points):
        constraints = rnd.randint(low, high)
        ripple = ((index * 29 + seed * 7) % 19) / 9.0 - 1.0
        value = base + per_sqrt * math.sqrt(constraints) + per_n * constraints
        samples.append((constraints, value * (1.0 + rel * ripple)))
    qs = [rnd.randint(low, high) for _ in range(queries)]
    truth = [base + per_sqrt * math.sqrt(n) + per_n * n for n in qs]
    return {"samples": samples, "queries": qs, "truth": truth}


def quality_of(preds, truth):
    total = 0.0
    for pred, actual in zip(preds, truth):
        total += abs(float(pred) - float(actual)) / max(1e-9, abs(float(actual)))
    return max(0.0, 1.0 - total / len(truth))


def check_preds(preds, workload):
    assert len(preds) == len(workload["queries"]), "answer count must match query count"
    for value in preds:
        assert isinstance(value, float) and math.isfinite(value), "invalid proof size value"
    assert len({round(float(value), 6) for value in preds}) >= 3, "model must respond to inputs"


def run(scale, seed):
    workload = make_workload(seed, **SCENES[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    size = len(data)
    passed = quality >= QUALITY_MIN and size <= SIZE_MAX
    print("scale=%-5s quality=%.4f (min %.2f) size=%d bytes (max %d) pass=%s"
          % (scale, quality, QUALITY_MIN, size, SIZE_MAX, passed))
    return passed


def main():
    parser = argparse.ArgumentParser(description="run the deterministic benchmark")
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    results = [run(scale, args.seed) for scale in scales]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())