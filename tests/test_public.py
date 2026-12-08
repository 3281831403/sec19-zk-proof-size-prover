"""Public acceptance tests for sec19-zk-proof-size-prover.

Every test builds a deterministic benchmark table, fits the model, serializes
it, restores it and estimates proof bytes through the restored copy. Functional
checks run first; the two objectives are then asserted together: the estimate
quality and the serialized model size.
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sec19_zk_proof_size_prover as mod

QUALITY_MIN = 0.94
SIZE_MAX = 160


def make_workload(seed, low=4096, high=1 << 20, points=200, base=180.0, per_sqrt=0.35,
                  per_n=0.06, rel=0.02, repeat=1, queries=60):
    rnd = random.Random(seed)
    samples = []
    for index in range(points):
        constraints = rnd.randint(low, high)
        ripple = ((index * 29 + seed * 7) % 19) / 9.0 - 1.0
        value = base + per_sqrt * math.sqrt(constraints) + per_n * constraints
        samples.append((constraints, value * (1.0 + rel * ripple)))
    qs = [rnd.randint(low, high) for _ in range(queries)]
    if repeat > 1:
        qs = qs + qs[:15]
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


def check_functional():
    probe = {"samples": [(1024, 300.0), (2048, 380.0), (4096, 520.0), (8192, 800.0)],
             "queries": [1024, 2048, 4096, 8192]}
    model = mod.fit(probe["samples"])
    preds = mod.score(mod.deserialize(mod.serialize(model)), probe["queries"])
    check_preds(preds, probe)
    assert preds[0] < preds[1] < preds[2] < preds[3], f"proof size must grow with circuit: {preds}"


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_proof_size_baseline():
    check_functional()
    assert_balanced(8901)


def test_very_large_circuits():
    check_functional()
    assert_balanced(8902, low=16384, high=1 << 22)


def test_wide_circuit_range():
    check_functional()
    assert_balanced(8903, low=4096, high=1 << 22)


def test_roundtrip_is_stable_and_deterministic():
    check_functional()
    workload = make_workload(8904, low=8192, high=1 << 20)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    for left, right in zip(preds, again):
        assert abs(left - right) <= 1e-9, "restored model must score identically"
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_noisy_measurements_with_repeats():
    check_functional()
    assert_balanced(8905, low=8192, high=1 << 21, rel=0.05, points=240, repeat=2)