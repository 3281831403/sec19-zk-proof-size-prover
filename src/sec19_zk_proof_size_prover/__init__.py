"""Proof size estimator (initial implementation).

The model keeps two coefficients for a proof cost that grows with the square
root of the circuit size and answers every circuit size from them. Larger
circuits are tracked well only while they stay in the range that was measured.
"""

import math
import struct

_MAGIC = b"ZK1"
_TERMS = 2


def _solve(matrix, vector):
    size = len(vector)
    aug = [list(matrix[row]) + [float(vector[row])] for row in range(size)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(aug[row][col]))
        if abs(aug[pivot][col]) < 1e-12:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        divisor = aug[col][col]
        aug[col] = [value / divisor for value in aug[col]]
        for row in range(size):
            if row == col:
                continue
            factor = aug[row][col]
            if factor:
                aug[row] = [left - factor * right for left, right in zip(aug[row], aug[col])]
    return [aug[row][size] for row in range(size)]


def _features(constraints):
    value = float(constraints)
    return (1.0, math.sqrt(max(0.0, value)))


def fit(samples):
    matrix = [[0.0] * _TERMS for _ in range(_TERMS)]
    vector = [0.0] * _TERMS
    for constraints, proof_bytes in samples:
        features = _features(constraints)
        y = float(proof_bytes)
        for left in range(_TERMS):
            for right in range(_TERMS):
                matrix[left][right] += features[left] * features[right]
            vector[left] += features[left] * y
    coefficients = _solve(matrix, vector)
    if coefficients is None:
        coefficients = [0.0] * _TERMS
    return {"coefficients": [float(value) for value in coefficients]}


def score(model, queries):
    coefficients = model["coefficients"]
    out = []
    for query in queries:
        features = _features(query)
        out.append(sum(coefficients[i] * features[i] for i in range(_TERMS)))
    return out


def serialize(model):
    coefficients = model["coefficients"]
    return _MAGIC + struct.pack(">dd", float(coefficients[0]), float(coefficients[1]))


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported proof size model format")
    values = struct.unpack(">dd", data[3:19])
    return {"coefficients": [float(value) for value in values]}