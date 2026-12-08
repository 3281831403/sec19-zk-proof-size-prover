"""Proof size estimator for the sec19 ZK proof-size task.

The measured proof size follows the three-part circuit law

    proof_bytes(n) = base + per_sqrt * sqrt(n) + per_n * n

where ``n`` is the constraint count: a fixed setup/overhead term, a sub-linear
term for the FFT / root-of-unity heavy work and a linear term for the
per-constraint witness and opening work.

The shipped two-coefficient model (constant + ``sqrt(n)``) could not represent
the linear term.  That term is negligible on the smallest boards but dominates
at million-constraint circuits (``per_n * n`` reaches tens of thousands of
bytes), so the old fit systematically under-estimated the large end and its
quality fell to ~0.86 (and much lower at 2^21 with noise).

This module recovers all three coefficients with non-negative least squares
(NNLS): the cost components are physical and therefore non-negative, and
enforcing that keeps the estimate from producing negative small-circuit bytes
under noise or very wide spans.  The fit is solved by exact support-face
enumeration in a column-scaled feature space
``(1, sqrt(n / N), n / N)`` with ``N = max(sampled n)`` so the Gram systems
stay well conditioned across spans from a few hundred to 2^22 constraints;
the fitted coefficients are transformed back to the canonical basis
``(1, sqrt(n), n)``.  Serialization is a small magic plus three big-endian
IEEE-754 doubles (28 bytes), well inside the 160-byte budget, and round-trips
the coefficients bit-for-bit.  Only the Python standard library is used and
``fit`` is deterministic.
"""

import math
import struct

_MAGIC = b"ZKP3"
_LEGACY_MAGIC = b"ZK1"
_TERMS = 3


def _solve(matrix, vector):
    """Solve ``matrix @ x = vector`` with Gaussian elimination + partial pivot.

    Returns ``None`` when the system is singular (callers then fall back).
    """
    size = len(vector)
    aug = [list(matrix[row]) + [float(vector[row])] for row in range(size)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(aug[row][col]))
        if abs(aug[pivot][col]) < 1e-14:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        divisor = aug[col][col]
        aug[col] = [value / divisor for value in aug[col]]
        for row in range(size):
            if row == col:
                continue
            factor = aug[row][col]
            if factor != 0.0:
                aug[row] = [
                    left - factor * right
                    for left, right in zip(aug[row], aug[col])
                ]
    return [aug[row][size] for row in range(size)]


def _scaled_features(constraints, scale):
    n = float(constraints)
    return (1.0, math.sqrt(max(0.0, n) / scale), n / scale)


def fit(samples):
    """Fit ``proof_bytes = c0 + c1*sqrt(n) + c2*n`` under non-negativity.

    Every term is a physical cost component (fixed overhead, sub-linear FFT
    work, per-constraint work), so the coefficients are non-negative.  Plain
    unconstrained least squares can trade the three correlated basis columns
    against measurement noise and return a negative coefficient (e.g. a
    negative constant) that makes small-circuit predictions negative and blows
    up the relative-error quality on the large-span / high-noise workloads.

    We therefore solve non-negative least squares (NNLS) in the column-scaled
    basis ``(1, sqrt(n/N), n/N)``.  With only three coefficients the exact
    NNLS solution is obtained by enumerating the seven non-empty coefficient
    supports: for each support we solve the ordinary least-squares system on
    those columns, keep the candidate whose active coefficients are all
    non-negative, and take the one with the smallest residual sum of squares.
    This is the active-set/face solution of the convex NNLS problem; it is
    deterministic, needs no external dependency and cannot emit a negative
    prediction for ``n >= 0``.
    """
    rows = [(float(constraints), float(proof_bytes)) for constraints, proof_bytes in samples]
    if not rows:
        return {"coefficients": [0.0, 0.0, 0.0]}

    scale = max(n for n, _ in rows)
    if not math.isfinite(scale) or scale <= 0.0:
        scale = 1.0

    design = [_scaled_features(n, scale) for n, _ in rows]
    values = [y for _, y in rows]

    def sse_of(beta):
        total = 0.0
        for features, y in zip(design, values):
            prediction = beta[0] * features[0] + beta[1] * features[1] + beta[2] * features[2]
            delta = prediction - y
            total += delta * delta
        return total

    # The all-zero coefficient vector is the feasible empty-support candidate.
    best_beta = [0.0, 0.0, 0.0]
    best_sse = sse_of(best_beta)

    for mask in range(1, 1 << _TERMS):
        active = [i for i in range(_TERMS) if (mask >> i) & 1]
        width = len(active)
        gram = [[0.0] * width for _ in range(width)]
        rhs = [0.0] * width
        for features, y in zip(design, values):
            for row, i in enumerate(active):
                fi = features[i]
                rhs[row] += fi * y
                for col, j in enumerate(active):
                    gram[row][col] += fi * features[j]
        beta_active = _solve(gram, rhs)
        if beta_active is None or not all(math.isfinite(v) for v in beta_active):
            continue
        if any(v < -1e-9 for v in beta_active):
            continue  # unconstrained optimum on this face leaves the orthant
        beta = [0.0] * _TERMS
        for row, i in enumerate(active):
            beta[i] = max(0.0, beta_active[row])
        candidate_sse = sse_of(beta)
        if candidate_sse < best_sse:
            best_sse = candidate_sse
            best_beta = beta

    b0, b1, b2 = best_beta
    # Map back to the canonical basis: b1*sqrt(n/N) = (b1/sqrt(N))*sqrt(n),
    # b2*(n/N) = (b2/N)*n; all three scale factors are positive, so the
    # non-negativity constraints carry over unchanged.
    coefficients = [b0, b1 / math.sqrt(scale), b2 / scale]
    coefficients = [float(value) if math.isfinite(value) else 0.0 for value in coefficients]
    return {"coefficients": coefficients}


def score(model, queries):
    """Return predicted proof bytes for each query constraint count."""
    c0, c1, c2 = (float(value) for value in model["coefficients"][:_TERMS])
    predictions = []
    for query in queries:
        n = float(query)
        predictions.append(float(c0 + c1 * math.sqrt(max(0.0, n)) + c2 * n))
    return predictions


def serialize(model):
    """Serialize the three canonical coefficients to compact deterministic bytes."""
    coefficients = [float(value) for value in model["coefficients"][:_TERMS]]
    return _MAGIC + struct.pack(">%dd" % _TERMS, *coefficients)


def deserialize(data):
    """Inverse of :func:`serialize`; also accepts the legacy 2-coeff ``ZK1`` format."""
    if data[: len(_MAGIC)] == _MAGIC and len(data) >= len(_MAGIC) + 8 * _TERMS:
        values = struct.unpack(">%dd" % _TERMS, data[len(_MAGIC): len(_MAGIC) + 8 * _TERMS])
        return {"coefficients": [float(value) for value in values]}
    if data[: len(_LEGACY_MAGIC)] == _LEGACY_MAGIC and len(data) >= len(_LEGACY_MAGIC) + 16:
        c0, c1 = struct.unpack(">dd", data[len(_LEGACY_MAGIC): len(_LEGACY_MAGIC) + 16])
        return {"coefficients": [float(c0), float(c1), 0.0]}
    raise ValueError("unsupported proof size model format")
