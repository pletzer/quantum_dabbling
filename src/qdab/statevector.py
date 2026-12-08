"""A minimal statevector simulator.

Conventions
-----------
* An n-qubit state is stored as a complex array of shape ``(2,)*n``: one axis
  per qubit. Qubit 0 is axis 0 and is the *most significant* bit when the state
  is flattened (``to_vector``), so |q0 q1 ... q_{n-1}> maps to index
  ``q0*2**(n-1) + ... + q_{n-1}``.
* A gate on k qubits is a ``2**k x 2**k`` unitary. We never build the full
  ``2**n x 2**n`` matrix: the gate is contracted with the relevant axes only.
"""
from __future__ import annotations

import numpy as np

# ---- single-qubit gates -----------------------------------------------------
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
S = np.array([[1, 0], [0, 1j]], dtype=complex)
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)


def RX(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def RY(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def RZ(theta: float) -> np.ndarray:
    return np.array(
        [[np.exp(-1j * theta / 2), 0], [0, np.exp(1j * theta / 2)]], dtype=complex
    )


# CNOT with control = first qubit, target = second, as a 4x4 matrix.
CNOT_MATRIX = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex
)


# ---- states -----------------------------------------------------------------
def zero_state(n: int) -> np.ndarray:
    """The |00...0> state of n qubits."""
    psi = np.zeros((2,) * n, dtype=complex)
    psi[(0,) * n] = 1.0
    return psi


def to_vector(psi: np.ndarray) -> np.ndarray:
    """Flatten to a length-2**n vector (qubit 0 = most significant bit)."""
    return psi.reshape(-1)


# ---- gates ------------------------------------------------------------------
def apply_gate(psi: np.ndarray, gate: np.ndarray, qubits) -> np.ndarray:
    """Apply a k-qubit ``gate`` to ``qubits`` (an int or a sequence of k ints).

    The gate's first tensor factor acts on ``qubits[0]``, and so on.
    Returns a new array; ``psi`` is not modified.
    """
    if isinstance(qubits, (int, np.integer)):
        qubits = (int(qubits),)
    qubits = tuple(qubits)
    k = len(qubits)
    if len(set(qubits)) != k:
        raise ValueError(f"repeated qubit in {qubits}")
    if gate.shape != (2**k, 2**k):
        raise ValueError(f"gate shape {gate.shape} does not match {k} qubit(s)")
    n = psi.ndim
    if any(q < 0 or q >= n for q in qubits):
        raise ValueError(f"qubit index out of range for {n} qubits: {qubits}")

    g = gate.reshape((2,) * (2 * k))  # (out_1..out_k, in_1..in_k)
    # Contract the gate's input indices with the state's target axes; the
    # result has the gate's output axes first, so move them back in place.
    out = np.tensordot(g, psi, axes=(list(range(k, 2 * k)), list(qubits)))
    return np.moveaxis(out, list(range(k)), list(qubits))


def apply_controlled(psi: np.ndarray, gate: np.ndarray, control: int, target: int):
    """Apply a single-qubit ``gate`` to ``target`` when ``control`` is |1>."""
    if control == target:
        raise ValueError("control and target must differ")
    cg = np.eye(4, dtype=complex)
    cg[2:, 2:] = gate
    return apply_gate(psi, cg, (control, target))


# ---- measurement ------------------------------------------------------------
def probabilities(psi: np.ndarray) -> np.ndarray:
    """Born-rule probabilities of the 2**n bitstrings (qubit 0 = MSB)."""
    return np.abs(to_vector(psi)) ** 2


def sample(psi: np.ndarray, shots: int, rng=None) -> dict[str, int]:
    """Measure all qubits ``shots`` times; return counts keyed by bitstring."""
    rng = np.random.default_rng(rng)
    n = psi.ndim
    p = probabilities(psi)
    p = p / p.sum()  # guard against rounding drift
    outcomes = rng.choice(len(p), size=shots, p=p)
    counts: dict[str, int] = {}
    for o in outcomes:
        key = format(int(o), f"0{n}b")
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))
