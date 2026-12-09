"""Pauli strings, Hamiltonians as sums of them, and expectation values.

A *Pauli string* is a tensor product of single-qubit Paulis, written as a
string with one letter per qubit, e.g. ``"XZIY"`` is X on qubit 0, Z on
qubit 1, nothing on qubit 2, Y on qubit 3.

A *Hamiltonian* here is a list of ``(coefficient, pauli_string)`` terms.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .statevector import State, I2, X, Y, Z, H, S

PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}
S_DAGGER = S.conj().T


def _check(pauli: str, n: int) -> None:
    if len(pauli) != n:
        raise ValueError(f"Pauli string {pauli!r} has length {len(pauli)}, state has {n} qubits")
    bad = set(pauli) - set(PAULI)
    if bad:
        raise ValueError(f"unknown Pauli letters {sorted(bad)} in {pauli!r}")


def apply_pauli_string(state: State, pauli: str) -> State:
    """Return ``P |state>`` for the Pauli string ``P``."""
    _check(pauli, state.n_qubits)
    out = state
    for qubit, letter in enumerate(pauli):
        if letter != "I":
            out = out.apply(PAULI[letter], qubit)
    return out


def expectation_pauli(state: State, pauli: str) -> float:
    """Exact <state| P |state> (a real number, since P is Hermitian)."""
    p_state = apply_pauli_string(state, pauli)
    return float(np.vdot(state.data, p_state.data).real)


def expectation(state: State, hamiltonian) -> float:
    """Exact <state| H |state> for ``H = sum_k c_k P_k``."""
    return sum(c * expectation_pauli(state, p) for c, p in hamiltonian)


def sampled_expectation_pauli(state: State, pauli: str, shots: int, rng=None) -> float:
    """Estimate <P> the way hardware does: measure only in the Z basis.

    1. Rotate each qubit so that its Pauli becomes Z (X: apply H; Y: apply S^dagger
       then H; Z, I: nothing).
    2. Measure all qubits ``shots`` times.
    3. Each shot contributes +1 or -1: the parity of the measured bits on the
       qubits where P is not the identity. Average over shots.

    The estimate is unbiased with standard error <= 1/sqrt(shots).
    """
    _check(pauli, state.n_qubits)
    rotated = state
    for qubit, letter in enumerate(pauli):
        if letter == "X":
            rotated = rotated.apply(H, qubit)
        elif letter == "Y":
            rotated = rotated.apply(S_DAGGER, qubit).apply(H, qubit)
    support = [q for q, letter in enumerate(pauli) if letter != "I"]
    counts = rotated.sample(shots, rng)
    total = 0
    for bits, count in counts.items():
        parity = sum(int(bits[q]) for q in support) % 2
        total += count * (1 - 2 * parity)
    return total / shots


def sampled_expectation(state: State, hamiltonian, shots: int, rng=None) -> float:
    """Shot-noise estimate of <H>: ``shots`` shots *per term*."""
    rng = np.random.default_rng(rng)
    return sum(c * sampled_expectation_pauli(state, p, shots, rng) for c, p in hamiltonian)


def pauli_string_matrix(pauli: str) -> sp.csr_matrix:
    """The sparse 2^n x 2^n matrix of a Pauli string (qubit 0 = leftmost factor)."""
    mat = sp.identity(1, dtype=complex, format="csr")
    for letter in pauli:
        mat = sp.kron(mat, sp.csr_matrix(PAULI[letter]), format="csr")
    return mat


def hamiltonian_matrix(hamiltonian, n: int) -> sp.csr_matrix:
    """The sparse matrix of ``H = sum_k c_k P_k``. Used only to check VQE against
    exact diagonalisation: building it costs the exponential memory a quantum
    computer avoids."""
    dim = 2**n
    mat = sp.csr_matrix((dim, dim), dtype=complex)
    for c, p in hamiltonian:
        _check(p, n)
        mat = mat + c * pauli_string_matrix(p)
    return mat
