"""The transverse-field Ising model (TFIM) on a chain of n spins.

    H = -J sum_i Z_i Z_{i+1}  -  h sum_i X_i

* J > 0 favours neighbouring spins that agree (ferromagnet, all |0> or all |1>).
* h is a transverse field that favours each spin in |+>.
* At h = 0 the ground state is the GHZ-like cat state; at J = 0 it is a product
  of |+> states; the competition between the two is a quantum phase transition
  at h = J (infinite chain).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse.linalg as spla

from .pauli import hamiltonian_matrix


def _string(n: int, ops: dict[int, str]) -> str:
    return "".join(ops.get(q, "I") for q in range(n))


def tfim_hamiltonian(n: int, J: float = 1.0, h: float = 1.0, periodic: bool = False):
    """The TFIM as a list of ``(coefficient, pauli_string)`` terms."""
    if n < 2:
        raise ValueError("need at least 2 spins")
    terms = []
    bonds = n if (periodic and n > 2) else n - 1
    for i in range(bonds):
        terms.append((-J, _string(n, {i: "Z", (i + 1) % n: "Z"})))
    for i in range(n):
        terms.append((-h, _string(n, {i: "X"})))
    return terms


def exact_ground_state(hamiltonian, n: int):
    """Lowest eigenvalue and eigenvector by sparse diagonalisation (the reference
    answer for VQE). Returns ``(energy, vector)``."""
    mat = hamiltonian_matrix(hamiltonian, n)
    if mat.shape[0] <= 64:  # tiny: dense is simplest and most robust
        vals, vecs = np.linalg.eigh(mat.toarray())
        return float(vals[0]), vecs[:, 0]
    vals, vecs = spla.eigsh(mat, k=1, which="SA")
    return float(vals[0]), vecs[:, 0]
