"""A variational quantum eigensolver (VQE) on top of the statevector simulator.

Idea: the ground state minimises E(psi) = <psi|H|psi> over all states. Instead of
all states, search a family psi(theta) built from a short circuit with tunable
rotation angles theta, and minimise E(theta) with a classical optimiser.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .statevector import State, RY
from .pauli import expectation


def n_params(n: int, layers: int) -> int:
    return (layers + 1) * n


def ansatz(params, n: int, layers: int) -> State:
    """Hardware-efficient ansatz: ``layers`` times [RY on every qubit, then a CNOT
    ladder 0->1->...->n-1], and a final RY on every qubit.

    All gates are real, so the state has real amplitudes: enough for the TFIM,
    whose ground state is real.
    """
    p = np.asarray(params, dtype=float).reshape(layers + 1, n)
    psi = State.zero(n)
    for layer in range(layers):
        for q in range(n):
            psi = psi.apply(RY(p[layer, q]), q)
        for q in range(n - 1):
            psi = psi.cnot(q, q + 1)
    for q in range(n):
        psi = psi.apply(RY(p[layers, q]), q)
    return psi


def energy(params, hamiltonian, n: int, layers: int) -> float:
    """E(theta) = <psi(theta)| H |psi(theta)> (exact, no shot noise)."""
    return expectation(ansatz(params, n, layers), hamiltonian)


def parameter_shift_gradient(params, hamiltonian, n: int, layers: int) -> np.ndarray:
    """Exact gradient of E from circuit evaluations only.

    For a gate exp(-i theta P / 2) with P a Pauli (RY, RX, RZ), the parameter-shift
    rule says  dE/dtheta = [E(theta + pi/2) - E(theta - pi/2)] / 2.
    It needs 2 energy evaluations per parameter, and works on hardware, where
    back-propagation through the state is impossible.
    """
    params = np.asarray(params, dtype=float)
    grad = np.zeros_like(params)
    for k in range(params.size):
        shifted = params.copy()
        shifted[k] = params[k] + np.pi / 2
        e_plus = energy(shifted, hamiltonian, n, layers)
        shifted[k] = params[k] - np.pi / 2
        e_minus = energy(shifted, hamiltonian, n, layers)
        grad[k] = 0.5 * (e_plus - e_minus)
    return grad


def run_vqe(hamiltonian, n: int, layers: int, seed=0, maxiter: int = 500, scale: float = 0.1):
    """Minimise E(theta) from small random angles with BFGS and exact
    parameter-shift gradients.

    Returns a dict with ``energy``, ``params``, ``state``, ``history`` (energy
    after each iteration) and ``n_evals`` (energy evaluations, a proxy for the
    cost on real hardware).
    """
    rng = np.random.default_rng(seed)
    x0 = scale * rng.normal(size=n_params(n, layers))
    history = [energy(x0, hamiltonian, n, layers)]
    n_evals = [1]

    def f(x):
        n_evals[0] += 1
        return energy(x, hamiltonian, n, layers)

    def jac(x):
        n_evals[0] += 2 * x.size
        return parameter_shift_gradient(x, hamiltonian, n, layers)

    def callback(xk):
        history.append(energy(xk, hamiltonian, n, layers))

    res = minimize(f, x0, jac=jac, method="BFGS", callback=callback, options={"maxiter": maxiter})
    return {
        "energy": float(res.fun),
        "params": res.x,
        "state": ansatz(res.x, n, layers),
        "history": history,
        "n_evals": n_evals[0],
    }
