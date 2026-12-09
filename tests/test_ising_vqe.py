import numpy as np
import pytest

import qdab as q
from qdab import State


def test_tfim_term_counts():
    assert len(q.tfim_hamiltonian(5)) == 4 + 5
    assert len(q.tfim_hamiltonian(5, periodic=True)) == 5 + 5
    assert len(q.tfim_hamiltonian(2, periodic=True)) == 1 + 2  # no double bond


def test_tfim_limits():
    n = 5
    e, _ = q.exact_ground_state(q.tfim_hamiltonian(n, J=1.0, h=0.0), n)
    assert np.isclose(e, -(n - 1))
    e, _ = q.exact_ground_state(q.tfim_hamiltonian(n, J=0.0, h=0.8), n)
    assert np.isclose(e, -0.8 * n)


def test_exact_ground_state_is_eigenvector():
    n = 4
    ham = q.tfim_hamiltonian(n, 1.0, 0.6)
    e, v = q.exact_ground_state(ham, n)
    mat = q.hamiltonian_matrix(ham, n)
    assert np.allclose(mat @ v, e * v)


def test_sparse_and_dense_paths_agree():
    n = 7  # 128 > 64: uses eigsh
    ham = q.tfim_hamiltonian(n, 1.0, 1.0)
    e_sparse, _ = q.exact_ground_state(ham, n)
    e_dense = np.linalg.eigvalsh(q.hamiltonian_matrix(ham, n).toarray())[0]
    assert np.isclose(e_sparse, e_dense)


def test_ansatz_is_normalised_and_real():
    n, layers = 4, 2
    params = np.random.default_rng(0).normal(size=q.vqe.n_params(n, layers))
    psi = q.ansatz(params, n, layers)
    assert np.isclose(psi.norm(), 1)
    assert np.allclose(psi.data.imag, 0)


def test_zero_params_give_zero_state():
    psi = q.ansatz(np.zeros(8), 4, 1)
    assert np.isclose(abs(psi.to_vector()[0]), 1)


def test_variational_principle():
    n, layers = 4, 2
    ham = q.tfim_hamiltonian(n, 1.0, 1.0)
    e0, _ = q.exact_ground_state(ham, n)
    rng = np.random.default_rng(3)
    for _ in range(20):
        params = rng.uniform(-np.pi, np.pi, size=q.vqe.n_params(n, layers))
        assert q.energy(params, ham, n, layers) >= e0 - 1e-12


def test_parameter_shift_matches_finite_difference():
    n, layers = 3, 2
    ham = q.tfim_hamiltonian(n, 1.0, 0.9)
    params = np.random.default_rng(4).normal(size=q.vqe.n_params(n, layers))
    g = q.parameter_shift_gradient(params, ham, n, layers)
    eps = 1e-6
    fd = np.zeros_like(params)
    for k in range(params.size):
        d = np.zeros_like(params)
        d[k] = eps
        fd[k] = (q.energy(params + d, ham, n, layers) - q.energy(params - d, ham, n, layers)) / (2 * eps)
    assert np.allclose(g, fd, atol=1e-6)


def test_vqe_reaches_ground_energy_small_chain():
    n = 4
    ham = q.tfim_hamiltonian(n, 1.0, 1.0)
    e0, _ = q.exact_ground_state(ham, n)
    res = q.run_vqe(ham, n, layers=3, seed=0)
    assert res["energy"] >= e0 - 1e-10
    assert res["energy"] - e0 < 1e-6
    assert all(b <= a + 1e-9 for a, b in zip(res["history"], res["history"][1:]))
    assert np.isclose(q.expectation(res["state"], ham), res["energy"])


def test_more_layers_do_not_hurt_n3():
    n = 3
    ham = q.tfim_hamiltonian(n, 1.0, 1.0)
    e0, _ = q.exact_ground_state(ham, n)
    errs = [q.run_vqe(ham, n, layers=L, seed=0)["energy"] - e0 for L in (1, 2, 3)]
    assert errs[2] < 1e-6
    assert errs[0] > errs[2]
