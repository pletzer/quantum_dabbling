import numpy as np
import pytest

import qdab as q
from qdab import State
from qdab.pauli import pauli_string_matrix


def random_state(n, seed):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return State(v / np.linalg.norm(v))


def bell():
    return State.zero(2).apply(q.H, 0).cnot(0, 1)


def test_single_qubit_expectations():
    zero = State.zero(1)
    plus = zero.apply(q.H, 0)
    one = zero.apply(q.X, 0)
    assert np.isclose(q.expectation_pauli(zero, "Z"), 1)
    assert np.isclose(q.expectation_pauli(one, "Z"), -1)
    assert np.isclose(q.expectation_pauli(plus, "X"), 1)
    assert np.isclose(q.expectation_pauli(plus, "Z"), 0)
    plus_i = zero.apply(q.H, 0).apply(q.S, 0)
    assert np.isclose(q.expectation_pauli(plus_i, "Y"), 1)


def test_bell_correlators():
    b = bell()
    assert np.isclose(q.expectation_pauli(b, "ZZ"), 1)
    assert np.isclose(q.expectation_pauli(b, "XX"), 1)
    assert np.isclose(q.expectation_pauli(b, "YY"), -1)
    assert np.isclose(q.expectation_pauli(b, "ZI"), 0)
    assert np.isclose(q.expectation_pauli(b, "IX"), 0)


@pytest.mark.parametrize("pauli", ["XZI", "IYY", "ZZZ", "XIX", "III"])
def test_apply_matches_dense_matrix(pauli):
    s = random_state(3, 0)
    got = q.apply_pauli_string(s, pauli).to_vector()
    want = pauli_string_matrix(pauli) @ s.to_vector()
    assert np.allclose(got, want)


def test_hamiltonian_matrix_hermitian_and_expectation():
    n = 4
    ham = q.tfim_hamiltonian(n, J=0.7, h=1.3)
    mat = q.hamiltonian_matrix(ham, n)
    assert abs(mat - mat.getH()).max() < 1e-12
    s = random_state(n, 1)
    v = s.to_vector()
    assert np.isclose(q.expectation(s, ham), np.vdot(v, mat @ v).real)


@pytest.mark.parametrize("pauli", ["ZZI", "XII", "IYI", "XYZ", "YYX"])
def test_sampled_expectation_matches_exact(pauli):
    s = random_state(3, 2)
    shots = 200_000
    est = q.sampled_expectation_pauli(s, pauli, shots, rng=5)
    exact = q.expectation_pauli(s, pauli)
    assert abs(est - exact) < 5 / np.sqrt(shots)


def test_sampled_yy_on_bell_is_deterministic():
    assert q.sampled_expectation_pauli(bell(), "YY", 100, rng=0) == -1


def test_bad_pauli_strings():
    s = State.zero(2)
    with pytest.raises(ValueError):
        q.expectation_pauli(s, "Z")
    with pytest.raises(ValueError):
        q.expectation_pauli(s, "ZA")
