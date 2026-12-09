import numpy as np
import pytest

import qdab as q
from qdab import State


def test_zero_and_n_qubits():
    s = State.zero(3)
    assert s.n_qubits == 3
    assert s.to_vector()[0] == 1
    assert np.isclose(s.norm(), 1)


def test_chaining_builds_bell_state():
    bell = State.zero(2).apply(q.H, 0).cnot(0, 1)
    assert np.allclose(bell.to_vector(), np.array([1, 0, 0, 1]) / np.sqrt(2))


def test_methods_return_new_states_and_do_not_mutate():
    s = State.zero(2)
    before = s.to_vector()
    t = s.apply(q.X, 0)
    assert t is not s
    assert np.array_equal(s.to_vector(), before)
    assert np.allclose(t.to_vector(), [0, 0, 1, 0])  # |10> has index 2


def test_matches_function_api():
    rng = np.random.default_rng(0)
    v = rng.normal(size=8) + 1j * rng.normal(size=8)
    v /= np.linalg.norm(v)
    s = State(v)
    got = s.apply(q.RY(0.3), 1).apply_controlled(q.RZ(0.7), 2, 0)
    want = q.apply_controlled(q.apply_gate(s.data, q.RY(0.3), 1), q.RZ(0.7), 2, 0)
    assert np.allclose(got.data, want)


def test_construct_from_vector_and_tensor():
    v = np.array([1, 0, 0, 1]) / np.sqrt(2)
    assert np.allclose(State(v).data, State(v.reshape(2, 2)).data)
    assert State(v).n_qubits == 2


def test_construct_copies_input():
    v = np.array([1.0, 0.0])
    s = State(v)
    v[0] = 5
    assert s.to_vector()[0] == 1


def test_bad_construction():
    with pytest.raises(ValueError):
        State(np.ones(3))
    with pytest.raises(ValueError):
        State(np.ones((2, 3)))


def test_to_vector_is_a_copy():
    s = State.zero(1)
    s.to_vector()[0] = 99
    assert s.to_vector()[0] == 1


def test_probabilities_and_sample():
    s = State.zero(2).apply(q.H, 0).cnot(0, 1)
    assert np.allclose(s.probabilities(), [0.5, 0, 0, 0.5])
    counts = s.sample(2000, rng=1)
    assert set(counts) == {"00", "11"}


def test_repr_shows_kets():
    r = repr(State.zero(2).apply(q.H, 0).cnot(0, 1))
    assert "|00>" in r and "|11>" in r and "|01>" not in r
