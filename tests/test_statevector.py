import numpy as np
import pytest

import qdab as q


def full_matrix(gate, qubits, n):
    """Reference: build the dense 2**n x 2**n operator by Kronecker products."""
    qubits = list(qubits)
    k = len(qubits)
    dim = 2**n
    U = np.zeros((dim, dim), dtype=complex)
    for col in range(dim):
        bits = [(col >> (n - 1 - i)) & 1 for i in range(n)]
        sub_in = int("".join(str(bits[j]) for j in qubits), 2)
        for sub_out in range(2**k):
            amp = gate[sub_out, sub_in]
            if amp == 0:
                continue
            new = bits.copy()
            out_bits = format(sub_out, f"0{k}b")
            for j, b in zip(qubits, out_bits):
                new[j] = int(b)
            row = int("".join(map(str, new)), 2)
            U[row, col] += amp
    return U


def random_state(n, rng):
    v = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    v /= np.linalg.norm(v)
    return v.reshape((2,) * n)


def random_unitary(d, rng):
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    u, _ = np.linalg.qr(a)
    return u


def test_zero_state():
    psi = q.zero_state(3)
    assert q.to_vector(psi)[0] == 1 and np.isclose(np.linalg.norm(psi), 1)


def test_hadamard_superposition():
    psi = q.apply_gate(q.zero_state(1), q.H, 0)
    assert np.allclose(q.probabilities(psi), [0.5, 0.5])


def test_bell_state():
    psi = q.apply_gate(q.zero_state(2), q.H, 0)
    psi = q.apply_gate(psi, q.CNOT_MATRIX, (0, 1))
    assert np.allclose(q.to_vector(psi), np.array([1, 0, 0, 1]) / np.sqrt(2))


def test_controlled_matches_cnot():
    rng = np.random.default_rng(0)
    psi = random_state(3, rng)
    a = q.apply_controlled(psi, q.X, 2, 0)
    b = q.apply_gate(psi, q.CNOT_MATRIX, (2, 0))
    assert np.allclose(a, b)


@pytest.mark.parametrize("n,qubits", [(3, (1,)), (4, (2, 0)), (5, (4, 1)), (4, (0, 1, 3))])
def test_matches_dense_reference(n, qubits):
    rng = np.random.default_rng(1)
    psi = random_state(n, rng)
    g = random_unitary(2 ** len(qubits), rng)
    got = q.to_vector(q.apply_gate(psi, g, qubits))
    want = full_matrix(g, qubits, n) @ q.to_vector(psi)
    assert np.allclose(got, want)


def test_unitarity_preserves_norm():
    rng = np.random.default_rng(2)
    psi = random_state(4, rng)
    for _ in range(10):
        psi = q.apply_gate(psi, random_unitary(4, rng), tuple(rng.choice(4, 2, replace=False)))
    assert np.isclose(np.linalg.norm(psi), 1)


def test_rotations_identities():
    assert np.allclose(q.RX(np.pi), -1j * q.X)
    assert np.allclose(q.RY(np.pi), -1j * q.Y)
    assert np.allclose(q.RZ(np.pi), -1j * q.Z)
    assert np.allclose(q.H @ q.Z @ q.H, q.X)


def test_input_not_mutated():
    psi = q.zero_state(2)
    before = psi.copy()
    q.apply_gate(psi, q.X, 0)
    assert np.array_equal(psi, before)


def test_bad_arguments():
    psi = q.zero_state(2)
    with pytest.raises(ValueError):
        q.apply_gate(psi, q.CNOT_MATRIX, (0, 0))
    with pytest.raises(ValueError):
        q.apply_gate(psi, q.X, 5)
    with pytest.raises(ValueError):
        q.apply_gate(psi, q.CNOT_MATRIX, 0)


def test_sampling_bell():
    psi = q.apply_gate(q.zero_state(2), q.H, 0)
    psi = q.apply_gate(psi, q.CNOT_MATRIX, (0, 1))
    counts = q.sample(psi, 4000, rng=3)
    assert set(counts) == {"00", "11"}
    assert abs(counts["00"] / 4000 - 0.5) < 0.05
