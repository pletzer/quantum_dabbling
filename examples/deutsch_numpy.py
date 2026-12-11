"""Deutsch's algorithm in plain numpy (no qdab dependency).

Problem: f: {0,1} -> {0,1} is either constant (f(0) == f(1)) or balanced
(f(0) != f(1)). Classically you need 2 evaluations of f to tell. With the
oracle U_f |x>|y> = |x>|y XOR f(x)> a quantum computer needs only 1 call.

Qubit ordering: |x y> = kron(|x>, |y>), so the first qubit is the most
significant bit and the basis order is |00>, |01>, |10>, |11>.
"""
import numpy as np

# --- single-qubit states and gates -----------------------------------------
ket0 = np.array([1.0, 0.0])
ket1 = np.array([0.0, 1.0])
# Hadamard gate H = 1/sqrt(2) * [[1, 1], [1, -1]]
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
# identity matrix for 2x2
I2 = np.eye(2)


def oracle(f, name):
    """4x4 permutation matrix for U_f |x>|y> = |x>|y XOR f(x)>."""
    U = np.zeros((4, 4))
    for x in (0, 1):
        for y in (0, 1):
            i = 2 * x + y                # input  |x y>
            j = 2 * x + (y ^ f(x))       # output |x, y XOR f(x)>
            U[i, j] = 1.0
    #print(f"oracle for f(x) = {name}:\n{U.round(3)}")
    return U


def deutsch(f, name,     verbose=False):
    """Run Deutsch's algorithm; return 'constant' or 'balanced'."""
    U = oracle(f, name)
    assert np.allclose(U @ U.T, np.eye(4)), "oracle must be unitary"

    psi = np.kron(ket0, ket1)              # |01>
    psi = np.kron(H, H) @ psi              # |+>|->
    psi = U @ psi                          # ONE oracle call
    psi = np.kron(H, I2) @ psi             # H on the first qubit only

    # Probability that the first qubit reads 1: amplitudes of |10> and |11>.
    p1 = abs(psi[2]) ** 2 + abs(psi[3]) ** 2
    if verbose:
        print("   final state:", psi.round(3), f"  P(first qubit = 1) = {p1:.3f}")
    return "balanced" if p1 > 0.5 else "constant"


def classical(f):
    """Classical solution: needs TWO calls to f."""
    return "constant" if f(0) == f(1) else "balanced"


functions = {
    "f(x) = 0":     lambda x: 0,
    "f(x) = 1":     lambda x: 1,
    "f(x) = x":     lambda x: x,
    "f(x) = 1 - x": lambda x: 1 - x,
}

for name, f in functions.items():
    print(f"{name:13s} classical (2 calls): {classical(f):9s}"
          f" quantum (1 call): {deutsch(f, name, verbose=True)}")
    assert classical(f) == deutsch(f, name)

# Phase kickback check: U_f |x>|-> = (-1)^f(x) |x>|->
minus = H @ ket1
for name, f in functions.items():
    U = oracle(f, name)
    for x, ket_x in ((0, ket0), (1, ket1)):
        out = U @ np.kron(ket_x, minus)
        assert np.allclose(out, (-1) ** f(x) * np.kron(ket_x, minus))
print("phase kickback verified for all four oracles")
