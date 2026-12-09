"""Lesson 2 companion: the classical and the quantum Ising chain, side by side.

    python examples/02b_classical_vs_quantum.py            # n = 4, J = h = 1
    python examples/02b_classical_vs_quantum.py -n 6 --h 0.5

Classical Ising: a configuration of n bits has an energy -J * sum s_i s_{i+1}.
Quantum Ising:   add the transverse field -h * sum X_i, which makes H a full
                 2^n x 2^n matrix whose ground state is a superposition.
"""
import argparse
import itertools

import numpy as np
from scipy.optimize import minimize

import qdab as q

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("-n", type=int, default=4, help="number of spins (default 4)")
parser.add_argument("--J", type=float, default=1.0)
parser.add_argument("--h", type=float, default=1.0)
args = parser.parse_args()
n, J, h = args.n, args.J, args.h

ham = q.tfim_hamiltonian(n, J, h)
M = q.hamiltonian_matrix(ham, n).toarray().real
configs = list(itertools.product([0, 1], repeat=n))      # bit 0 <-> spin +1, bit 1 <-> spin -1


def classical_energy(bits):
    s = [1 - 2 * b for b in bits]
    return -J * sum(s[i] * s[i + 1] for i in range(n - 1))


# ---- 1. classical Ising: a list of 2^n numbers --------------------------------
energies = np.array([classical_energy(b) for b in configs])
best = energies.min()
print(f"n = {n}, J = {J}, h = {h}\n")
print("CLASSICAL ISING (h plays no role): one energy per configuration")
print(f"  {len(configs)} configurations; lowest energy {best:g}, reached by",
      ["".join(map(str, b)) for b, e in zip(configs, energies) if np.isclose(e, best)])

# ---- 2. the quantum H: the classical list sits on the diagonal ----------------
off = M - np.diag(np.diag(M))
H_zz = q.hamiltonian_matrix([t for t in ham if "X" not in t[1]], n).toarray().real
print("\nQUANTUM ISING: H is a full matrix")
print(f"  shape {M.shape}; the ZZ part's diagonal equals the classical energies: "
      f"{np.allclose(np.diag(H_zz), energies)}")
print(f"  nonzero off-diagonal entries (from the X term): {int((np.abs(off) > 1e-12).sum())}")

# ---- 3. compare three kinds of state ------------------------------------------
e_config = M[0, 0]                                      # state |00...0>


def product_energy(angles):
    psi = np.array([1.0])
    for a in angles:                                     # spin i tilted by angle a_i
        psi = np.kron(psi, [np.cos(a / 2), np.sin(a / 2)])
    return float(psi @ M @ psi)


rng = np.random.default_rng(0)
e_prod = min(minimize(product_energy, rng.uniform(0, np.pi, n)).fun for _ in range(10))
e0, v = q.exact_ground_state(ham, n)

print("\nENERGY OF THREE KINDS OF STATE (lower is better)")
print(f"  best classical configuration, |{'0' * n}> : {e_config: .4f}")
print(f"  best product state (each spin tilted independently): {e_prod: .4f}")
print(f"  quantum ground state                      : {e0: .4f}")

# ---- 4. what the quantum ground state looks like ------------------------------
p = np.abs(v) ** 2
mid = n // 2
schmidt = np.linalg.svd(v.reshape(2**mid, 2 ** (n - mid)), compute_uv=False)
print("\nTHE QUANTUM GROUND STATE")
print(f"  bitstrings with probability > 1e-3: {int((p > 1e-3).sum())} of {2**n} "
      f"(largest probability {p.max():.3f})")
print(f"  Schmidt values across the middle cut: {np.round(schmidt[:4], 3)}"
      f"  ({'product state' if schmidt[1] < 1e-8 else 'entangled'})")
print("  (a product state would have exactly one nonzero Schmidt value, equal to 1)")

# ---- 5. how it changes with the field -----------------------------------------
print("\nSWEEP OF THE TRANSVERSE FIELD (J fixed)")
print("    h   classical config   best product   quantum ground")
for hh in (0.0, 0.5, 1.0, 2.0):
    ham_h = q.tfim_hamiltonian(n, J, hh)
    Mh = q.hamiltonian_matrix(ham_h, n).toarray().real

    def prod_h(angles):
        psi = np.array([1.0])
        for a in angles:
            psi = np.kron(psi, [np.cos(a / 2), np.sin(a / 2)])
        return float(psi @ Mh @ psi)

    ep = min(minimize(prod_h, rng.uniform(0, np.pi, n)).fun for _ in range(10))
    print(f"  {hh:4.1f}  {Mh[0, 0]:16.4f}  {ep:13.4f}  {q.exact_ground_state(ham_h, n)[0]:14.4f}")
print("At h = 0 all three agree: the quantum problem has become the classical one.")
