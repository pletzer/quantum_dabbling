"""Lesson 2 example: VQE for the transverse-field Ising chain at the critical point.

Prints energy errors versus circuit depth and writes lessons/img/vqe_ising.png.
Takes about 30 seconds.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import qdab as q

J, h = 1.0, 1.0
sizes = (4, 6)
layer_range = range(1, 5)

errors = {}
histories = {}
for n in sizes:
    ham = q.tfim_hamiltonian(n, J, h)
    e0, _ = q.exact_ground_state(ham, n)
    print(f"n = {n}: exact ground energy {e0:.6f}")
    errors[n] = []
    for layers in layer_range:
        res = q.run_vqe(ham, n, layers, seed=0)
        err = res["energy"] - e0
        errors[n].append(err)
        histories[(n, layers)] = np.array(res["history"]) - e0
        print(f"  layers {layers}: E = {res['energy']:.6f}  error = {err:.2e}  "
              f"({res['n_evals']} energy evaluations)")

# Shot noise: estimate the energy of the converged n=4 state from samples only.
n, layers = 4, 3
ham = q.tfim_hamiltonian(n, J, h)
e0, _ = q.exact_ground_state(ham, n)
best = q.run_vqe(ham, n, layers, seed=0)["state"]
print("\nShot noise, n = 4 converged state (exact energy %.6f):" % e0)
shot_counts = [10, 100, 1000, 10000, 100000]
rms = []
for shots in shot_counts:
    est = [q.sampled_expectation(best, ham, shots, rng=s) for s in range(20)]
    rms.append(np.sqrt(np.mean((np.array(est) - e0) ** 2)))
    print(f"  {shots:>6} shots per term: rms error {rms[-1]:.4f}")

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for n in sizes:
    ax[0].semilogy(list(layer_range), errors[n], "o-", label=f"{n} qubits")
ax[0].set(xlabel="layers", ylabel="E_VQE - E_exact", title="Accuracy vs depth")
ax[0].set_xticks(list(layer_range))
ax[0].legend()

for layers in layer_range:
    ax[1].semilogy(np.maximum(histories[(6, layers)], 1e-16), label=f"{layers} layers")
ax[1].set(xlabel="BFGS iteration", ylabel="E - E_exact", title="Convergence, 6 qubits")
ax[1].legend()

ax[2].loglog(shot_counts, rms, "o-", label="measured")
ax[2].loglog(shot_counts, rms[0] * np.sqrt(shot_counts[0] / np.array(shot_counts)),
             "k--", label=r"$\propto 1/\sqrt{\mathrm{shots}}$")
ax[2].set(xlabel="shots per Hamiltonian term", ylabel="rms energy error",
          title="Shot noise, 4 qubits")
ax[2].legend()

fig.tight_layout()
out = Path(__file__).resolve().parent.parent / "lessons" / "img" / "vqe_ising.png"
fig.savefig(out, dpi=110)
print("\nwrote", out)
