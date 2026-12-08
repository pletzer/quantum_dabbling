"""Lesson 1 example: entangle qubits and look at the measurement statistics."""
import qdab as q

# Bell state: H on qubit 0, then CNOT(0 -> 1)
psi = q.apply_gate(q.zero_state(2), q.H, 0)
psi = q.apply_gate(psi, q.CNOT_MATRIX, (0, 1))
print("Bell amplitudes:", q.to_vector(psi).round(3))
print("Bell counts    :", q.sample(psi, 1000, rng=0))

# GHZ state on n qubits: H on 0, then a CNOT chain
n = 5
psi = q.apply_gate(q.zero_state(n), q.H, 0)
for i in range(n - 1):
    psi = q.apply_gate(psi, q.CNOT_MATRIX, (i, i + 1))
print(f"GHZ-{n} counts  :", q.sample(psi, 1000, rng=0))
