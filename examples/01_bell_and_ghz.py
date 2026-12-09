"""Lesson 1 example: entangle qubits and look at the measurement statistics."""
from qdab import State, H

# Bell state: H on qubit 0, then CNOT(0 -> 1)
bell = State.zero(2).apply(H, 0).cnot(0, 1)
print("Bell state     :", bell)
print("Bell amplitudes:", bell.to_vector().round(3))
print("Bell counts    :", bell.sample(1000, rng=0))

# GHZ state on n qubits: H on 0, then a CNOT chain
n = 5
ghz = State.zero(n).apply(H, 0)
for i in range(n - 1):
    ghz = ghz.cnot(i, i + 1)
print(f"GHZ-{n} counts  :", ghz.sample(1000, rng=0))
