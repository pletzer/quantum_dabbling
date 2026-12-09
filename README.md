# quantum_dabbling

Start your journey in quantum computing here.

Learn by building. Instead of starting from the postulates, we write a small
quantum simulator ourselves, then use it to solve real problems. Aimed at people
with a numerical/scientific-computing background (linear algebra, PDEs, Python);
no physics required.

## Lessons

| # | Topic | Status |
|---|-------|--------|
| 1 | [Build a statevector simulator](lessons/01-statevector-simulator.md) | ready |
| 2 | [Find a ground state with the Variational Quantum Eigensolver (VQE)](lessons/02-vqe-ising.md) (Pauli expectation values, Ising Hamiltonian, shot noise) | ready |
| 3 | QFT and phase estimation | planned |
| 4 | A quantum linear solver for a 1D Poisson problem (HHL) | planned |
| 5 | Same circuits in Qiskit / PennyLane, with noise | planned |

## Setup

Requires Python >= 3.10 and [uv](https://docs.astral.sh/uv/) (or plain `pip`).

```bash
git clone git@github.com:pletzer/quantum_dabbling.git
cd quantum_dabbling
uv venv && uv pip install -e ".[dev]"
.venv/bin/pytest
.venv/bin/python examples/01_bell_and_ghz.py
.venv/bin/python examples/02_vqe_ising.py   # ~30 s, writes lessons/img/vqe_ising.png
.venv/bin/python examples/02b_classical_vs_quantum.py   # classical vs quantum Ising
```

## Layout

- `src/qdab/` the simulator library, grown lesson by lesson
- `lessons/` the tutorials; read these in order
- `examples/` runnable scripts per lesson
- `tests/` tests, each checked against an exact or dense reference

## Further reading

- Nielsen & Chuang, *Quantum Computation and Quantum Information*, ch. 1-5
- Mermin, *Quantum Computer Science*
