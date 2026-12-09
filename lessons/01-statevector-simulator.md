# Lesson 1: Build a statevector simulator

**Goal:** understand what a quantum computer *does* by simulating one in about
100 lines of NumPy. No quantum hardware, no quantum libraries.

**You need:** comfortable Python/NumPy and basic linear algebra (unitary
matrices, tensor products). No physics background required.

**Code for this lesson:** [`src/qdab/statevector.py`](../src/qdab/statevector.py),
tests in [`tests/test_statevector.py`](../tests/test_statevector.py),
example in [`examples/01_bell_and_ghz.py`](../examples/01_bell_and_ghz.py).

## 1. The rules of the game

1. **State.** A group of n qubits that we treat as one system is called a
   **register** (like a CPU register, but it holds a quantum state). A qubit is
   the quantum version of a bit. The register is the container and the
   **state** is its contents: the register's state is described by a
   vector of 2^n complex amplitudes,
   normalised so that sum |a_i|^2 = 1. Index i is a bitstring read as a binary
   number, with qubit 0 as the leftmost (most significant) bit:

   | bitstring | index i | | bitstring | index i |
   |-----------|---------|-|-----------|---------|
   | `\|00>`   | 0       | | `\|000>`  | 0       |
   | `\|01>`   | 1       | | `\|001>`  | 1       |
   | `\|10>`   | 2       | | `\|010>`  | 2       |
   | `\|11>`   | 3       | | `\|011>`  | 3       |
   |           |         | | `\|100>`  | 4       |
   |           |         | | `\|101>`  | 5       |
   |           |         | | `\|110>`  | 6       |
   |           |         | | `\|111>`  | 7       |

   So a 2-qubit state is the vector `[a_00, a_01, a_10, a_11]`, and in general
   `|q0 q1 ... q_{n-1}>` has index `q0*2^(n-1) + ... + q_{n-2}*2 + q_{n-1}`.
   For example `|101>` is `1*4 + 0*2 + 1*1 = 5`. The Bell state
   `(|00> + |11>)/sqrt(2)` is therefore `[0.707, 0, 0, 0.707]`, which is what
   the example script prints.
2. **Gates.** Computation applies *unitary* matrices to the state. Unitary means
   norm-preserving and reversible.
3. **Measurement.** Reading out all qubits yields bitstring i with probability
   |a_i|^2 (the Born rule). Each shot gives one random bitstring; the amplitudes
   themselves are never directly observable.

That is the whole model for now. Everything "quantum" (superposition,
entanglement, interference) follows from these three rules.

## 2. Why not just build 2^n x 2^n matrices?

A gate on one qubit of an n-qubit register is I ⊗ ... ⊗ U ⊗ ... ⊗ I, a
2^n x 2^n matrix. At n = 20 that is a trillion entries. Instead we store the
state as a tensor of shape `(2,)*n` (one axis per qubit) and contract the small
gate with only the axes it touches:

```python
out = np.tensordot(g, psi, axes=(gate_input_axes, qubit_axes))
return np.moveaxis(out, range(k), qubit_axes)   # put the axes back
```

Cost per gate is O(2^n), and the memory is 16 * 2^n bytes. This is also why
classical simulation hits a wall near 30-40 qubits: **the state itself is
exponentially large**. Note that this is the same trick used for applying
Kronecker-structured operators in finite-element and tensor-product codes.

**Convention:** qubit 0 is axis 0, and the most significant bit when flattened.
Different libraries differ here (Qiskit uses the opposite order), so check
before comparing results.

## 3. Exercises, with the code open

Run the example first:

```bash
uv venv && uv pip install -e ".[dev]"
.venv/bin/python examples/01_bell_and_ghz.py
.venv/bin/pytest
```

1. **Superposition.** Apply `H` to `|0>`. What are the probabilities? Apply `H`
   again. Why do you get `|0>` back with certainty? (Interference: amplitudes
   add *before* squaring, so they can cancel.)
2. **Entanglement.** Build a Bell state (`H` on qubit 0, `CNOT` 0->1). Show that
   you only ever measure `00` or `11`. Then try writing the state as a tensor
   product of two single-qubit states; you will not be able to.
3. **GHZ.** Extend to n qubits (see the example). What does the state vector look
   like? How much memory does n = 25 need?
4. **Phase kickback.** Apply `H` to both qubits of `|01>`, then `CNOT(0->1)`, then
   `H` on both again. Which qubit changed, the control or the target?
5. **Testing physics.** Verify `H Z H = X` and `RX(pi) = -i X` numerically (see
   `test_rotations_identities`). Why is the global phase `-i` unobservable?
6. **Scaling.** Time `apply_gate` for n = 10, 14, 18, 22. Confirm the 2x-per-qubit
   growth and estimate the largest n your laptop can handle.

## 4. How the code is tested

`tests/test_statevector.py` compares the tensor-contraction gate application with
a slow dense reference (`full_matrix`) on random states, random unitaries and
random qubit orderings, plus norm preservation and known states. Testing a fast
implementation against an obviously-correct slow one is a good habit for any
numerical code.

## Next

Lesson 2 adds Pauli-string expectation values and a transverse-field Ising
Hamiltonian, and then finds its ground state with a variational circuit (VQE),
compared against exact diagonalisation.
