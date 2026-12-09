# Lesson 1: Build a statevector simulator

**Goal:** understand what a quantum computer *does* by simulating one in about
100 lines of NumPy. No quantum hardware, no quantum libraries.

**You need:** comfortable Python/NumPy and basic linear algebra (unitary
matrices, tensor products). No physics background required.

**Code for this lesson:** [`src/qdab/statevector.py`](../src/qdab/statevector.py),
tests in [`tests/test_statevector.py`](../tests/test_statevector.py),
example in [`examples/01_bell_and_ghz.py`](../examples/01_bell_and_ghz.py).

## Definition of terms

Terms used throughout the lesson. Skim them now and come back as needed.

- **Qubit.** The quantum version of a bit. Where a bit is 0 or 1, a qubit can be
  in a combination of both (see *superposition*).
- **Register.** A group of n qubits that we treat as one system, like a CPU
  register but holding a quantum state. The register is the container.
- **State.** The contents of the register, given by the vector of its 2^n
  amplitudes `(a_0, ..., a_{2^n-1})`, one per bitstring. Gates change the
  state; the register stays the same n qubits. In the code, a state is a
  `qdab.State` object.
- **Basis state / bitstring.** One of the 2^n definite values the register could
  be read out as, written `|q0 q1 ... q_{n-1}>` with each `q` equal to 0 or 1,
  e.g. `|101>`. Each bitstring has an *index* i, its value as a binary number.
- **Amplitude.** One entry `a_i` of the state: a complex number weighting
  bitstring `i`. Amplitudes are not probabilities: they can be negative or
  complex, and the probability of reading out `i` is `|a_i|^2`.
- **Superposition.** A state with more than one non-zero amplitude, e.g.
  `(|0> + |1>)/sqrt(2)`.
- **Entanglement.** A multi-qubit state that cannot be written as a tensor
  product of single-qubit states, e.g. the Bell state
  `(|00> + |11>)/sqrt(2)`. By contrast, `|+> ⊗ |0> = (|00> + |10>)/sqrt(2)`,
  with `|+> = (|0> + |1>)/sqrt(2)`, is a tensor product of single-qubit states
  and is *not* entangled.
- **Gate.** An operation applied to one or more qubits, represented by a
  unitary matrix.
- **Unitary.** A matrix `U` with `U†U = I`: it preserves the norm of the state
  and can be undone.
- **Measurement and shot.** Reading out the register. One measurement of all
  qubits is one *shot* and returns a single random bitstring.
- **Probability, `P(i)`.** The chance that a measurement returns bitstring `i`:
  `P(i) = |a_i|^2` (the *Born rule*). The probabilities are non-negative and add up
  to 1, which is why the amplitudes are normalised. For a single qubit in
  `a|0> + b|1>`, `P(0) = |a|^2` and `P(1) = |b|^2`: the chances of reading 0 and 1.
  For one qubit of a larger register, `P(0)` adds up the probabilities of every
  bitstring in which that qubit is 0. In the Bell state `(|00> + |11>)/sqrt(2)`,
  `P(00) = P(11) = 0.5`, so qubit 0 reads 0 with probability `P(0) = P(00) + P(01) = 0.5`.
  In the code, `State.probabilities()` returns the vector of all `P(i)`.
- **Tensor (Kronecker) product, `⊗`.** How operators or states on separate
  qubits are combined into one on the whole register (see section 2).

## 1. The rules of the game

1. **State.** The state of an n-qubit register is a vector of 2^n complex
   amplitudes, normalised so that sum |a_i|^2 = 1. Index i is a bitstring read
   as a binary number, with qubit 0 as the leftmost (most significant) bit:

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
   P(i) = |a_i|^2 (the Born rule). Each shot gives one random bitstring; the amplitudes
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

Inside a `State`, the amplitudes live in an ordinary NumPy array,
`state.data`, of shape `(2,)*n`.

Applying a gate never changes a state in place: `state.apply(gate, qubits)`
returns a **new** `State` and leaves the original untouched. That is why code
reads `psi = psi.apply(H, 0)`, and why you can chain calls:
`State.zero(2).apply(H, 0).cnot(0, 1)`. (Updating in place would save the 16 * 2^n
bytes copied per gate, but returning new states is simpler to reason about and test.)

Cost per gate is O(2^n), and the memory is 16 * 2^n bytes. This is also why
classical simulation hits a wall near 30-40 qubits: **the state itself is
exponentially large**. Note that this is the same trick used for applying
Kronecker-structured operators in finite-element and tensor-product codes.

**Convention:** qubit 0 is axis 0, and the most significant bit when flattened.
Different libraries differ here (Qiskit uses the opposite order), so check
before comparing results.

## 3. Exercises, with the code open

The `State` class has everything you need:

```python
>>> from qdab import State, H
>>> psi = State.zero(2).apply(H, 0)    # |00> -> (|00> + |10>)/sqrt(2)
>>> psi
State(2 qubits: (0.707+0j)|00> + (0.707+0j)|10>)
>>> psi.to_vector()                    # the amplitudes, qubit 0 = leftmost bit
array([0.70710678+0.j, 0.+0.j, 0.70710678+0.j, 0.+0.j])
>>> psi.probabilities()
array([0.5, 0. , 0.5, 0. ])
>>> psi.sample(1000, rng=0)            # one random bitstring per shot
{'00': 473, '10': 527}
```

Other methods: `apply(gate, qubits)`, `cnot(control, target)`,
`apply_controlled(gate, control, target)`, `norm()` and `n_qubits`. Gates such as
`H`, `X`, `Z`, `RY(theta)` are plain 2x2 NumPy arrays in `qdab`.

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
6. **Scaling.** Time `State.apply` for n = 10, 14, 18, 22. Confirm the 2x-per-qubit
   growth and estimate the largest n your laptop can handle.

## 4. How the code is tested

`tests/test_statevector.py` compares the tensor-contraction gate application with
a slow dense reference (`full_matrix`) on random states, random unitaries and
random qubit orderings, plus norm preservation and known states. Testing a fast
implementation against an obviously-correct slow one is a good habit for any
numerical code. `tests/test_state.py` then checks that the friendlier `State`
interface agrees with the underlying functions, never mutates its input, and
copies the amplitudes it is given.

## Next

Lesson 2 adds Pauli-string expectation values and a transverse-field Ising
Hamiltonian, and then finds its ground state with a variational circuit (VQE),
compared against exact diagonalisation.
