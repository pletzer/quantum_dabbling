# Lesson 2: Find a ground state with the Variational Quantum Eigensolver (VQE)

**Goal:** solve a real problem on the simulator from lesson 1: find the lowest
energy state of a chain of interacting spins, using the same recipe a quantum
computer would use (a short parametrised circuit tuned by a classical optimiser).
This recipe is called the **Variational Quantum Eigensolver (VQE)**. Along the way you learn how quantum programs get answers *out* of a state:
expectation values, measurement bases and shot noise.

**You need:** lesson 1 (`State`, gates, sampling) and some comfort with
eigenvalue problems and optimisation (`scipy.optimize`).

**Code for this lesson:**
[`pauli.py`](../src/qdab/pauli.py) (Pauli strings, expectation values),
[`ising.py`](../src/qdab/ising.py) (the Hamiltonian and the exact reference answer),
[`vqe.py`](../src/qdab/vqe.py) (ansatz, gradient, optimiser),
tests in [`test_pauli.py`](../tests/test_pauli.py) and
[`test_ising_vqe.py`](../tests/test_ising_vqe.py),
example in [`examples/02_vqe_ising.py`](../examples/02_vqe_ising.py).

## Definition of terms

- **VQE (Variational Quantum Eigensolver).** A hybrid quantum-classical method for
  finding the lowest eigenvalue (and eigenvector) of a Hamiltonian. *Variational*:
  it minimises the energy of a trial state, which can never fall below the true
  ground energy. *Quantum*: the trial state is prepared by a quantum circuit and
  its energy is estimated by measurement. *Eigensolver*: the goal is an eigenvalue
  problem. A classical optimiser proposes new circuit parameters each round.
- **Pauli matrices.** The four 2x2 matrices `I`, `X`, `Y`, `Z`. All are Hermitian
  and unitary, and every 2x2 Hermitian matrix is a combination of them.
- **Pauli string.** A tensor product of Paulis, one per qubit, written as letters:
  `"XZIY"` is X on qubit 0, Z on qubit 1, nothing on qubit 2, Y on qubit 3.
- **Hamiltonian.** A Hermitian matrix `H` whose eigenvalues are the allowed
  energies. We write it as a sum of Pauli strings, `H = sum_k c_k P_k`, stored as
  a list of `(c_k, "pauli string")` pairs.
- **Ground state.** The eigenvector of `H` with the lowest eigenvalue `E_0`.
- **Expectation value.** `<P> = <psi|P|psi>`, the average result of measuring the
  observable `P` on many copies of `|psi>`. For a Hermitian operator it is real.
- **Ansatz.** A family of states `|psi(theta)>` produced by a circuit whose gates
  depend on tunable angles `theta`. (German for "approach"; physicists use it for
  "an educated guess for the form of the solution".)
- **Layer.** One repetition of the same block of gates *inside the circuit*. It
  describes the circuit's shape (its depth), is fixed before the run starts, and
  sets how many parameters the ansatz has and how rich a family of states it can
  reach. In our ansatz one layer is "an `RY` on every qubit, then a CNOT ladder".
- **Iteration.** One step of the *classical optimiser* (BFGS), which updates all
  the angles to lower the energy. Not to be confused with a layer: each iteration
  evaluates the whole circuit, all its layers, at the current angles.
- **Variational principle.** For *any* state, `<psi|H|psi> >= E_0`. So minimising
  the energy over a family of states gives an upper bound on `E_0`.
- **Shot noise.** The statistical error from estimating an expectation value
  with a finite number of measurements.

## 1. The problem

The transverse-field Ising model (TFIM) on a chain of n spins (qubits):

```
H = -J * sum_i Z_i Z_{i+1}  -  h * sum_i X_i
```

### What `Z` and `X` do

- **`Z = [[1, 0], [0, -1]]`** leaves `|0>` alone and flips the sign of `|1>`:
  `Z|0> = +|0>`, `Z|1> = -|1>`. So `|0>` and `|1>` are its eigenvectors, with
  eigenvalues `+1` and `-1`, and `Z = 1 - 2 * bit`. It reads out a bit: the
  expectation value is `<Z> = P(0) - P(1)`, where `P(0)` and `P(1)` are the
  probabilities of measuring 0 and 1 (see lesson 1). Measuring in the standard
  basis *is* measuring `Z`. As a gate, `Z` only changes phases: it turns `|+>` into
  `|->` and never changes `P(0)` or `P(1)`.
- **`Z Z` on two neighbouring qubits** is `+1` when they agree and `-1` when they
  differ:

  | state | `|00>` | `|01>` | `|10>` | `|11>` |
  |-------|--------|--------|--------|--------|
  | `Z Z` | +1     | -1     | -1     | +1     |

  So `-J Z_i Z_{i+1}` is an energy that is lowest when neighbours agree. On its own
  this is the *classical* Ising model: an energy for each bit configuration,
  diagonal in the bitstring basis.
- **`X = [[0, 1], [1, 0]]`** swaps `|0>` and `|1>`. Its eigenvectors are
  `|+> = (|0> + |1>)/sqrt(2)` and `|-> = (|0> - |1>)/sqrt(2)`, with eigenvalues
  `+1` and `-1`. As a term in `H` it is the *transverse* field: it points
  perpendicular to the `Z` axis the spins like to align along.

**Why these two?** Partly convention, partly convenience. The Ising model comes from
magnetism, where spins point up or down along a chosen axis that is conventionally
called `z`; `Z`'s eigenvalues `+1` and `-1` are those two directions, and we map them
to `|0>` and `|1>`. Our simulator's basis, amplitudes and sampling are all in the `Z`
basis, so `Z` is the one Pauli that is already diagonal and needs no rotation to
measure. `X` is the natural partner because it does not commute with `Z` (see
below): it is what makes the problem quantum. Swapping the roles of `X` and `Z` (a
Hadamard on every qubit does it) gives the same physics, since the axis labels are
arbitrary.

More generally the Paulis `X`, `Y`, `Z` are the standard building blocks of qubit
Hamiltonians. Each is Hermitian (a legitimate observable with real eigenvalues) and
unitary, squares to the identity, and has eigenvalues `+1` and `-1`. With `I`,
products of them span every Hermitian matrix on n qubits, so a list of
`(coefficient, Pauli string)` can express any Hamiltonian.

### Notation and the two constants

Here `Z_i` means a `Z` acting on qubit `i` and the identity on all others (the
Pauli string `"IZZI"` has `Z` on qubits 1 and 2, and likewise for `X_i`). The two
constants set the strength of each term:

- **`J`, the coupling.** The energy scale of the interaction between neighbouring
  spins. With `J > 0` each pair `Z_i Z_{i+1}` contributes `-J` when the two qubits
  agree (both `|0>` or both `|1>`, where `Z Z = +1`) and `+J` when they differ, so
  neighbours prefer to agree (a *ferromagnet*).
- **`h`, the transverse field.** The energy scale of the field that pulls each spin
  towards `|+>`, with each `X_i` contributing `-h` in that state.

Both have units of energy; only the ratio `h/J` matters for the shape of the
ground state, and we are free to measure energies in units of `J`. In code they are
the arguments of `tfim_hamiltonian(n, J, h)`.

For `J, h > 0`, which is all we use, the first term therefore rewards neighbours
that agree in the `Z` basis (all `|0>` or all `|1>`), and the second rewards each
spin being in `|+>`. (With `J < 0` the first term would instead reward neighbours
that disagree, an antiferromagnet; with `h < 0` the second would reward `|->`.)

**Why the two terms compete.** `Z` and `X` on the same qubit *anticommute*:
`XZ = -ZX`, so their commutator `[Z, X] = ZX - XZ = 2iY` is not zero. The same is
true of the sums: for example `[Z_i Z_{i+1}, X_i] = 2i Y_i Z_{i+1} ≠ 0`. (Note that
`Z_i` and `Z_{i+1}` on *different* qubits do commute, as do all the `ZZ` terms with
each other, and all the `X` terms with each other. Only a `Z` and an `X` on the
same qubit clash.)

This matters because operators that commute can be diagonalised together, which
reduces the problem to a classical one. If `H` were only the `ZZ` terms, or only
the `X` terms, it would be easy:

- With only the `ZZ` term (`h = 0`, `J > 0`), the ground states are `|00...0>` and
  `|11...1>`: every bond is satisfied.
- With only the `X` term (`J = 0`, `h > 0`), the ground state is `|++...+>`: every
  spin is satisfied.

These two answers are different states, and since the terms do not commute, no
common eigenbasis lets us settle each term separately. Each term can only be
lowered by giving up something in the other, so the ground state of `H` is an
entangled compromise between the two. (This particular chain also has an exact
solution, via the Jordan-Wigner mapping to free fermions, but that trick does not
extend to generic Hamiltonians, so we treat it as a black box and check against
exact diagonalisation instead.) For an infinite chain the balance flips
at `h = J`, a quantum phase transition. All the VQE results below use `J = h = 1`,
the critical point; section 5 also tries `h = 0.5` and `h = 2`, and the critical point
turns out not to be clearly the hardest case for VQE.

To see how a Hamiltonian is stored, here is a 3-spin chain. (We use `h = 0.5` only
in this printout, so that the `J` terms and the `h` terms have different
coefficients and are easy to tell apart.)

```python
>>> import qdab as q
>>> q.tfim_hamiltonian(3, J=1.0, h=0.5)
[(-1.0, 'ZZI'), (-1.0, 'IZZ'), (-0.5, 'XII'), (-0.5, 'IXI'), (-0.5, 'IIX')]
```

For small n we can get the exact answer classically, which gives us something to
check VQE against: build the 2^n x 2^n matrix and find its lowest eigenvalue
(`exact_ground_state`: dense `eigh` for tiny sizes, otherwise
`scipy.sparse.linalg.eigsh`). That does not scale:
this is the exponential wall from lesson 1, now for matrices. VQE's bet is that a
quantum computer holds the state in n qubits, so only the *energy evaluation* is
quantum and the rest is classical.

```python
>>> e0, _ = q.exact_ground_state(q.tfim_hamiltonian(4, 1.0, 1.0), 4)
>>> e0
-4.758770483143634
```

### Classical versus quantum Ising

It helps to ask the same question of the classical and the quantum model.

**Classical Ising.** Each spin is just a bit, `s_i = +1` (our `|0>`) or `-1` (our
`|1>`). The system is in *one configuration* at a time, like `↑↑↓↑`, and the energy is
a *function of the configuration*:

```
E(s) = -J * sum_i s_i s_{i+1}
```

For 4 spins there are 16 configurations, each with one number as its energy. The
ground state is the configuration with the smallest number: here all-up or
all-down, with `E = -3`. You find it by looking through the list.

**Quantum Ising.** Add the transverse field `-h * sum_i X_i`. Two things change.

1. The state is no longer a configuration but a vector of `2^n` amplitudes, a
   superposition over *all* configurations at once.
2. The energy is no longer a list of numbers but a `2^n x 2^n` matrix `H`. The `ZZ`
   part is the classical list, sitting on the diagonal. The `X` part adds
   off-diagonal entries, because `X` flips a spin and so connects configurations
   that differ in one spin.

Because of the off-diagonal entries, no single configuration is an eigenvector of `H`.
The ground state is the lowest eigenvector of the whole matrix, a superposition of
all configurations.

| | classical Ising | quantum Ising |
|---|---|---|
| state | one configuration of n bits | vector of 2^n amplitudes |
| energy | a function `E(s)`: 2^n numbers | a 2^n x 2^n matrix `H` |
| ground state | the lowest entry | the lowest eigenvector |
| what competes | nothing: all terms are diagonal | `Z` and `X` terms do not commute |
| fluctuations | only from temperature | present even at zero temperature |

At `h = 0` the quantum problem *is* the classical one: `H` is diagonal and the ground
states are `|00...0>` and `|11...1>`. The transverse field is what makes it a
different problem. Since `Z` and `X` do not commute, a spin cannot be definitely
up/down *and* definitely pointing along `x`, which gives quantum fluctuations even at
zero temperature.

**The numbers, for 4 spins at `J = h = 1`** (from
[`examples/02b_classical_vs_quantum.py`](../examples/02b_classical_vs_quantum.py)):

| state | energy |
|-------|--------|
| best classical configuration (`\|0000>`) | -3.0000 |
| best product state (each spin tilted independently) | -4.4037 |
| quantum ground state | **-4.7588** |

The quantum ground state beats both. It is a superposition of configurations (all 16
bitstrings have non-negligible probability, with the largest only 0.23) and it is
entangled (across the middle of the chain its Schmidt values are 0.958 and 0.287 rather
than a single value 1, which is what a product state would give). Neither of these
exists in the classical problem. The sweep in the script shows the ordering
`quantum <= product <= classical` for every `h`, with all three equal at `h = 0`.

**Is the classical problem easy?** In 1D, yes: dynamic programming solves it
efficiently. On general graphs with arbitrary couplings (spin glasses) it is
*NP-hard*. Here **NP** stands for *nondeterministic polynomial time*, not
"non-polynomial": it is the class of problems whose answers can be *checked* in
polynomial time (computing the energy of a given configuration takes about `n`
steps), and NP-hard means at least as hard as every problem in that class. No
polynomial-time algorithm is known for NP-hard problems, though it has not been
proven that none exists (the "P versus NP" question), and quantum computers are not
believed to solve them efficiently either. The quantum Ising chain is hard for a
different reason: not a search over configurations, but the exponentially large
matrix.

## 2. Getting numbers out of a state: expectation values

The energy of a state is `<H> = sum_k c_k <P_k>`, so everything reduces to
`<psi|P|psi>` for Pauli strings. In the simulator that is easy: apply `P` and take
the inner product with `psi`.

```python
>>> from qdab import State, H
>>> bell = State.zero(2).apply(H, 0).cnot(0, 1)
>>> [q.expectation_pauli(bell, p) for p in ("ZZ", "XX", "YY", "ZI")]
[0.9999999999999998, 0.9999999999999998, -0.9999999999999998, 0.0]
```

The Bell state is perfectly correlated in `ZZ` and `XX`, perfectly anti-correlated
in `YY`, and each single qubit on its own is completely random (`<Z> = 0`).

### Expectation values from eigenvalues and eigenvectors

`<psi|O|psi>` is an *average over measurement outcomes*. Take a Hermitian operator
`O` (an observable) with eigenvectors `|k>` and eigenvalues `lambda_k`. The
eigenvectors form a basis, so write `|psi> = sum_k c_k |k>` with `c_k = <k|psi>`.
Then

```
<psi|O|psi> = sum_k |c_k|^2 lambda_k = sum_k p_k lambda_k,      p_k = |<k|psi>|^2
```

Measuring `O` returns one of its eigenvalues `lambda_k`, with probability `p_k`, and
the expectation value is the probability-weighted average of those eigenvalues.

- **`Z`**: eigenvectors `|0>`, `|1>` with eigenvalues `+1`, `-1`, so
  `<Z> = P(0) - P(1)`.
- **`X`**: eigenvectors `|+>`, `|->` with eigenvalues `+1`, `-1`, so
  `<X> = |<+|psi>|^2 - |<-|psi>|^2`. For `|0> = (|+> + |->)/sqrt(2)` both
  probabilities are 0.5, so `<X> = 0`.
- **A Pauli string** such as `ZZ`: its eigenvalues are `+1` for an even number of 1s
  on the qubits where it acts and `-1` for an odd number. That is the parity rule
  used below.
- **The Hamiltonian**: the eigenvalues are the energies `E_k`, so
  `<H> = sum_k p_k E_k`. Every `p_k >= 0`, `sum_k p_k = 1` and `E_k >= E_0`, so
  `<H> >= E_0`: that is the variational principle of section 3.

You can check it numerically on a small state:

```python
>>> import numpy as np
>>> psi = np.array([np.cos(0.3), np.sin(0.3) * np.exp(0.5j)])   # a generic 1-qubit state
>>> for name, O in (("Z", q.Z), ("X", q.X), ("Y", q.Y)):
...     lam, V = np.linalg.eigh(O)              # eigenvalues lam[k], eigenvectors V[:, k]
...     p = np.abs(V.conj().T @ psi) ** 2       # p_k = |<k|psi>|^2
...     print(name, round(float(p @ lam), 6), round(float(np.vdot(psi, O @ psi).real), 6))
Z 0.825336 0.825336
X 0.49552 0.49552
Y 0.270704 0.270704
```

The two columns are `sum_k p_k lambda_k` and `<psi|O|psi>`; they agree. But the two
routes have very different costs. The eigen-decomposition needs the full matrix,
which is exponentially large, so it is for checking small cases only. On hardware you
never see the eigenvectors: you rotate the basis, take shots, and average the
`+1`/`-1` outcomes, as described next.

**But a real quantum computer does not let you read amplitudes.** You can only
measure all qubits in the `Z` basis and get a random bitstring. So how do you
estimate `<XX>`? You rotate the state first, so the `X` measurement becomes a `Z`
measurement:

| to measure | apply before measuring |
|------------|------------------------|
| `Z`        | nothing                |
| `X`        | `H`                    |
| `Y`        | `S†` then `H`          |

Then each shot gives a bitstring, and contributes `+1` if an even number of the
measured bits on the qubits where `P` is not `I` are 1, and `-1` if odd. The
average over shots estimates `<P>`. That is `sampled_expectation_pauli`:

```python
>>> q.sampled_expectation_pauli(bell, "XX", 1000, rng=0)
1.0
```

For the Bell state `XX` is deterministic, so every shot agrees. In general the
estimate fluctuates by about `1/sqrt(shots)`: to gain one more digit you need 100
times more shots. This is the main practical cost of variational algorithms, and
the third panel of the figure below measures it.

## 3. The variational idea

For any normalised `|psi>`, expanding in eigenstates of `H` shows
`<psi|H|psi> >= E_0`: you can never go below the true ground energy. So:

1. Pick a family `|psi(theta)>` from a circuit with tunable angles `theta`.
2. Evaluate `E(theta) = <psi(theta)|H|psi(theta)>`.
3. Let a classical optimiser change `theta` to lower `E`.

Whatever you find is an upper bound on `E_0`, and it is exact if the family
happens to contain the ground state. The family here is a **hardware-efficient
ansatz**, meaning one built from simple gates a device natively provides rather
than from anything specific to the problem: `layers` repetitions of "an `RY`
rotation on every qubit, then a CNOT ladder", plus a final `RY` layer. The `RY`s
give the state freedom; the CNOTs entangle neighbours (without them the state
would be a product state and could not describe the entangled ground state).

For 3 qubits and 2 layers the circuit is (`●` is a CNOT's control, `⊕` its target):

```
q0: ─RY(θ00)─●────────RY(θ10)─●────────RY(θ20)─
q1: ─RY(θ01)─⊕──●─────RY(θ11)─⊕──●─────RY(θ21)─
q2: ─RY(θ02)────⊕─────RY(θ12)────⊕─────RY(θ22)─
    └─── layer 1 ────┘└─── layer 2 ───┘└─final┘
```

Each angle `θ_lq` is a separate parameter that the optimiser adjusts: `l` is the
layer counted from 0 (so `θ0q` belongs to "layer 1" in the picture, and `θ2q` is the
final `RY`), `q` the qubit, matching `params[l, q]` in `ansatz()`. In general:

- **Parameters:** `(layers + 1) x n`, one `RY` per qubit per layer plus the final
  set. For `n = 4` and 3 layers that is 16.
- **CNOTs:** `layers x (n - 1)`, so 9 for `n = 4` and 3 layers.
- **0 layers** means no CNOTs: just one `RY` per qubit, a product state (see
  exercise 6).

Each extra layer lets entanglement spread one step further along the chain and adds
`n` parameters, so the family of reachable states grows, at the price of a deeper
circuit and a harder optimisation.

```python
>>> n, layers = 4, 3
>>> ham = q.tfim_hamiltonian(n, 1.0, 1.0)
>>> res = q.run_vqe(ham, n, layers)
>>> res["energy"], res["energy"] - e0
(-4.758770482576472, 5.67e-10)
>>> res["state"]
State(4 qubits: (0.48+0j)|0000> + (0.255+0j)|0001> + ... )
```

With 3 layers and 16 parameters, VQE matches the exact energy to about 1e-9. The
ansatz only uses real gates, so amplitudes stay real; that is enough here because
`H` is a real matrix whose ground state is real.

## 4. The optimiser, and the parameter-shift rule

Optimisers like BFGS want the gradient `dE/dtheta`. On a real device you cannot
back-propagate through the state (you never see it), but for gates of the form
`exp(-i theta P/2)` with `P` a Pauli (like `RY`), `E(theta)` is a sinusoid in each
parameter, `E = A cos(theta - phi) + C`, so its slope can be read off two
evaluations:

```
dE/dtheta = [ E(theta + pi/2) - E(theta - pi/2) ] / 2          (parameter-shift rule)
```

(Check: `cos(x + pi/2) - cos(x - pi/2) = -2 sin x`, which is twice the derivative
of `cos x`.) That is `parameter_shift_gradient`; the test checks it against
finite differences. The price is 2 energy evaluations per parameter per
gradient. On hardware each evaluation costs (number of Hamiltonian terms) x
shots circuit runs, so a full gradient costs 2 x (parameters) x terms x shots. `run_vqe` reports `n_evals`, the number of energy evaluations, as
a proxy for that cost.

## 5. Results

Run `.venv/bin/python examples/02_vqe_ising.py` (about 30 s). With `J = h = 1`.

In the tables below, the columns headed "error, N layers" give the **error of the
VQE energy**, `E_VQE - E_0`, for an ansatz with N layers (smaller is better, 0 is
exact). It is never negative, by the variational principle. The "exact E_0" column
is the true ground energy from exact diagonalisation, an energy rather than an
error. All runs use seed 0.

| qubits | exact E_0 | error, 1 layer | error, 2 layers | error, 3 layers | error, 4 layers |
|--------|-----------|----------------|-----------------|-----------------|-----------------|
| 4      | -4.758770 | 2.5e-2         | 1.0e-4          | 5.7e-10         | 7.1e-12         |
| 6      | -7.296230 | 6.2e-2         | 4.9e-3          | 3.1e-3          | 2.4e-4          |

The same runs for other field strengths (`J = 1`, single seed, so treat the
differences between neighbouring entries with caution). The entries are again the
error `E_VQE - E_0`:

| h   | qubits | error, 1 layer | error, 2 layers | error, 3 layers | error, 4 layers |
|-----|--------|----------------|-----------------|-----------------|-----------------|
| 0.5 | 4      | 4.6e-2         | 2.7e-4          | 5.3e-11         | 4.8e-11         |
| 0.5 | 6      | 2.1e-2         | 2.1e-2          | 1.1e-2          | 2.6e-4          |
| 2.0 | 4      | 3.8e-3         | 2.0e-5          | 9.5e-5          | 9.3e-11         |
| 2.0 | 6      | 7.9e-3         | 3.5e-4          | 2.3e-4          | 1.2e-5          |

At 6 qubits the ordered side (`h = 0.5`) was *harder* than the critical point at 2 and
3 layers, and the strongly-field-dominated side (`h = 2`) was easiest, which is
plausible since its ground state is close to the product state `|++...+>`. At 4
qubits, `h = 2` with 3 layers did worse than with 2 layers (9.5e-5 vs 2.0e-5), so more
layers do not guarantee a better result from a fixed optimiser and start.
We have not run enough seeds to say more than this.

![VQE results](img/vqe_ising.png)

What to notice:

- **Depth buys accuracy**, but not uniformly. At 4 qubits the error drops by
  about 5 orders of magnitude from 1 to 3 layers. At 6 qubits, going from 2 to 3
  layers helps little (4.9e-3 to 3.1e-3), then 4 layers gains another factor of
  ten. In the middle panel the 3-layer run flattens early and never improves.
- **It is not bad luck.** Starting from six different random seeds, the 6-qubit,
  3-layer runs all stop at an error of about 3.1e-3 with a gradient below 1e-4.
  We have not worked out whether this is a limit of this particular ansatz or a
  broad flat region of the landscape; telling the two apart is exercise 7.
- **Cost grows quickly.** Evaluations rose from a few hundred (4 qubits, 1 layer)
  to tens of thousands (6 qubits, 3 layers), and every one of those would be
  thousands of shots on hardware.
- **Shot noise falls as `1/sqrt(shots)`** (right panel). Even at 100,000 shots per
  Hamiltonian term the 4-qubit energy is only good to about 5e-3, which is larger
  than the 6-qubit 4-layer VQE error (2.4e-4). A 6-qubit Hamiltonian has more terms,
  so its shot noise would be worse still. On hardware you could not resolve
  the gains from deeper circuits without a very large number of shots.

A sampled energy of the converged 4-qubit state, using 1000 shots per term:

```python
>>> q.expectation(res["state"], ham)
-4.758770482576472
>>> q.sampled_expectation(res["state"], ham, 1000, rng=0)
-4.804
```

## 6. Be honest about what this shows

This lesson does **not** show a quantum advantage. A classical computer with a
laptop solves this model to machine precision for n = 20 or more (exact
diagonalisation), and far beyond that with tensor networks. VQE is a way to learn
the *workflow* of a hybrid quantum-classical algorithm. Whether such algorithms
beat classical methods on problems that matter is an open research question, and
noise, shot cost and optimisation difficulties like the ones above are the reason.

### Where does a quantum advantage come from?

It is tempting to think a quantum computer is faster because it computes
`<psi|H|psi>` faster. It is not. If you already have the state vector, the classical
calculation is cheap (it is what `expectation` does). The hard part is *holding* the
state: n qubits have 2^n amplitudes, which is exactly the exponential wall of
lesson 1.

- **What a quantum computer provides** is the ability to prepare and manipulate
  such a state in n physical qubits. A circuit costs time proportional to its
  number of gates, not to 2^n, so for circuits that produce states too large for a
  classical simulator to store, it does in polynomial resources what a classical
  machine needs exponential resources for. The measurement is just the way to read
  something out.
- **What it does not provide** is a faster readout. Estimating an expectation value
  to precision `epsilon` takes about `1/epsilon^2` shots per Hamiltonian term, far
  worse than the exact inner product you get from a state vector. The advantage, if
  any, is only that you can reach states you could never write down.
- **For VQE specifically, an advantage is unproven.** Good classical methods exist,
  such as tensor networks (DMRG is excellent for 1D chains like ours), quantum Monte
  Carlo and coupled cluster, and the noise, shot-cost and optimisation issues above
  count against VQE.

The strongest evidence for speed-ups lies elsewhere:

| problem | expected speed-up | caveats |
|---------|-------------------|---------|
| Simulating quantum dynamics (time evolution) | exponential (believed) | probably the most natural application |
| Factoring (Shor) | exponential | uses the quantum Fourier transform and phase estimation (lesson 3) |
| Unstructured search (Grover) | quadratic | only quadratic |
| Ground-state energy by phase estimation | can beat VQE in principle | needs deep, error-corrected circuits and a good starting state |
| Linear systems (HHL) | exponential under assumptions | loading the data and reading out the answer can cancel the gain (lesson 4) |

So the benefit is better described as "efficiently preparing and manipulating states
with exponentially many amplitudes" than as "faster expectation values".

## 7. Exercises

1. **Correlators.** Work out `<ZZ>`, `<XX>`, `<YY>` for the Bell state by hand,
   then check with `expectation_pauli`. Why can't all three be `+1`?
2. **Measurement bases.** Prepare `|+i> = S H |0>`. Show `<Y> = 1` exactly, and that
   `sampled_expectation_pauli` returns it. Then remove the `S†` from the `Y` case
   in `pauli.py` and see what goes wrong.
3. **Shot noise.** For a random 3-qubit state estimate `<XYZ>` with 100, 10^4 and
   10^6 shots, 50 times each. Plot the standard deviation against shots.
4. **Phase diagram.** For n = 6, sweep `h` from 0 to 2 (J = 1). Plot the exact
   `E_0 / n` and the end-to-end VQE error. Where is VQE hardest (use several seeds; a single run
   is not conclusive), and why would you
   expect that?
5. **Order parameter.** Plot `<Z_i Z_{i+1}>` in the ground state against `h`.
6. **Change the ansatz.** Remove the CNOTs, so the ansatz is a product state. What
   error remains at n = 4? Then try a ring (`CNOT(n-1 -> 0)` added) or a final
   `RZ` layer.
7. **The 6-qubit plateau.** Is the 3-layer plateau a property of the ansatz or of
   the optimiser? Try other optimisers (`L-BFGS-B`, COBYLA), a different CNOT
   pattern, or random restarts over a wide range of initial angles.
8. **Gradient cost.** Count energy evaluations for parameter shift, finite
   differences and a gradient-free optimiser such as COBYLA at n = 4, 3 layers.
   Which wins in a simulator? Which would win on hardware, where each evaluation
   costs shots?
9. **Periodic chain.** Use `periodic=True`. Does the ground-state energy per spin
   change? Does the same ansatz still work?
10. **Classical versus quantum.** Run `examples/02b_classical_vs_quantum.py` for
   `-n 6` and several values of `--h`. For which `h` is the gap between the best
   product state and the quantum ground state largest? What does that suggest about
   where entanglement matters most?

## 8. How the code is tested

`tests/test_pauli.py` checks expectation values against known states (Bell
correlators, `|+>`, `|0>`), `apply_pauli_string` against explicit sparse matrices,
and the *sampled* estimator against the exact one within `5/sqrt(shots)`, which
catches a wrong basis rotation (the `YY` Bell test is deterministic).

`tests/test_ising_vqe.py` checks the Hamiltonian's limits (`h = 0` gives
`-J(n-1)`; `J = 0` gives `-h n`), that the exact ground state really is an
eigenvector, the **variational principle** (random parameters never give an
energy below `E_0`), parameter shift against finite differences, and that VQE
reaches the exact answer at n = 4 with monotonically decreasing energy.

Notice the pattern: every fast or clever piece is checked against a slow, obvious
one, or against a mathematical property that must hold.

## Next

Lesson 3 builds the quantum Fourier transform and phase estimation, the
subroutines behind most algorithms with a proven quantum speedup, and
sets up the linear solver of lesson 4.
