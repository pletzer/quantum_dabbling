"""qdab: a tiny statevector quantum simulator for learning."""
from .statevector import (
    State,
    zero_state, apply_gate, apply_controlled, probabilities, sample, to_vector,
    H, X, Y, Z, S, T, I2, RX, RY, RZ, CNOT_MATRIX,
)

__all__ = [
    "State",
    "zero_state", "apply_gate", "apply_controlled", "probabilities", "sample",
    "to_vector", "H", "X", "Y", "Z", "S", "T", "I2", "RX", "RY", "RZ",
    "CNOT_MATRIX",
]

# Lesson 2
from .pauli import (
    apply_pauli_string, expectation_pauli, expectation,
    sampled_expectation_pauli, sampled_expectation, hamiltonian_matrix,
)
from .ising import tfim_hamiltonian, exact_ground_state
from .vqe import ansatz, energy, parameter_shift_gradient, run_vqe

__all__ += [
    "apply_pauli_string", "expectation_pauli", "expectation",
    "sampled_expectation_pauli", "sampled_expectation", "hamiltonian_matrix",
    "tfim_hamiltonian", "exact_ground_state",
    "ansatz", "energy", "parameter_shift_gradient", "run_vqe",
]
