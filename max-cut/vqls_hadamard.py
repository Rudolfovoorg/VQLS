"""
vqls_hadamard.py -- Version 2: local cost from Hadamard tests with finite shots.

One ancilla + n system qubits. Each term is one circuit; only the ancilla is
measured, and <Z_ancilla> = Re <x| W |x>. Circuits run sequentially.

    beta_{l,l'}    = <x| P_l' P_l |x>                -> <psi|psi>
    delta^j_{l,l'} = <x| P_l' U Z_j U^dag P_l |x>    -> local-cost numerator

    python3 vqls_hadamard.py --data problem.npz --check
    python3 -u vqls_hadamard.py --data problem.npz --maxiter 100 --patience 30
"""
import argparse
import time
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

from vqls_core import VQLSProblem, check_theta, initial_theta, load_problem


def controlled_pauli(qc, label, anc, sysq):
    """Pauli string controlled by the ancilla (label[-1] acts on qubit 0)."""
    for q, ch in zip(sysq, reversed(label)):
        if ch == "X":
            qc.cx(anc, q)
        elif ch == "Y":
            qc.cy(anc, q)
        elif ch == "Z":
            qc.cz(anc, q)


class HadamardCost:
    """Builds every Hadamard-test circuit once; evaluate() binds theta and runs them."""

    def __init__(self, prob, with_imag=False):
        self.prob = prob
        self.c = np.array([t[0] for t in prob.terms])
        if not with_imag and np.max(np.abs(self.c.imag)) > 1e-12:
            raise ValueError("Real-only tests require real Pauli coefficients; use --with-imag for real nonsymmetric matrices")
        self.labels = [t[1] for t in prob.terms]
        # Shot-based Aer emulator, single thread, one circuit at a time.
        self.backend = AerSimulator(method="matrix_product_state",
                                    max_parallel_threads=1,
                                    max_parallel_experiments=1)
        # Decompose the state preparation once, then reuse it in every circuit.
        self.U_t = transpile(prob.U, basis_gates=["u", "cx"], optimization_level=1)
        self.Udg_t = self.U_t.inverse()

        n, L = prob.n, prob.L
        parts = (False, True) if with_imag else (False,)
        self.index, circuits = [], []            # index entry: (j, l, lp, imag); j = -1 for beta
        for l in range(L):                        # beta: diagonal is exactly 1, only l < l'
            for lp in range(l + 1, L):
                for imag in parts:
                    circuits.append(self._circuit(l, lp, None, imag))
                    self.index.append((-1, l, lp, imag))
        for j in range(n):                        # delta: l <= l'
            for l in range(L):
                for lp in range(l, L):
                    for imag in parts:
                        circuits.append(self._circuit(l, lp, j, imag))
                        self.index.append((j, l, lp, imag))
        self.circuits = transpile(circuits, self.backend, optimization_level=0)
        self.n_circuits = len(self.circuits)

    def _circuit(self, l, lp, j, imag):
        n = self.prob.n
        qc = QuantumCircuit(n + 1, 1)
        anc, sysq = n, list(range(n))
        qc.h(anc)
        if imag:
            qc.sdg(anc)
        qc.compose(self.prob.V, sysq, inplace=True)        # |x(theta)>, not controlled
        controlled_pauli(qc, self.labels[l], anc, sysq)
        if j is not None:                                   # U Z_j U^dag: only Z_j is controlled
            qc.compose(self.Udg_t, sysq, inplace=True)
            qc.cz(anc, j)
            qc.compose(self.U_t, sysq, inplace=True)
        controlled_pauli(qc, self.labels[lp], anc, sysq)
        qc.h(anc)
        qc.measure(anc, 0)
        return qc

    def check_circuits_exact(self, theta, atol=1e-10):
        """Validate individual Hadamard circuits without shot noise."""
        from qiskit.quantum_info import Statevector, SparsePauliOp

        x = self.prob.state(theta)
        n = self.prob.n
        PX = np.array([SparsePauliOp(label).to_matrix() @ x
                       for label in self.labels])
        Q = PX @ self.prob.Umat.conj()
        errors, beta_errors, delta_errors = [], [], []
        worst_term, max_error = None, -1.0
        for index, circuit in zip(self.index, self.circuits):
            j, l, lp, imag = index
            if j < 0:
                expected = np.vdot(PX[lp], PX[l])
            else:
                expected = np.vdot(Q[lp], self.prob.zsign[j] * Q[l])
            expected = expected.imag if imag else expected.real
            qc = circuit.assign_parameters(theta)
            qc = qc.remove_final_measurements(inplace=False)
            state = Statevector.from_instruction(qc)
            probs = state.probabilities(qargs=[n])
            error = float(abs(probs[0] - probs[1] - expected))
            errors.append(error)
            (beta_errors if j < 0 else delta_errors).append(error)
            if error > max_error:
                max_error, worst_term = error, index

        print("\nEXACT HADAMARD CIRCUIT VALIDATION")
        print("-" * 64)
        print(f"  Circuits checked   : {len(errors)}")
        print(f"  Beta circuits      : {len(beta_errors)}")
        print(f"  Delta circuits     : {len(delta_errors)}")
        print(f"  Max beta error     : {max(beta_errors, default=0.0):.6e}")
        print(f"  Max delta error    : {max(delta_errors, default=0.0):.6e}")
        print(f"  Mean circuit error : {np.mean(errors):.6e}")
        print(f"  Max circuit error  : {max_error:.6e}")
        print(f"  Worst term         : {worst_term}")
        print(f"  Tolerance          : {atol:.1e}")
        assert len(errors) == self.n_circuits, "Not all circuits were validated"
        assert max_error < atol, f"Hadamard circuit validation failed: {max_error:.6e}"
        print("  Validation         : PASSED")
        return {"max_error": max_error, "mean_error": float(np.mean(errors)),
                "circuits_checked": len(errors), "worst_term": worst_term}

    def evaluate(self, theta, shots, seed):
        """One measured local cost: bind theta, run all circuits, assemble C_L."""
        bound = [c.assign_parameters(theta) for c in self.circuits]
        result = self.backend.run(bound, shots=shots, seed_simulator=seed).result()
        counts = result.get_counts()
        if isinstance(counts, dict):
            counts = [counts]
        z = [(ct.get("0", 0) - ct.get("1", 0)) / shots for ct in counts]

        n, L, c = self.prob.n, self.prob.L, self.c
        B = np.eye(L, dtype=complex)
        D = np.zeros((n, L, L), dtype=complex)
        for (j, l, lp, imag), v in zip(self.index, z):
            target = B if j < 0 else D[j]
            target[l, lp] += 1j * v if imag else v
        upper = np.triu_indices(L, 1)
        lower = (upper[1], upper[0])
        B[lower] = np.conj(B[upper])
        psi_norm = float(np.real(c.conj() @ B.T @ c))
        loc = 0.0
        for j in range(n):
            D[j][lower] = np.conj(D[j][upper])
            loc += float(np.real(c.conj() @ D[j].T @ c))
        valid = psi_norm > 0
        CL = 0.5 - loc / (2 * n * psi_norm) if valid else 1.0
        return {"CL": CL, "psi_norm": psi_norm, "valid": valid,
                "n_circuits": self.n_circuits, "shots": self.n_circuits * shots}


def run_check(prob, cost, shots, repeats, theta=None):
    if theta is None:
        theta = check_theta(prob.n_params)
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (prob.n_params,):
        raise ValueError(f"Expected {prob.n_params} parameters, got shape {theta.shape}")
    if not np.all(np.isfinite(theta)):
        raise ValueError("Theta contains non-finite values")
    exact = prob.local_cost(theta)
    print(f"\nexact C_L at the check theta : {exact:.12e}")
    values, times = [], []
    for r in range(repeats):
        t0 = time.time()
        res = cost.evaluate(theta, shots, seed=1000 + r)
        times.append(time.time() - t0)
        values.append(res["CL"])
        print(f"  measured C_L (seed {1000 + r}) : {res['CL']:.8f}   "
              f"error = {res['CL'] - exact:+.5f}   ({times[-1]:.1f} s)")
    print(f"mean measured C_L            : {np.mean(values):.8f}")
    if repeats > 1:
        print(f"shot-noise std of C_L        : {np.std(values, ddof=1):.5f}")
    print(f"time per evaluation          : {np.mean(times):.1f} s")
    print(f"estimated time, 100 evals    : {100 * np.mean(times) / 60:.1f} min")




