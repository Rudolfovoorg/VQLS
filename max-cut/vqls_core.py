"""
vqls_core.py -- shared parts of the two basic VQLS versions.
    A x = b,  |b> = U|0>,  |x(theta)> = V(theta)|0>,  |psi> = A|x>
    Local cost  C_L = 1/2 - 1/(2n) * sum_j <psi| U Z_j U^dag |psi> / <psi|psi>
Conventions are the same as in the older vqls_cost.py.
"""
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from vqls_ansatz import make_ansatz
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector


def load_problem(path):
    """Read A and b (plus dataset name) from an .npz file."""
    with np.load(path, allow_pickle=False) as d:
        A, b = d["A"], d["b"]
        meta = {"name": Path(path).stem}
    return A, b, meta


def min_layers(n):
    """Smallest layer count with n*(layers+1) >= 2^n - 1 parameters."""
    return -(-(2**n - 1) // n) - 1


def initial_theta(n_params, seed=11):
    """Starting angles: small values near zero."""
    return np.random.default_rng(seed).normal(0, 0.1, n_params)


def check_theta(n_params):
    """Fixed test angles for reproducible checks."""
    return np.random.default_rng(42).normal(0, 0.1, n_params)


class VQLSProblem:
    def __init__(self, A, b, layers=None, meta=None):
        A, b = np.asarray(A), np.asarray(b)
        if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
            raise ValueError("A must be a nonempty square matrix")
        N = A.shape[0]
        if b.shape != (N,):
            raise ValueError("b must be a vector matching A")
        if not np.all(np.isfinite(A)) or not np.all(np.isfinite(b)):
            raise ValueError("A and b must be finite")
        if np.any(np.imag(A) != 0) or np.any(np.imag(b) != 0):
            raise ValueError("The real Ry solver requires real A and b")
        A, b = A.real.astype(float), b.real.astype(float)
        if np.linalg.matrix_rank(A) != N:
            raise ValueError("A must be numerically nonsingular")
        self.original_size = N
        n = max(1, (N - 1).bit_length())
        if 2**n != N:
            Ap = np.eye(2**n)
            Ap[:N, :N] = A
            bp = np.zeros(2**n)
            bp[:N] = b
            A, b = Ap, bp
        self.scale = np.linalg.norm(A, 2)
        self.b_norm = np.linalg.norm(b)
        if not np.isfinite(self.b_norm) or self.b_norm == 0:
            raise ValueError("b must have finite nonzero norm")
        self.A = (A / self.scale).astype(complex)
        self.b = (b / self.b_norm).astype(complex)
        self.n = n
        self.meta = meta or {}

        # Ansatz V(theta) and state preparation U|0> = |b>.
        self.layers = min_layers(n) if layers is None else layers
        self.ansatz = "original"
        self.V = make_ansatz(n, self.layers)
        self.n_params = self.V.num_parameters
        self.U = QuantumCircuit(n, name="U")
        self.U.append(StatePreparation(self.b), range(n))
        self.Umat = np.array(Operator(self.U).data)

        # For the exact cost: phi = U^dag A x, and sum_j Z_j is diagonal
        # with entries n - 2*(number of 1 bits).
        self.UdagA = self.Umat.conj().T @ self.A
        k = np.arange(2**n)
        self.zsign = np.array([1 - 2 * ((k >> j) & 1) for j in range(n)])
        self.zsum = self.zsign.sum(axis=0)
        self._terms = None

    # ---- Pauli decomposition A = sum_l c_l P_l (needed for Hadamard tests) ----
    @property
    def terms(self):
        if self._terms is None:

            # Decompose the normalized matrix into Pauli operators.
            op = SparsePauliOp.from_operator(
                self.A,
                atol=1e-12,
                rtol=0.0
            ).simplify(
                atol=1e-12,
                rtol=0.0
            )

            terms = [
                (complex(c), p.to_label())
                for c, p in zip(op.coeffs, op.paulis)
            ]

            # Verify canonical Pauli labels.
            assert all(
                set(label) <= set("IXYZ")
                for _, label in terms
            ), "Unexpected Pauli phase"
    
            # Reconstruct A from the actual stored terms.
            reconstructed = SparsePauliOp.from_list([
                (label, coeff)
                for coeff, label in terms
            ]).to_matrix()
    
            # Verify decomposition accuracy.
            error = np.linalg.norm(
                self.A - reconstructed, ord="fro"
            )
    
            print(f"Pauli reconstruction error: {error:.3e}")
    
            assert np.allclose(
                self.A,
                reconstructed,
                atol=1e-12,
                rtol=0.0
            ), "Pauli decomposition reconstruction failed"
    
            self._terms = terms

        return self._terms

    @property
    def L(self):
        return len(self.terms)

    def hadamard_circuit_counts(self):
        """(real + imaginary parts, real parts only) per local-cost evaluation."""
        L, n = self.L, self.n
        full = L * (L - 1) + n * L * (L + 1)
        return full, full // 2

    # ---- exact quantities from the statevector ----
    def state(self, theta):
        return Statevector(self.V.assign_parameters(theta)).data

    def local_cost(self, theta=None, x=None):
        """Exact C_L. No sampling."""
        if x is None:
            x = self.state(theta)
        p = np.abs(self.UdagA @ x) ** 2
        return 0.5 - float(p @ self.zsum) / (2 * self.n * float(p.sum()))

    def x_true(self):
        x = np.linalg.solve(self.A, self.b)
        return x / np.linalg.norm(x)

    def hadamard_terms_exact(self, theta):
        """Every beta and delta term of the Hadamard-test formulation, computed
        exactly. Returns the assembled cost and imaginary-part diagnostics.
        Real-only measurement requires real Pauli coefficients, not real terms."""
        x = self.state(theta)
        c = np.array([t[0] for t in self.terms])
        PX = np.array([SparsePauliOp(lab).to_matrix(sparse=True) @ x
                       for _, lab in self.terms])            # row l = P_l x
        beta = PX.conj() @ PX.T                               # <P_l' x | P_l x>
        psi_norm = np.real(c.conj() @ beta @ c)
        Q = PX @ self.Umat.conj()                             # row l = U^dag P_l x
        loc, max_im_delta = 0.0, 0.0
        for j in range(self.n):
            delta = (Q.conj() * self.zsign[j]) @ Q.T
            loc += np.real(c.conj() @ delta @ c)
            max_im_delta = max(max_im_delta, float(np.abs(delta.imag).max()))
        return {
            "CL": 0.5 - loc / (2 * self.n * psi_norm),
            "max_imag_beta": float(np.abs(beta.imag).max()),
            "max_imag_delta": max_im_delta,
            "max_imag_coeff": float(np.abs(c.imag).max()),
        }

    # ---- final report, identical for both versions ----
    def report(self, theta):
        """Generic VQLS solution and accuracy report."""

        # Normalized variational quantum state.
        x = self.state(theta)
        psi = self.A @ x

        # Cost quantities.
        nrm = np.vdot(psi, psi).real
        ov = np.vdot(psi, self.b)

        CL = self.local_cost(x=x)
        CG = 1 - abs(ov)**2 / nrm

        # Optimal least-squares scaling.
        alpha = ov / nrm

        # Relative residual.
        residual = np.linalg.norm(alpha * psi - self.b)

        # Exact solution of the normalized system.
        xt = self.x_true()

        # Quantum-state fidelity.
        fidelity = abs(np.vdot(xt, x))**2

        # Recover the original classical solution.
        x_recovered = (
            alpha * x * self.b_norm / self.scale
        )

        # Exact classical reference solution.
        x_exact = (
            np.linalg.solve(self.A, self.b)
            * self.b_norm / self.scale
        )

        # Remove padding introduced internally by VQLS.
        x_recovered = x_recovered[:self.original_size]
        x_exact = x_exact[:self.original_size]

        # Remove negligible numerical imaginary components.
        x_recovered = np.real_if_close(x_recovered)
        x_exact = np.real_if_close(x_exact)

        # Generic solution accuracy.
        error = x_recovered - x_exact

        relative_error = (
            np.linalg.norm(error)
            / np.linalg.norm(x_exact)
        )

        max_error = np.max(np.abs(error))

        print("\n" + "=" * 64)
        print("FINAL REPORT")
        print("=" * 64)

        print(f"  C_L (exact)             : {CL:.6e}")
        print(f"  C_G (exact)             : {CG:.6e}")
        print(f"  Fidelity                : {fidelity:.10f}")
        print(f"  Relative residual       : {residual:.6e}")
        print(f"  Relative solution error : {relative_error:.6e}")
        print(f"  Maximum solution error  : {max_error:.6e}")

        if self.original_size <= 16:
            print("\nRecovered solution:")
            print(x_recovered)

            print("\nExact classical solution:")
            print(x_exact)

        return {
            "CL": float(CL),
            "CG": float(CG),
            "fidelity": float(fidelity),
            "residual": float(residual),
            "relative_error": float(relative_error),
            "max_error": float(max_error),
            "x_recovered": x_recovered,
            "x_exact": x_exact,
        }



