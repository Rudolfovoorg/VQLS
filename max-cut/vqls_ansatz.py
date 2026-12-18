"""Original real Ry/CNOT ladder ansatz."""
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector


def make_ansatz(n, layers):
    if n < 1 or layers < 0:
        raise ValueError("Require n >= 1 and layers >= 0")
    theta = ParameterVector("t", n * (layers + 1))
    qc = QuantumCircuit(n, name="V")
    for layer in range(layers + 1):
        if layer:
            for q in range(n - 1):
                qc.cx(q, q + 1)
        for q in range(n):
            qc.ry(theta[layer * n + q], q)
    return qc
