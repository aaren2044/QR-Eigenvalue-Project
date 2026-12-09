
import numpy as np

from src.matrix_generator import generate_symmetric_matrix
from src.qr_algorithm import qr_algorithm
from src.shifted_qr_algorithm import shifted_qr_algorithm
from src.shifted_qr_deflation import shifted_qr_with_deflation

# Generate the same matrix used in previous experiments
A = generate_symmetric_matrix(50, seed=42)

reference = np.linalg.eigvalsh(A)

algorithms = [
    ("Unshifted QR", qr_algorithm),
    ("Shifted QR", shifted_qr_algorithm),
    ("Shifted QR + Deflation", shifted_qr_with_deflation)
]

print("\n========== 10x10 COMPARISON ==========")

for name, algorithm in algorithms:

    eigenvalues, iterations, errors, converged = algorithm(
        A,
        tolerance=1e-8,
        max_iterations=25000
    )

    eigenvalues = np.sort(eigenvalues)

    print(f"\n{name}")
    print("Converged:", converged)
    print("Iterations:", iterations)

    if converged:
        max_error = np.max(np.abs(eigenvalues - reference))
        print("Maximum eigenvalue error:", max_error)
    else:
        print("Maximum eigenvalue error: Not reported (not converged)")
