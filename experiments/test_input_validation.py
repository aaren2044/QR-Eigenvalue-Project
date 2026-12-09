
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np

from src.shifted_qr_deflation import shifted_qr_with_deflation


valid_matrix = np.array([
    [4.0, 1.0, 2.0],
    [1.0, 3.0, 0.0],
    [2.0, 0.0, 5.0]
])


test_cases = [
    ("Empty matrix", np.array([]), 1e-8, 100),
    ("Non-square matrix", np.array([[1, 2, 3], [4, 5, 6]]), 1e-8, 100),
    ("NaN matrix", np.array([[1.0, np.nan], [np.nan, 2.0]]), 1e-8, 100),
    ("Infinite matrix", np.array([[1.0, np.inf], [np.inf, 2.0]]), 1e-8, 100),
    ("Non-symmetric matrix", np.array([[1.0, 2.0], [0.0, 3.0]]), 1e-8, 100),
    ("Complex matrix", np.array([[1 + 2j, 0], [0, 3]]), 1e-8, 100),
    ("Zero tolerance", valid_matrix, 0, 100),
    ("Negative tolerance", valid_matrix, -1e-8, 100),
    ("Infinite tolerance", valid_matrix, np.inf, 100),
    ("Zero iterations", valid_matrix, 1e-8, 0),
    ("Negative iterations", valid_matrix, 1e-8, -10),
    ("Non-integer iterations", valid_matrix, 1e-8, 10.5)
]


print("========== INPUT VALIDATION TESTS ==========")

for name, matrix, tolerance, max_iterations in test_cases:

    try:
        shifted_qr_with_deflation(
            matrix,
            tolerance=tolerance,
            max_iterations=max_iterations
        )

        print(f"FAIL: {name} was accepted.")

    except ValueError as error:
        print(f"PASS: {name} rejected.")
        print(f"      Reason: {error}")


# Test a valid input
print("\n========== VALID INPUT TEST ==========")

eigenvalues, iterations, errors, converged = (
    shifted_qr_with_deflation(valid_matrix)
)

print("Eigenvalues:", np.sort(eigenvalues))
print("Iterations:", iterations)
print("Converged:", converged)
