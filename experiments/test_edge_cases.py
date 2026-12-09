import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd

from src.shifted_qr_deflation import shifted_qr_with_deflation


# Experiment settings
tolerance = 1e-8
max_iterations = 25000


# Define four test matrices
test_matrices = {

    "Diagonal Matrix": np.array([
        [2.0, 0.0, 0.0],
        [0.0, 4.0, 0.0],
        [0.0, 0.0, 6.0]
    ]),

    "Repeated Eigenvalues": np.array([
        [3.0, 0.0, 0.0],
        [0.0, 3.0, 0.0],
        [0.0, 0.0, 7.0]
    ]),

    "Closely Spaced Eigenvalues": np.array([
        [2.0, 0.000001, 0.0],
        [0.000001, 2.00001, 0.0],
        [0.0, 0.0, 5.0]
    ]),

    "Block Diagonal Matrix": np.array([
        [4.0, 1.0, 0.0, 0.0],
        [1.0, 3.0, 0.0, 0.0],
        [0.0, 0.0, 8.0, 2.0],
        [0.0, 0.0, 2.0, 6.0]
    ])
}


results = []


for name, A in test_matrices.items():

    print(f"\nTesting: {name}")
    print("Input matrix:")
    print(A)

    # Reference eigenvalues
    reference = np.linalg.eigvalsh(A)

    # Run our implementation
    eigenvalues, iterations, errors, converged = (
        shifted_qr_with_deflation(
            A,
            tolerance=tolerance,
            max_iterations=max_iterations
        )
    )

    eigenvalues = np.sort(eigenvalues)

    # Calculate accuracy
    if converged:
        max_error = np.max(
            np.abs(eigenvalues - reference)
        )
    else:
        max_error = np.nan

    final_error = errors[-1] if errors else 0.0

    print("\nExpected eigenvalues:")
    print(reference)

    print("\nCalculated eigenvalues:")
    print(eigenvalues)

    print(f"\nIterations: {iterations}")
    print(f"Converged: {converged}")
    print(f"Maximum eigenvalue error: {max_error:.3e}")
    print(f"Final recorded off-diagonal norm: {final_error:.3e}")

    results.append({
        "Test Case": name,
        "Iterations": iterations,
        "Converged": converged,
        "Max Eigenvalue Error": max_error,
        "Final Error": final_error
    })


# Display summary
df = pd.DataFrame(results)

print("\n========== EDGE CASE TEST SUMMARY ==========")
print(df.to_string(index=False))


# Save results
output_path = ROOT_DIR / "results" / "edge_case_results.csv"

output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print(f"\nResults saved to: {output_path}")
