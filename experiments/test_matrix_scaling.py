
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd

from src.shifted_qr_deflation import shifted_qr_with_deflation
from src.matrix_generator import generate_symmetric_matrix


# Experiment settings
matrix_size = 30
seed = 42

tolerance = 1e-8
max_iterations = 25000

scaling_factors = [0.001, 1.0, 1000.0]

# Generate one base matrix
A = generate_symmetric_matrix(matrix_size, seed=seed)

results = []

for factor in scaling_factors:

    print(f"\nTesting scaling factor: {factor}")

    # Scale the original matrix
    scaled_A = factor * A

    # Reference eigenvalues
    reference = np.linalg.eigvalsh(scaled_A)

    # Run our algorithm
    eigenvalues, iterations, errors, converged = (
        shifted_qr_with_deflation(
            scaled_A,
            tolerance=tolerance,
            max_iterations=max_iterations
        )
    )

    eigenvalues = np.sort(eigenvalues)

    if converged:
        max_absolute_error = np.max(
            np.abs(eigenvalues - reference)
        )

        max_relative_error = (
            max_absolute_error /
            max(1.0, np.max(np.abs(reference)))
        )
    else:
        max_absolute_error = np.nan
        max_relative_error = np.nan

    results.append({
        "Scaling Factor": factor,
        "Iterations": iterations,
        "Converged": converged,
        "Max Absolute Error": max_absolute_error,
        "Max Relative Error": max_relative_error
    })

    print(f"Converged: {converged}")
    print(f"Iterations: {iterations}")
    print(f"Maximum absolute error: {max_absolute_error:.3e}")
    print(f"Maximum relative error: {max_relative_error:.3e}")


# Display results
df = pd.DataFrame(results)

print("\n========== MATRIX SCALING EXPERIMENT ==========")
print(df.to_string(index=False))


# Save results
output_path = ROOT_DIR / "results" / "matrix_scaling_results.csv"

output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print(f"\nResults saved to: {output_path}")
