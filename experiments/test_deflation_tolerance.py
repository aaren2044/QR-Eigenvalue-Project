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
seeds = [10, 20, 30, 40, 50]

tolerances = [1e-6, 1e-8, 1e-10, 1e-12]
max_iterations = 25000

results = []


for seed in seeds:

    print(f"\nTesting seed {seed}...")

    A = generate_symmetric_matrix(matrix_size, seed=seed)

    # Reference eigenvalues for accuracy comparison
    reference = np.linalg.eigvalsh(A)

    for tolerance in tolerances:

        eigenvalues, iterations, errors, converged = (
            shifted_qr_with_deflation(
                A,
                tolerance=tolerance,
                max_iterations=max_iterations
            )
        )

        eigenvalues = np.sort(eigenvalues)

        if converged:
            max_error = np.max(
                np.abs(eigenvalues - reference)
            )
        else:
            max_error = np.nan

        last_recorded_error = errors[-1] if errors else 0.0

        results.append({
            "Seed": seed,
            "Tolerance": tolerance,
            "Iterations": iterations,
            "Converged": converged,
            "Max Eigenvalue Error": max_error,
            "Last Recorded Off-Diagonal Norm": last_recorded_error
        })

        print(
            f"Tolerance: {tolerance:.0e} | "
            f"Iterations: {iterations} | "
            f"Converged: {converged} | "
            f"Max eigenvalue error: {max_error:.3e}"
        )


# Display complete results
df = pd.DataFrame(results)

print("\n========== DEFLATION TOLERANCE EXPERIMENT ==========")
print(df.to_string(index=False))


# Summarize results by tolerance
print("\n========== SUMMARY BY TOLERANCE ==========")

summary = df.groupby("Tolerance").agg({
    "Iterations": "median",
    "Converged": "sum",
    "Max Eigenvalue Error": "median"
})

print(summary)


# Save results
output_path = (
    ROOT_DIR / "results" / "deflation_tolerance_comparison.csv"
)

output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print(f"\nResults saved to: {output_path}")
