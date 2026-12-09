
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import time

from src.qr_algorithm import qr_algorithm
from src.shifted_qr_algorithm import shifted_qr_algorithm
from src.shifted_qr_deflation import shifted_qr_with_deflation
from src.matrix_generator import generate_symmetric_matrix


# Experiment settings
matrix_size = 30
seeds = [10, 20, 30, 40, 50]

tolerance = 1e-8
max_iterations = 25000
repeats = 3

results = []

algorithms = [
    ("Unshifted QR", qr_algorithm),
    ("Shifted QR", shifted_qr_algorithm),
    ("Shifted QR + Deflation", shifted_qr_with_deflation)
]


for seed in seeds:

    print(f"\nTesting seed {seed}...")

    A = generate_symmetric_matrix(matrix_size, seed=seed)

    reference = np.linalg.eigvalsh(A)

    for name, algorithm in algorithms:

        execution_times = []

        # Run each algorithm multiple times
        for run in range(repeats):

            start = time.perf_counter()

            eigenvalues, iterations, errors, converged = algorithm(
                A,
                tolerance=tolerance,
                max_iterations=max_iterations
            )

            end = time.perf_counter()

            execution_times.append(end - start)

        # Sort eigenvalues for comparison
        eigenvalues = np.sort(eigenvalues)

        # Calculate accuracy only if the algorithm converged
        if converged:
            max_error = np.max(np.abs(eigenvalues - reference))
        else:
            max_error = np.nan

        median_time = np.median(execution_times)

        results.append({
            "Seed": seed,
            "Algorithm": name,
            "Iterations": iterations,
            "Converged": converged,
            "Median Execution Time": median_time,
            "Min Execution Time": np.min(execution_times),
            "Max Eigenvalue Error": max_error,
            "Final Error": errors[-1] if errors else 0.0
        })

        print(
            f"{name}: "
            f"{iterations} iterations | "
            f"Converged: {converged} | "
            f"Median time: {median_time:.6f}s"
        )


# Convert results into a DataFrame
df = pd.DataFrame(results)

print("\n========== 30x30 MULTIPLE SEED BENCHMARK ==========")

print(df.to_string(index=False))


# Calculate median performance across seeds
print("\n========== OVERALL MEDIAN RESULTS ==========")

summary = df.groupby("Algorithm").agg({
    "Iterations": "median",
    "Median Execution Time": "median",
    "Converged": "sum"
})

print(summary)


# Save results
output_path = ROOT_DIR / "results" / "30x30_deflation_benchmark.csv"

output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print(f"\nResults saved to: {output_path}")
