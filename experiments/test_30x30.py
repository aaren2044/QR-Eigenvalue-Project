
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


seeds = [10, 20, 30, 40, 50]

results = []

algorithms = [
    ("Unshifted QR", qr_algorithm),
    ("Shifted QR", shifted_qr_algorithm),
    ("Shifted QR + Deflation", shifted_qr_with_deflation)
]


for seed in seeds:

    print(f"\nTesting seed {seed}...")

    A = generate_symmetric_matrix(30, seed=seed)

    reference = np.linalg.eigvalsh(A)

    for name, algorithm in algorithms:

        start = time.perf_counter()

        eigenvalues, iterations, errors, converged = algorithm(
            A,
            tolerance=1e-8,
            max_iterations=25000
        )

        execution_time = time.perf_counter() - start

        eigenvalues = np.sort(eigenvalues)

        if converged:
            max_error = np.max(np.abs(eigenvalues - reference))
        else:
            max_error = np.nan

        results.append({
            "Seed": seed,
            "Algorithm": name,
            "Iterations": iterations,
            "Converged": converged,
            "Execution Time": execution_time,
            "Final Error": errors[-1] if errors else 0.0,
            "Max Eigenvalue Error": max_error
        })


df = pd.DataFrame(results)

print("\n========== 30x30 MULTIPLE SEED EXPERIMENT ==========")

print(df.to_string(index=False))

print("\nMedian results by algorithm:")

print(
    df.groupby("Algorithm")[
        ["Iterations", "Execution Time"]
    ].median()
)

# Save results
output_path = ROOT_DIR / "results" / "30x30_deflation_comparison.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print(f"\nResults saved to: {output_path}")
