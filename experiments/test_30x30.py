import sys
from pathlib import Path

# Add project root to Python import path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import time

from src.qr_algorithm import qr_algorithm
from src.shifted_qr_algorithm import shifted_qr_algorithm
from src.matrix_generator import generate_symmetric_matrix


seeds = [10, 20, 30, 40, 50]

results = []

for seed in seeds:

    print(f"\nTesting seed {seed}...")

    A = generate_symmetric_matrix(30, seed=seed)

    for name, algorithm in [
        ("Unshifted QR", qr_algorithm),
        ("Shifted QR", shifted_qr_algorithm)
    ]:

        start = time.perf_counter()

        eigenvalues, iterations, errors, converged = algorithm(
            A,
            tolerance=1e-8,
            max_iterations=25000
        )

        execution_time = time.perf_counter() - start

        results.append({
            "Seed": seed,
            "Algorithm": name,
            "Iterations": iterations,
            "Converged": converged,
            "Execution Time": execution_time,
            "Final Error": errors[-1]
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
