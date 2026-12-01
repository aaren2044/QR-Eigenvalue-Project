
import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt

from src.qr_algorithm import qr_algorithm
from src.shifted_qr_algorithm import shifted_qr_algorithm
from src.matrix_generator import generate_symmetric_matrix


matrix_sizes = [5, 10, 20, 30, 50]

repeats = 5
max_iterations = 25000
tolerance = 1e-8

results = []


for size in matrix_sizes:

    print(f"\nRunning {size}x{size} experiment...")

    A = generate_symmetric_matrix(size, seed=42)

    reference = np.linalg.eigvalsh(A)

    for algorithm_name, algorithm in [
        ("Unshifted QR", qr_algorithm),
        ("Shifted QR", shifted_qr_algorithm)
    ]:

        execution_times = []

        for _ in range(repeats):

            start = time.perf_counter()

            eigenvalues, iterations, errors, converged = algorithm(
                A,
                tolerance=tolerance,
                max_iterations=max_iterations
            )

            end = time.perf_counter()

            execution_times.append(end - start)

        eigenvalues = np.sort(eigenvalues)

        median_time = np.median(execution_times)

        if converged:
            max_error = np.max(np.abs(eigenvalues - reference))
        else:
            max_error = np.nan

        results.append({
            "Matrix Size": size,
            "Algorithm": algorithm_name,
            "Iterations": iterations,
            "Converged": converged,
            "Execution Time (seconds)": median_time,
            "Final Off-Diagonal Error": errors[-1],
            "Maximum Eigenvalue Error": max_error
        })


results_df = pd.DataFrame(results)

print("\n========== QR ALGORITHM COMPARISON ==========")

print(results_df.to_string(index=False))


results_df.to_csv(
    "results/qr_algorithm_comparison.csv",
    index=False
)


# Execution time comparison
plt.figure(figsize=(9, 5))

for name in ["Unshifted QR", "Shifted QR"]:

    subset = results_df[results_df["Algorithm"] == name]

    plt.plot(
        subset["Matrix Size"],
        subset["Execution Time (seconds)"],
        marker="o",
        label=name
    )

plt.xlabel("Matrix Dimension")
plt.ylabel("Execution Time (seconds)")
plt.title("Unshifted vs Shifted QR: Execution Time")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# Iteration comparison
plt.figure(figsize=(9, 5))

for name in ["Unshifted QR", "Shifted QR"]:

    subset = results_df[results_df["Algorithm"] == name]

    plt.plot(
        subset["Matrix Size"],
        subset["Iterations"],
        marker="o",
        label=name
    )

plt.xlabel("Matrix Dimension")
plt.ylabel("Number of Iterations")
plt.title("Unshifted vs Shifted QR: Iterations")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


print("\nResults saved to results/qr_algorithm_comparison.csv")
