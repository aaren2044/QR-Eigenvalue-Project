import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

from src.qr_algorithm import qr_algorithm
from src.matrix_generator import generate_symmetric_matrix


# Matrix sizes to experiment with
matrix_sizes = [5, 10, 20, 30, 50]

# Number of repetitions for timing
repeats = 5

# Store experiment results
results = []


for size in matrix_sizes:

    print(f"\nRunning experiment for {size}x{size} matrix...")

    # Generate a symmetric matrix
    A = generate_symmetric_matrix(size, seed=42)

    # NumPy reference eigenvalues (not included in timing)
    reference = np.linalg.eigvalsh(A)

    execution_times = []

    # Run the QR algorithm multiple times
    for _ in range(repeats):

        start_time = time.perf_counter()

        eigenvalues, iterations, errors, converged = qr_algorithm(A)

        end_time = time.perf_counter()

        execution_times.append(end_time - start_time)

    # Sort eigenvalues for comparison
    eigenvalues = np.sort(eigenvalues)

    # Calculate median execution time
    median_time = np.median(execution_times)

    # Calculate maximum absolute error
    max_error = np.max(np.abs(eigenvalues - reference))

    # Store results
    results.append({
        "Matrix Size": size,
        "Iterations": iterations,
        "Converged": converged,
        "Execution Time (seconds)": median_time,
        "Final Off-Diagonal Error": errors[-1],
        "Maximum Eigenvalue Error": max_error
    })


# Convert results into a DataFrame
results_df = pd.DataFrame(results)


# Display results
print("\n========== EXPERIMENT RESULTS ==========")

print(results_df.to_string(index=False))


# Plot execution time
plt.figure(figsize=(8, 5))

plt.plot(
    results_df["Matrix Size"],
    results_df["Execution Time (seconds)"],
    marker="o"
)

plt.xlabel("Matrix Dimension (n)")
plt.ylabel("Execution Time (seconds)")
plt.title("QR Algorithm: Execution Time vs Matrix Size")

plt.grid(True)
plt.tight_layout()
plt.show()


# Plot number of iterations
plt.figure(figsize=(8, 5))

plt.plot(
    results_df["Matrix Size"],
    results_df["Iterations"],
    marker="o"
)

plt.xlabel("Matrix Dimension (n)")
plt.ylabel("Number of Iterations")
plt.title("QR Algorithm: Iterations vs Matrix Size")

plt.grid(True)
plt.tight_layout()
plt.show()


# Save experiment results
results_df.to_csv("results/matrix_size_experiment.csv", index=False)

print("\nResults saved to results/matrix_size_experiment.csv")