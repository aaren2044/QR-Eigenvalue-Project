
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.qr_algorithm import qr_algorithm
from src.shifted_qr_algorithm import shifted_qr_algorithm
from src.shifted_qr_deflation import shifted_qr_with_deflation
from src.matrix_generator import generate_symmetric_matrix


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent

RESULTS_DIR = ROOT_DIR / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"

RESULTS_DIR.mkdir(exist_ok=True)
GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

MATRIX_SIZES = [5, 10, 20, 30, 50]

SEED = 42
TOLERANCE = 1e-8
MAX_ITERATIONS = 25000
REPEATS = 3

TOLERANCE_SEEDS = [10, 20, 30, 40, 50]
TOLERANCES = [1e-6, 1e-8, 1e-10, 1e-12]

ALGORITHMS = [
    ("Unshifted QR", qr_algorithm),
    ("Shifted QR", shifted_qr_algorithm),
    ("Shifted QR + Deflation", shifted_qr_with_deflation)
]


# ============================================================
# 2. MAIN ALGORITHM COMPARISON
# ============================================================

def run_algorithm_comparison():

    print("\n" + "=" * 65)
    print("             QR EIGENVALUE ALGORITHM COMPARISON")
    print("=" * 65)

    results = []

    for size in MATRIX_SIZES:

        print(f"\nTesting matrix size: {size}x{size}")

        # Generate one symmetric matrix for all algorithms
        A = generate_symmetric_matrix(size, seed=SEED)

        # Reference eigenvalues (validation only)
        reference = np.linalg.eigvalsh(A)

        for algorithm_name, algorithm in ALGORITHMS:

            execution_times = []

            eigenvalues = None
            iterations = None
            errors = None
            converged = None

            # Repeat execution for more reliable timing
            for run in range(REPEATS):

                start = time.perf_counter()

                eigenvalues, iterations, errors, converged = (
                    algorithm(
                        A,
                        tolerance=TOLERANCE,
                        max_iterations=MAX_ITERATIONS
                    )
                )

                end = time.perf_counter()

                execution_times.append(end - start)

            # Sort eigenvalues before comparison
            eigenvalues = np.sort(eigenvalues)

            # Calculate accuracy only after convergence
            if converged:
                max_error = np.max(
                    np.abs(eigenvalues - reference)
                )
            else:
                max_error = np.nan

            median_time = np.median(execution_times)

            final_error = errors[-1] if errors else 0.0

            results.append({
                "Matrix Size": size,
                "Algorithm": algorithm_name,
                "Iterations": iterations,
                "Converged": converged,
                "Median Runtime (s)": median_time,
                "Min Runtime (s)": np.min(execution_times),
                "Max Eigenvalue Error": max_error,
                "Final Off-Diagonal Norm": final_error
            })

            print(
                f"  {algorithm_name:<25} "
                f"Iterations: {iterations:<6} "
                f"Converged: {str(converged):<5} "
                f"Time: {median_time:.6f}s"
            )

    df = pd.DataFrame(results)

    output_path = RESULTS_DIR / "final_algorithm_comparison.csv"

    df.to_csv(output_path, index=False)

    print("\n========== COMPLETE COMPARISON TABLE ==========")
    print(df.to_string(index=False))

    # Overall summary
    summary = df.groupby("Algorithm").agg({
        "Iterations": "median",
        "Median Runtime (s)": "median",
        "Converged": "sum"
    })

    print("\n========== OVERALL SUMMARY ==========")
    print(summary)

    print(f"\nComparison CSV saved to: {output_path}")

    return df


# ============================================================
# 3. TOLERANCE SENSITIVITY EXPERIMENT
# ============================================================

def run_tolerance_experiment():

    print("\n" + "=" * 65)
    print("                 DEFLATION TOLERANCE EXPERIMENT")
    print("=" * 65)

    results = []

    for seed in TOLERANCE_SEEDS:

        print(f"\nTesting seed: {seed}")

        A = generate_symmetric_matrix(30, seed=seed)

        reference = np.linalg.eigvalsh(A)

        for tolerance in TOLERANCES:

            eigenvalues, iterations, errors, converged = (
                shifted_qr_with_deflation(
                    A,
                    tolerance=tolerance,
                    max_iterations=MAX_ITERATIONS
                )
            )

            eigenvalues = np.sort(eigenvalues)

            if converged:
                max_error = np.max(
                    np.abs(eigenvalues - reference)
                )
            else:
                max_error = np.nan

            results.append({
                "Seed": seed,
                "Tolerance": tolerance,
                "Iterations": iterations,
                "Converged": converged,
                "Max Eigenvalue Error": max_error
            })

            print(
                f"  Tolerance: {tolerance:.0e} | "
                f"Iterations: {iterations} | "
                f"Converged: {converged} | "
                f"Error: {max_error:.3e}"
            )

    df = pd.DataFrame(results)

    output_path = RESULTS_DIR / "final_tolerance_comparison.csv"

    df.to_csv(output_path, index=False)

    print("\n========== TOLERANCE SUMMARY ==========")

    summary = df.groupby("Tolerance").agg({
        "Iterations": "median",
        "Converged": "sum",
        "Max Eigenvalue Error": "median"
    })

    print(summary)

    print(f"\nTolerance CSV saved to: {output_path}")

    return df


# ============================================================
# 4. GRAPH GENERATION
# ============================================================

def generate_comparison_graphs(df):

    print("\nGenerating comparison graphs...")

    algorithms = [name for name, _ in ALGORITHMS]

    # --------------------------------------------------------
    # Graph 1: Runtime comparison
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    for algorithm in algorithms:

        subset = df[df["Algorithm"] == algorithm]

        plt.plot(
            subset["Matrix Size"],
            subset["Median Runtime (s)"],
            marker="o",
            label=algorithm
        )

    plt.xlabel("Matrix Size (n x n)")
    plt.ylabel("Median Execution Time (seconds)")
    plt.title("Runtime Comparison of QR Algorithms")
    plt.xticks(MATRIX_SIZES)
    plt.yscale("log")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(GRAPHS_DIR / "runtime_comparison.png", dpi=300)
    plt.close()

    # --------------------------------------------------------
    # Graph 2: Iteration comparison
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    for algorithm in algorithms:

        subset = df[df["Algorithm"] == algorithm]

        plt.plot(
            subset["Matrix Size"],
            subset["Iterations"],
            marker="o",
            label=algorithm
        )

    plt.xlabel("Matrix Size (n x n)")
    plt.ylabel("Number of QR Iterations")
    plt.title("Iteration Comparison of QR Algorithms")
    plt.xticks(MATRIX_SIZES)
    plt.yscale("log")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(GRAPHS_DIR / "iteration_comparison.png", dpi=300)
    plt.close()

    # --------------------------------------------------------
    # Graph 3: Eigenvalue accuracy
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    for algorithm in algorithms:

        subset = df[df["Algorithm"] == algorithm]

        # Non-converged runs have NaN accuracy
        valid = subset.dropna(subset=["Max Eigenvalue Error"])

        plt.plot(
            valid["Matrix Size"],
            valid["Max Eigenvalue Error"],
            marker="o",
            label=algorithm
        )

    plt.xlabel("Matrix Size (n x n)")
    plt.ylabel("Maximum Absolute Eigenvalue Error")
    plt.title("Eigenvalue Accuracy Comparison")
    plt.xticks(MATRIX_SIZES)
    plt.yscale("log")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(GRAPHS_DIR / "accuracy_comparison.png", dpi=300)
    plt.close()

    print("Algorithm comparison graphs generated.")


def generate_tolerance_graphs(df):

    print("Generating tolerance sensitivity graphs...")

    summary = df.groupby("Tolerance").agg({
        "Iterations": "median",
        "Max Eigenvalue Error": "median"
    }).reset_index()

    # --------------------------------------------------------
    # Graph 4: Tolerance vs iterations
    # --------------------------------------------------------

    plt.figure(figsize=(9, 6))

    plt.plot(
        summary["Tolerance"],
        summary["Iterations"],
        marker="o"
    )

    plt.xscale("log")
    plt.xlabel("Deflation Tolerance")
    plt.ylabel("Median QR Iterations")
    plt.title("Effect of Deflation Tolerance on Iterations")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(GRAPHS_DIR / "tolerance_iterations.png", dpi=300)
    plt.close()

    # --------------------------------------------------------
    # Graph 5: Tolerance vs accuracy
    # --------------------------------------------------------

    plt.figure(figsize=(9, 6))

    plt.plot(
        summary["Tolerance"],
        summary["Max Eigenvalue Error"],
        marker="o"
    )

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Deflation Tolerance")
    plt.ylabel("Median Maximum Eigenvalue Error")
    plt.title("Effect of Deflation Tolerance on Accuracy")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(GRAPHS_DIR / "tolerance_accuracy.png", dpi=300)
    plt.close()

    print("Tolerance sensitivity graphs generated.")


# ============================================================
# 5. MAIN EXECUTION
# ============================================================

def main():

    print("\nQR EIGENVALUE PROJECT")
    print("Final experimental pipeline")

    comparison_df = run_algorithm_comparison()

    tolerance_df = run_tolerance_experiment()

    generate_comparison_graphs(comparison_df)

    generate_tolerance_graphs(tolerance_df)

    print("\n" + "=" * 65)
    print("                 EXPERIMENTS COMPLETED")
    print("=" * 65)

    print(f"\nAll CSV files saved in: {RESULTS_DIR}")
    print(f"All graphs saved in: {GRAPHS_DIR}")

    print("\nGenerated graphs:")
    print("1. runtime_comparison.png")
    print("2. iteration_comparison.png")
    print("3. accuracy_comparison.png")
    print("4. tolerance_iterations.png")
    print("5. tolerance_accuracy.png")


if __name__ == "__main__":
    main()
