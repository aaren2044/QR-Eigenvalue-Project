import numpy as np
from src.qr_algorithm import qr_algorithm
from src.matrix_generator import generate_symmetric_matrix
import matplotlib.pyplot as plt

# A = np.array([
#     [2.0, 1.0],
#     [1.0, 2.0]
# ])

# A = np.array([
#     [4.0, 1.0, 2.0],
#     [1.0, 3.0, 0.0],
#     [2.0, 0.0, 5.0]
# ])

A = generate_symmetric_matrix(5, seed=42)

print("Original Matrix:")
print(A)

# Run our QR algorithm
eigenvalues, iterations, errors = qr_algorithm(A)

print("\nCalculated Eigenvalues:")
print(np.sort(eigenvalues))

print("\nNumber of Iterations:")
print(iterations)

print("\nFinal Off-Diagonal Error:")
print(errors[-1])

# Compare against NumPy
reference = np.linalg.eigvalsh(A)

print("\nNumPy Reference Eigenvalues:")
print(reference)

print("\nMaximum Absolute Error:")
print(np.max(np.abs(np.sort(eigenvalues) - reference)))

iterations_range = range(1, len(errors) + 1)

plt.figure(figsize=(8, 5))
plt.plot(iterations_range, errors)
plt.yscale("log")
plt.xlabel("Iteration")
plt.ylabel("Off-Diagonal Frobenius Norm")
plt.title("QR Algorithm Convergence")
plt.grid(True)
plt.show()