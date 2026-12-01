import numpy as np
from src.qr_algorithm import qr_step

A = np.array([
    [2.0, 1.0],
    [1.0, 2.0]
])

print("Original Matrix:")
print(A)

# Perform one QR iteration
A_new = qr_step(A)

print("\nMatrix after one QR iteration:")
print(A_new)

# Verify eigenvalues are preserved
original_eigenvalues = np.linalg.eigvalsh(A)
new_eigenvalues = np.linalg.eigvalsh(A_new)

print("\nOriginal Eigenvalues:")
print(original_eigenvalues)

print("\nNew Eigenvalues:")
print(new_eigenvalues)