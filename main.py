import numpy as np
from src.qr_algorithm import qr_step, off_diagonal_norm

A = np.array([
    [2.0, 1.0],
    [1.0, 2.0]
])

print("Original Matrix:")
print(A)

A_new = qr_step(A)

print("\nMatrix after one QR iteration:")
print(A_new)

print("\nOff-diagonal error:")
print(off_diagonal_norm(A_new))