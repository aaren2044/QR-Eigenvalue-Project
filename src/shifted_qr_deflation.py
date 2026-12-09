import numpy as np

from src.shifted_qr_algorithm import wilkinson_shift
from src.qr_algorithm import off_diagonal_norm


def should_deflate(A, tolerance=1e-8):
    """
    Check whether the last row is sufficiently decoupled
    from the rest of the active symmetric matrix.
    """

    if A.shape[0] <= 1:
        return True

    last_row_off_diagonal = A[-1, :-1]

    coupling_norm = np.linalg.norm(last_row_off_diagonal)

    scale = max(1.0, np.linalg.norm(A, ord="fro"))

    threshold = tolerance * scale

    return coupling_norm <= threshold


def shifted_qr_with_deflation(
    A,
    tolerance=1e-8,
    max_iterations=25000
):
    """
    Shifted QR algorithm with dense-matrix deflation.
    """

    A = np.array(A, dtype=float, copy=True)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Input must be a square matrix.")

    if not np.allclose(A, A.T):
        raise ValueError("Input matrix must be symmetric.")

    if A.shape[0] == 0:
        raise ValueError("Input matrix must not be empty.")

    n = A.shape[0]
    active_size = n

    eigenvalues = []
    errors = []
    iterations = 0

    while active_size > 1:

        active_matrix = A[:active_size, :active_size]

        if should_deflate(active_matrix, tolerance):
            eigenvalues.append(A[active_size - 1, active_size - 1])
            active_size -= 1
            continue

        if iterations >= max_iterations:
            break

        mu = wilkinson_shift(active_matrix)

        I = np.eye(active_size)

        Q, R = np.linalg.qr(active_matrix - mu * I)

        A[:active_size, :active_size] = (
            R @ Q + mu * I
        )

        iterations += 1

        errors.append(
            off_diagonal_norm(A[:active_size, :active_size])
        )

    if active_size == 1:
        eigenvalues.append(A[0, 0])

    converged = (active_size == 1)

    if converged:
        eigenvalues = np.array(eigenvalues)
    else:
        eigenvalues = np.array(
            eigenvalues + list(np.diag(A[:active_size, :active_size]))
        )

    return eigenvalues, iterations, errors, converged
