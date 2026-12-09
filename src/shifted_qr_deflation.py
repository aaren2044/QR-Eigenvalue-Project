
import numpy as np

from src.shifted_qr_algorithm import wilkinson_shift
from src.qr_algorithm import off_diagonal_norm


def validate_inputs(A, tolerance, max_iterations):
    """
    Validate the matrix and algorithm parameters.
    """

    # Validate tolerance
    if (
        isinstance(tolerance, (bool, np.bool_))
        or not np.isscalar(tolerance)
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("Tolerance must be a finite positive number.")

    # Validate maximum iterations
    if (
        isinstance(max_iterations, (bool, np.bool_))
        or not isinstance(max_iterations, (int, np.integer))
        or max_iterations <= 0
    ):
        raise ValueError("max_iterations must be a positive integer.")

    # Check matrix dimensions before conversion
    A = np.asarray(A)

    if A.ndim != 2:
        raise ValueError("Input must be a two-dimensional matrix.")

    if A.shape[0] != A.shape[1]:
        raise ValueError("Input must be a square matrix.")

    if A.shape[0] == 0:
        raise ValueError("Input matrix must not be empty.")

    if np.iscomplexobj(A):
        raise ValueError("Input matrix must contain real values.")

    # Convert to floating-point and create a copy
    try:
        A = A.astype(float, copy=True)
    except (TypeError, ValueError):
        raise ValueError("Input matrix must contain valid numeric values.")

    # Reject NaN and infinity
    if not np.all(np.isfinite(A)):
        raise ValueError("Input matrix must contain only finite values.")

    # Check symmetry
    if not np.allclose(A, A.T):
        raise ValueError("Input matrix must be symmetric.")

    return A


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

    # Validate all inputs
    A = validate_inputs(A, tolerance, max_iterations)

    n = A.shape[0]
    active_size = n

    eigenvalues = []
    errors = []
    iterations = 0

    while active_size > 1:

        active_matrix = A[:active_size, :active_size]

        # Check whether the last row can be deflated
        if should_deflate(active_matrix, tolerance):
            eigenvalues.append(A[active_size - 1, active_size - 1])
            active_size -= 1
            continue

        # Stop if the iteration limit has been reached
        if iterations >= max_iterations:
            break

        # Calculate Wilkinson shift
        mu = wilkinson_shift(active_matrix)

        I = np.eye(active_size)

        # Perform shifted QR decomposition
        Q, R = np.linalg.qr(active_matrix - mu * I)

        A[:active_size, :active_size] = (
            R @ Q + mu * I
        )

        iterations += 1

        errors.append(
            off_diagonal_norm(A[:active_size, :active_size])
        )

    # Collect the final eigenvalue if one remains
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
