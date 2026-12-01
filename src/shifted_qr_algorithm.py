import numpy as np
from src.qr_algorithm import off_diagonal_norm
def wilkinson_shift(A):
    """
    Calculate the Wilkinson shift using the
    bottom-right 2x2 block of a symmetric matrix.
    """

    a = A[-2, -2]
    b = A[-2, -1]
    d = A[-1, -1]

    delta = (a - d) / 2

    if delta == 0:
        sign = 1.0
    else:
        sign = np.sign(delta)

    denominator = delta + sign * np.sqrt(delta**2 + b**2)

    if denominator == 0:
        return d

    mu = d - (b**2 / denominator)

    return mu

def shifted_qr_step(A):
    """
    Perform one iteration of the shifted QR algorithm.
    """

    # Calculate the Wilkinson shift
    mu = wilkinson_shift(A)

    # Create an identity matrix
    I = np.eye(A.shape[0])

    # Subtract the shift
    A_shifted = A - mu * I

    # Perform QR decomposition
    Q, R = np.linalg.qr(A_shifted)

    # Calculate the next matrix and add the shift back
    A_new = R @ Q + mu * I

    return A_new


def shifted_qr_algorithm(A, tolerance=1e-8, max_iterations=1000):
    """
    Perform repeated shifted QR iterations until convergence.

    Parameters
    ----------
    A : numpy.ndarray
        Real symmetric square matrix.
    tolerance : float
        Convergence threshold.
    max_iterations : int
        Maximum number of iterations.

    Returns
    -------
    eigenvalues : numpy.ndarray
        Approximate eigenvalues.
    iterations : int
        Number of iterations performed.
    errors : list
        Off-diagonal error at each iteration.
    converged : bool
        Whether the algorithm reached the specified tolerance.
    """

    # Make a copy so the original matrix remains unchanged
    A = np.array(A, dtype=float, copy=True)

    # Validate matrix dimensions
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Input must be a square matrix.")

    # Validate symmetry
    if not np.allclose(A, A.T):
        raise ValueError("Input matrix must be symmetric.")

    errors = []
    converged = False

    for iteration in range(1, max_iterations + 1):

        # Perform one shifted QR iteration
        A = shifted_qr_step(A)

        # Calculate off-diagonal error
        error = off_diagonal_norm(A)

        errors.append(error)

        # Check convergence
        if error < tolerance:
            converged = True
            break

    # Extract diagonal entries as eigenvalues
    eigenvalues = np.diag(A).copy()

    return eigenvalues, iteration, errors, converged
