import numpy as np

def qr_step(A):
    """
    Perform one iteration of the QR algorithm.
    """

    Q, R = np.linalg.qr(A)

    A_new = R @ Q

    return A_new

def off_diagonal_norm(A):
    """
    Calculate the Frobenius norm of off-diagonal elements.
    """

    diagonal = np.diag(np.diag(A))

    off_diagonal = A - diagonal

    return np.linalg.norm(off_diagonal, ord="fro")

def qr_algorithm(A, tolerance=1e-8, max_iterations=1000000):
    """
    Perform repeated QR iterations until convergence.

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

        # Perform one QR iteration
        A = qr_step(A)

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