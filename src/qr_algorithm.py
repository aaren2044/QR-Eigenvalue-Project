import numpy as np

def qr_step(A):
    """
    Perform one iteration of the QR algorithm.

    Parameters
    ----------
    A : numpy.ndarray
        A square matrix.

    Returns
    -------
    numpy.ndarray
        The transformed matrix after one QR iteration.
    """

    # Step 1: Decompose A into Q and R
    Q, R = np.linalg.qr(A)

    # Step 2: Multiply R by Q (reverse order)
    A_new = R @ Q

    return A_new

def off_diagonal_norm(A):
    """
    Calculate the Frobenius norm of the off-diagonal elements.
    """

    # Keep only the diagonal elements
    diagonal = np.diag(np.diag(A))

    # Remove the diagonal from the original matrix
    off_diagonal = A - diagonal

    # Calculate Frobenius norm
    return np.linalg.norm(off_diagonal, ord="fro")