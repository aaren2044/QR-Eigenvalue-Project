import numpy as np

def generate_symmetric_matrix(size, seed=42):
    """
    Generate a random real symmetric matrix.

    Parameters
    ----------
    size : int
        Dimension of the square matrix.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    numpy.ndarray
        A symmetric matrix of shape (size, size).
    """

    rng = np.random.default_rng(seed)

    M = rng.standard_normal((size, size))

    A = (M + M.T) / 2

    return A