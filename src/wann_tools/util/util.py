import warnings

import numpy as np


@warnings.deprecated("Batching is implemented elsewhere.")
def batched_eigh(arr, chunk_size=256):
    n = arr.shape[0]

    eigenvalues = np.empty((n, arr.shape[1]), dtype=arr.real.dtype)
    eigenvectors = np.empty_like(arr)

    for i in range(0, n, chunk_size):
        # print(f'Starting batch {i // chunk_size}')
        j = min(i + chunk_size, n)

        w, v = np.linalg.eigh(arr[i:j])

        eigenvalues[i:j] = w
        eigenvectors[i:j] = v

    return eigenvalues, eigenvectors

