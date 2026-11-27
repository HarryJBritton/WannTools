import numpy as np
from scipy.linalg import block_diag


def wannier90_angular_momentum(l_total):

    if not isinstance(l_total, (int, np.integer)) or l_total < 0:
        raise ValueError("l must be a non-negative integer")

    m = np.arange(-l_total, l_total+1)
    n = 2*l_total + 1

    # Complex basis
    lz = np.diag(m).astype(complex)

    lp = np.zeros((n,n), dtype=complex)

    for col, mj in enumerate(m):
        if col < n - 1:
            lp[col+1, col] = (
                np.sqrt(l_total*(l_total+1) - mj*(mj+1))
            )

    lm = lp.conj().T

    lx = (lp + lm) / 2
    ly = (lp - lm) / (2j)

    # Transformation to Wannier90 real harmonics
    unitary = np.zeros((n, n), dtype=complex)

    # First orbital: m=0
    unitary[l_total, 0] = 1.0

    col = 1

    for k in range(1, l_total + 1):
        phase = (-1)**k

        # cos(k phi)
        unitary[l_total-k, col] = 1 / np.sqrt(2)
        unitary[l_total+k, col] = phase / np.sqrt(2)
        col += 1

        # sin(k phi)
        unitary[l_total-k, col] = 1j / np.sqrt(2)
        unitary[l_total+k, col] = -1j * phase / np.sqrt(2)
        col += 1

    # Transform operators
    lx = np.round(unitary.conj().T @ lx @ unitary, 10)
    ly = np.round(unitary.conj().T @ ly @ unitary, 10)
    lz = np.round(unitary.conj().T @ lz @ unitary, 10)

    return lx, ly, lz

def construct_am_op(
    orbital_ordering,
    include_spin=True,
):
    orbs = {
        "s": 0,
        "p": 1,
        "d": 2,
        "f": 3,
    }

    if not all(orb in orbs for orb in orbital_ordering):
        raise ValueError("orbital_ordering must contain s, p, d or f")

    blocks = [
        wannier90_angular_momentum(orbs[orb])
        for orb in orbital_ordering
    ]

    lx = block_diag(*[block[0] for block in blocks])
    ly = block_diag(*[block[1] for block in blocks])
    lz = block_diag(*[block[2] for block in blocks])

    if include_spin:
        ident_2 = np.eye(2, dtype=complex)

        lx = np.kron(lx, ident_2)
        ly = np.kron(ly, ident_2)
        lz = np.kron(lz, ident_2)

    return lx, ly, lz
