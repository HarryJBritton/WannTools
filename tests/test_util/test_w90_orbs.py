
import numpy as np
import pytest

from wann_tools.util.w90_orbs import wannier90_angular_momentum


@pytest.mark.parametrize("l_total", [0, 1, 2, 3])
def test_wannier90_angular_momentum(l_total):

    lx, ly, lz = wannier90_angular_momentum(l_total)

    n = 2 * l_total + 1

    # Check matrix dimensions
    assert lx.shape == (n, n)
    assert ly.shape == (n, n)
    assert lz.shape == (n, n)

    # Check Hermiticity
    assert np.allclose(lx, lx.conj().T)
    assert np.allclose(ly, ly.conj().T)
    assert np.allclose(lz, lz.conj().T)

    # Check angular momentum commutation relations (hbar = 1)
    assert np.allclose(lx @ ly - ly @ lx, 1j * lz)
    assert np.allclose(ly @ lz - lz @ ly, 1j * lx)
    assert np.allclose(lz @ lx - lx @ lz, 1j * ly)

    # Check total angular momentum
    l_squared = lx @ lx + ly @ ly + lz @ lz

    expected = l_total * (l_total + 1) * np.eye(n)

    assert np.allclose(l_squared, expected)


def test_invalid_angular_momentum():

    with pytest.raises(ValueError):
        wannier90_angular_momentum(-1)

    with pytest.raises(ValueError):
        wannier90_angular_momentum(1.5)
