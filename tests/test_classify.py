import numpy as np

from infl.classify import label


def test_sign_rules():
    z_p = np.array([1.0, -1.0, 1.0, -1.0, 0.1, 1.0])
    z_q = np.array([1.0, -1.0, -1.0, 1.0, 2.0, 0.2])
    got = label(z_p, z_q, kappa=0.32)
    assert list(got) == ["demand", "demand", "supply", "supply", "ambiguous", "ambiguous"]


def test_kappa_zero_never_ambiguous_for_nonzero():
    z = np.array([0.01, -0.01])
    assert "ambiguous" not in label(z, z, kappa=0.0)
