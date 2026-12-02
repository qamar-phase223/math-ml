"""Tests pour l'exercice 4 phase 1"""
import pytest
import numpy as np
from gradient import energie_chariots, gradient_chariots
from gradient import energie_palet, gradient_palet
from gradient import gradient_avant, gradient_centre


k1, k2, k3 = 3.0, 1.0, 3.0
k = 2.0
L0 = 2.0
P = np.array((3, 4))
Q = np.array((0.6, -0.8))
S = np.array((1.2, 1.6))


def test_energie_chariots():
    U_chariots = energie_chariots(np.array((2, 1)), k1, k2, k3)
    assert U_chariots == pytest.approx(8.0, abs=1e-12)


def test_energie_palet():
    U_palet = energie_palet(P, k, L0)
    assert U_palet == pytest.approx(9.0, abs=1e-12)


@pytest.mark.parametrize("x, attendu", [
    (np.array((2, 1)), np.array((7, 2))),
    (np.array((1, 1)), np.array((3, 3))),
    (np.array((1, -1)), np.array((5, -5))),
    (np.array((0, 0)), np.array((0, 0))),

], ids=["x = (2, 1)", "x = (1, 1)", "x = (1, -1)", "x = (0, 0)"])
def test_gradient_chariots(x, attendu):
    grad_chariots = gradient_chariots(x, k1, k2, k3)
    assert grad_chariots == pytest.approx(attendu, abs=1e-12)


@pytest.mark.parametrize("point, attendu", [
    (np.array([3, 4]), np.array([3.6, 4.8])),
    (np.array([0.6, -0.8]), np.array([-1.2, 1.6])),
    (np.array([1.2, 1.6]), np.array([0, 0])),
    ], ids=["palet en P", "palet en Q", "palet en S"])
def test_gradient_palet(point, attendu):
    grad_palet = gradient_palet(point, k, L0)
    assert grad_palet == pytest.approx(attendu, abs=1e-12)


def energie_chariots_ref(x):
    x1, x2 = x
    U = 0.5*(k1*x1**2 + k2*(x2 - x1)**2 + k3*x2**2)
    return U


@pytest.mark.parametrize("difference, attendu", [
    (gradient_avant, np.array([7.2, 2.2])),
    (gradient_centre, np.array([7, 2])),
], ids=["Davant", "Dcentre"])
def test_differences_finies_chariots(difference, attendu):
    grad = difference(energie_chariots_ref, np.array([2, 1]), 0.1)
    assert grad == pytest.approx(attendu, abs=1e-9)


def energie_palet_ref(p):
    r = np.sqrt(p[0]**2 + p[1]**2)
    U = 0.5*k*(r - L0)**2
    return U


@pytest.mark.parametrize("point, attendu", [
    (np.array([3, 4]), np.array([3.6, 4.8])),
    (np.array([0.6, -0.8]), np.array([-1.2, 1.6]))
], ids=["Dcentre_P", "Dcentre_Q"])
def test_centre_gradient_palet(point, attendu):
    grad = gradient_centre(energie_palet_ref, point, 1e-5)
    assert grad == pytest.approx(attendu, abs=1e-6)


@pytest.mark.parametrize("difference", [
    gradient_avant,
    gradient_centre
], ids=["avant", "centre"])
def test_differences_finies_ne_modifient_pas_p(difference):
    p = np.array([3.0, 4.0])
    difference(energie_palet_ref, p, 0.1)
    assert np.array_equal(p, np.array([3.0, 4.0]))


def test_exception1():
    """gradient non défini en 0"""
    with pytest.raises(ValueError):
        gradient_palet(np.array([0, 0]), 2.0, 2.0)


def test_exception2():
    with pytest.raises(ValueError):
        gradient_centre(energie_palet_ref, np.array([3.0, 4.0]), 0.0)


def test_exception3():
    with pytest.raises(ValueError):
        energie_chariots(np.array([1.0, 2.0, 3.0]), 3.0, 1.0, 3.0)
