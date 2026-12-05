"""Tests pour l'exercice 1.5"""
import pytest
import numpy as np
from statistiques import esperance, variance, ecart_type


pertes_jr = np.array([0.0, 1.0, 2.0, 3.0], dtype="float64")
probas_A = np.array([0.4, 0.3, 0.2, 0.1], dtype="float64")
probas_B = np.array([0.7, 0.2, 0.1, 0.0], dtype="float64")


@pytest.mark.parametrize("pertes, probas, mu", [
    (pertes_jr, probas_A, 1.0),
    (pertes_jr, probas_B, 0.4),
], ids=["lotA", "lotB"])
def test_esperance(pertes, probas, mu):
    assert esperance(pertes, probas) == pytest.approx(mu, abs=1e-12)


def test_exception1_esperance():
    val = np.array([0.0, 1.0, 2.0, 3.0])
    probas = np.array([0.5, 0.3, 0.1, 0.05])
    with pytest.raises(ValueError, match="somme"):
        esperance(val, probas)


def test_exception2_esperance():
    with pytest.raises(ValueError, match="négatives"):
        esperance(np.array([0.0, 1.0, 2.0]), np.array([0.6, 0.5, -0.1]))


def test_exception3_esperance():
    with pytest.raises(ValueError, match="forme"):
        esperance(np.array([0.0, 1.0, 2.0, 3.0]), np.array([0.5, 0.5]))


@pytest.mark.parametrize("valeurs, probabilites, attendue", [
    (pertes_jr, probas_A, 1.0),
    (pertes_jr, probas_B, 0.44),
], ids=["lotA", "lotB"])
def test_variance(valeurs, probabilites, attendue):
    assert variance(valeurs, probabilites) == pytest.approx(attendue,
                                                            abs=1e-12)


@pytest.mark.parametrize("valeurs, probabilites, attendue", [
    (pertes_jr, probas_A, 1.0),
    (pertes_jr, probas_B, np.sqrt(0.44)),
    (np.array([2.0]), np.array([1.0]), 0.0),
], ids=["lotA", "lotB", "certaine"])
def test_ecart_type(valeurs, probabilites, attendue):
    assert ecart_type(valeurs, probabilites) == pytest.approx(attendue,
                                                              abs=1e-12)
