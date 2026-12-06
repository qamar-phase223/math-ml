"""Tests pour l'exercice 1.5"""
import pytest
import numpy as np
from statistiques import esperance, variance, ecart_type
from statistiques import moyenne, ecart_type_echantillon
from statistiques import densite_normale, proportion_dans_intervalle


pertes_jr = np.array([0.0, 1.0, 2.0, 3.0], dtype="float64")
probas_A = np.array([0.4, 0.3, 0.2, 0.1], dtype="float64")
probas_B = np.array([0.7, 0.2, 0.1, 0.0], dtype="float64")
poids_8 = np.array([2.3, 1.7, 2.1, 1.9, 2.3, 1.9, 1.9, 1.9])
egaux = np.array([2.1, 2.1, 2.1, 2.1])
lot_realiste = np.array([2.31, 2.07, 2.45, 1.98, 2.22, 2.38,
                         2.14, 2.56, 2.03, 2.29, 2.17, 2.40])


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


def test_moyenne():
    assert moyenne(poids_8) == pytest.approx(2.0, abs=1e-12)


@pytest.mark.parametrize("values, attendue", [
    (poids_8, 0.2),
    (egaux, 0.0),
], ids=["huit", "egaux"])
def test_ecart_type_echantillon(values, attendue):
    assert ecart_type_echantillon(values) == pytest.approx(attendue, abs=1e-12)


@pytest.mark.parametrize("testee, reference", [
    (moyenne, np.mean),
    (ecart_type_echantillon, np.std),
], ids=["moyenne", "ecart_type"])
def test_concordance_moyenne_sigma(testee, reference):
    assert testee(lot_realiste) == pytest.approx(
        float(reference(lot_realiste)), abs=1e-12)


def test_exception_4():
    with pytest.raises(ValueError, match="vide"):
        moyenne(np.array([]))


@pytest.mark.parametrize("x, mu, sigma, attendue", [
    (2.0, 2.0, 0.2, 5.0 / np.sqrt(2.0 * np.pi)),
    (2.2, 2.0, 0.2, np.exp(-0.5) / (0.2 * np.sqrt(2 * np.pi))),
    (1.8, 2.0, 0.2, np.exp(-0.5) / (0.2 * np.sqrt(2 * np.pi))),
], ids=["mu", "mu_plus_sigma", "mu_moins_sigma"])
def test_densite_normale(x, mu, sigma, attendue):
    assert densite_normale(x, mu, sigma) == pytest.approx(attendue, abs=1e-12)


@pytest.mark.parametrize("x, a, b, attendue", [
    (poids_8, 1.8, 2.2, 0.625),
    (poids_8, 2.5, 3.0, 0.0),
], ids=["un_sigma", "vide"])
def test_proportion_dans_intervalle(x, a, b, attendue):
    assert proportion_dans_intervalle(x, a, b) == pytest.approx(attendue,
                                                                abs=1e-12)


def test_exception5():
    with pytest.raises(ValueError, match="nul"):
        densite_normale(2.0, 2.0, 0.0)


def test_exception6():
    with pytest.raises(ValueError, match="croissant"):
        proportion_dans_intervalle(poids_8, 2.2, 1.8)
