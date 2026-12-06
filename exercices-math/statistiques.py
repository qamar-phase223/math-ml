"""Module de fonctions pour l'exercice 1.5"""
import numpy as np


def esperance(valeurs, probas):
    """Reçoit valeurs et probas, deux vecteurs (n,),
    n >= 1, valeurs et probas ont la même forme,
    toutes les probas sont positives, leur somme vaut 1; ValueError sinon.
    Renvoie l'espérance sum(p_i * x_i), dans l'unité de X (float)."""
    valeurs = np.asarray(valeurs, dtype=np.float64)
    probas = np.asarray(probas, dtype=np.float64)
    if valeurs.size == 0 or probas.size == 0:
        raise ValueError(f"valeurs = {valeurs} ou probas = {probas} est vide")
    if valeurs.ndim != 1 or probas.ndim != 1:
        raise ValueError("Vecteur 1D attendu, mais une des entrées en a plus.")
    if valeurs.shape != probas.shape:
        raise ValueError("Les entrées n'ont pas la même forme.")
    if not np.all(probas >= 0):
        raise ValueError("Il y a des probas négatives.")
    if abs(np.sum(probas) - 1) > 1e-9:
        raise ValueError("La somme des probabilités ne donne pas 1.")
    return float(np.sum(valeurs * probas))


def variance(valeurs, probas):
    """Reçoit les mêmes paramètres que / hérite des contrôles d'esperance.
    Renvoie la variance sum[p_i * (x_i - mu)**2], dans l'unité de X**2"""
    valeurs = np.asarray(valeurs, dtype=np.float64)
    probas = np.asarray(probas, dtype=np.float64)
    mu = esperance(valeurs, probas)
    return float(np.sum(probas * (valeurs - mu)**2))


def ecart_type(valeurs, probas):
    """Reçoit les mêmes paramètres que / hérite des contrôles de variance.
    Renvoie l'écart-type np.sqrt(variance) dans l'unité de X."""
    return float(np.sqrt(variance(valeurs, probas)))


def moyenne(x):
    """Reçoit un vecteur de forme (n,), n>=1;
    ValueError si x n'a pas un seul axe ou n==0;
    Renvoie un scalaire dans l'unité de x."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("Vecteur 1D attendu, mais l'entrée en a plus.")
    if x.size == 0:
        raise ValueError(f"Le vecteur x = {x} ne doit pas être vide")
    probas_N = np.full(x.size, 1.0 / x.size)
    return esperance(x, probas_N)


def ecart_type_echantillon(x):
    """Reçoit un vecteur de forme (n,), n>=1;
    ValueError si x n'a pas un seul axe ou n==0;
    Renvoie un scalaire dans l'unité de x."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("Vecteur 1D attendu, mais l'entrée en a plus.")
    if x.size == 0:
        raise ValueError(f"Le vecteur x = {x} ne doit pas être vide")
    probas_N = np.full(x.size, 1.0 / x.size)
    return ecart_type(x, probas_N)


def densite_normale(x, mu, sigma):
    """Reçoit x, mu et sigma des float dans l'unité de x;
    ValueError si sigma <= 0;
    Renvoie f(x) un float dans l'unité inverse de x;"""
    if sigma <= 0:
        raise ValueError("L'écart type ne doit pas être nul ou négatif")
    x = float(x)
    mu = float(mu)
    sigma = float(sigma)
    z = (x - mu) / sigma
    f = np.exp(-z**2 / 2) / (sigma * np.sqrt(2*np.pi))
    return float(f)


def proportion_dans_intervalle(x, a, b):
    """Reçoit x, vecteur (n,), a et b (a=<b) deux floats dans l'unité de x;
    ValueError si a > b;
    Renvoie un float sans unité, compris entre 0 et 1"""
    if a > b:
        raise ValueError("a et b doivent être rangés par ordre croissant")
    x = np.asarray(x)
    indicatrice = ((x >= a) & (x <= b)).astype(np.float64)
    return moyenne(indicatrice)
