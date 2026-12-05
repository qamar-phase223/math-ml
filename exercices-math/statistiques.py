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
