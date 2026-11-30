"""Module de fonctions de l'exercice 4 phase 1"""
import numpy as np
from vecteurs import norme


def vecteur_2(v):
    """Convertit v en float64 et vérifie sa forme (2,) ; ValueError sinon.
    Renvoie une copie de v, de forme (2,)."""
    v = np.array(v, dtype="float64")
    if v.shape != (2,):
        raise ValueError(f"vecteur de forme (2,) attendu, reçu {v.shape}")
    return v


def verifier_ressort(k, L0):
    """Lève ValueError si k <= 0 (N/m) ou L0 < 0 (m)."""
    if not k > 0 or not L0 >= 0:
        raise ValueError(f"k > 0 et L0 >= 0 attendus, reçu {k} et {L0}")


def energie_chariots(x, k1, k2, k3):
    """Reçoit x (2,) en m et k1, k2, k3 en N/m ; ValueError si x pas (2,).
    Renvoie l'énergie potentielle des trois ressorts, en J (float)."""
    x1, x2 = vecteur_2(x)
    U = 0.5*(k1*x1**2 + k2*(x2 - x1)**2 + k3*x2**2)
    return float(U)


def gradient_chariots(x, k1, k2, k3):
    """Reçoit x (2,) en m et k1, k2, k3 en N/m ; ValueError si x pas (2,).
    Renvoie le gradient de l'énergie des chariots (2,), en N."""
    x1, x2 = vecteur_2(x)
    dU_dx1 = k1*x1 - k2*(x2 - x1)
    dU_dx2 = k2*(x2 - x1) + k3*x2
    return np.array([dU_dx1, dU_dx2])


def energie_palet(p, k, L0):
    """Reçoit p (2,) en m, k > 0 en N/m, L0 >= 0 en m ; ValueError sinon.
    Renvoie l'énergie potentielle du ressort du palet, en J (float)."""
    p = vecteur_2(p)
    verifier_ressort(k, L0)
    r = norme(p)
    U = 0.5*k*(r - L0)**2
    return float(U)


def gradient_palet(p, k, L0):
    """Reçoit p (2,) en m, k > 0 en N/m, L0 >= 0 en m ; ValueError sinon,
    ou si |p| < 1e-12 m. Renvoie le gradient de l'énergie (2,), en N."""
    p = vecteur_2(p)
    verifier_ressort(k, L0)
    r = norme(p)
    if r < 1e-12:
        raise ValueError("gradient non défini en O (|p| < 1e-12 m)")
    return k*(r - L0)/r * p


def gradient_avant(f, p, h):
    """Reçoit f (fonction de (2,) vers float), p (2,) et h > 0 ; ValueError
    sinon. Renvoie le gradient de f en p par différence avant (2,)."""
    p = vecteur_2(p)
    if not h > 0:
        raise ValueError(f"h doit être strictement positif, reçu {h}")
    grad = np.zeros(2)
    for i in range(2):
        e = np.zeros(2)
        e[i] = 1.0
        grad[i] = (f(p + h*e) - f(p)) / h
    return grad


def gradient_centre(f, p, h):
    """Reçoit f (fonction de (2,) vers float), p (2,) et h > 0 ; ValueError
    sinon. Renvoie le gradient de f en p par différence centrée (2,)."""
    p = vecteur_2(p)
    if not h > 0:
        raise ValueError(f"h doit être strictement positif, reçu {h}")
    grad = np.zeros(2)
    for i in range(2):
        e = np.zeros(2)
        e[i] = 1.0
        grad[i] = (f(p + h*e) - f(p - h*e)) / (2*h)
    return grad
