"""Script de l'exercice 4 Phase 1"""
import numpy as np
from propres import matrice_raideur
from matrices import produit_matrice_vecteur
from vecteurs import norme
from gradient import energie_chariots, gradient_chariots
from gradient import energie_palet, gradient_palet
from gradient import gradient_avant, gradient_centre
from affichage import formater_nombre, formater_vecteur
from affichage import formater_bool


def main():
    k1 = 3.0
    k2 = 1.0
    k3 = 3.0
    K = matrice_raideur(k1, k2, k3)
    x = np.array((2.0, 1.0))
    x_prime = np.array((1, 1))
    x_second = np.array((1, -1))
    gradU = gradient_chariots(x, k1, k2, k3)
    F_chariots = (-1)*gradU
    Kx = produit_matrice_vecteur(K, x)
    k = 2.0
    L0 = 2.0
    P = np.array((3, 4))
    Q = np.array((0.6, -0.8))
    S = np.array((1.2, 1.6))
    origine = np.array((0, 0))
    h = 0.1
    g_avant = gradient_avant(lambda q: energie_chariots(q, k1, k2, k3), x, h)
    g_centre = gradient_centre(lambda q: energie_chariots(q, k1, k2, k3), x, h)

    print("Exercice 1.4 - Gradient, énergie potentielle et force")
    print(f"\nA. Chariots, système 1 "
          f"(k1 = {k1:.4f}, k2 = {k2:.4f}, k3 = {k3:.4f} N/m)")
    print(f"x = {formater_vecteur(x)} m : "
          f"U = {formater_nombre(energie_chariots(x, k1, k2, k3))} J")
    print(f"grad U = {formater_vecteur(gradU)} N")
    print(f"F = {formater_vecteur(F_chariots)} N")
    print(f"grad U = K x : "
          f"{formater_bool(np.allclose(gradU, Kx, rtol=0.0, atol=1e-12))}")
    print(f"x = {formater_vecteur(x_prime)} m : grad U = "
          f"{formater_vecteur(gradient_chariots(x_prime, k1, k2, k3))} N")
    print(f"x = {formater_vecteur(x_second)} m : grad U = "
          f"{formater_vecteur(gradient_chariots(x_second, k1, k2, k3))} N")

    print(f"\nB. Palet (k = {k:.4f} N/m ; L0 = {L0:.4f} m)")
    print(f"P = {formater_vecteur(P)} m : "
          f"U = {formater_nombre(energie_palet(P, k, L0))} J ; "
          f"F = {formater_vecteur((-1)*gradient_palet(P, k, L0))} N ; "
          f"|F| = {formater_nombre(norme((-1)*gradient_palet(P, k, L0)))} N")
    print(f"Q = {formater_vecteur(Q)} m : "
          f"U = {formater_nombre(energie_palet(Q, k, L0))} J ; "
          f"F = {formater_vecteur((-1)*gradient_palet(Q, k, L0))} N ; "
          f"|F| = {formater_nombre(norme((-1)*gradient_palet(Q, k, L0)))} N")
    print(f"S = {formater_vecteur(S)} m : "
          f"U = {formater_nombre(energie_palet(S, k, L0))} J ; "
          f"F = {formater_vecteur((-1)*gradient_palet(S, k, L0))} N ; "
          f"|F| = {formater_nombre(norme((-1)*gradient_palet(S, k, L0)))} N")
    try:
        gradient_palet(origine, k, L0)
    except ValueError:
        print(f"O = {formater_vecteur(origine)} m : gradient non défini")

    print(f"\nC. Différences finies (chariots, x = {formater_vecteur(x)} m ; "
          f"h = {h:.4f} m)")
    print(f"avant : grad U = {formater_vecteur(g_avant)} N")
    print(f"centrée : grad U = {formater_vecteur(g_centre)} N")

    print("\nD. Erreur des différences finies (palet, point P)")
    grad_exact = gradient_palet(P, k, L0)
    for h in (0.1, 0.01, 0.001):
        g_avant = gradient_avant(lambda q: energie_palet(q, k, L0), P, h)
        g_centre = gradient_centre(lambda q: energie_palet(q, k, L0), P, h)
        err_avant = norme(g_avant - grad_exact)
        err_centre = norme(g_centre - grad_exact)
        print(f"h = {formater_nombre(h)} m : erreur avant = {err_avant:.2e} N"
              f" ; erreur centrée = {err_centre:.2e} N")


if __name__ == "__main__":
    main()
