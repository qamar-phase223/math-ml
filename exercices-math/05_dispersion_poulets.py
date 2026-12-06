"""Script de l'exercice 1.5 du programme data"""
import numpy as np
from statistiques import esperance, variance, ecart_type
from statistiques import moyenne, ecart_type_echantillon
from statistiques import densite_normale, proportion_dans_intervalle
from affichage import formater_nombre, formater_bool, formater_pourcentage


def main():
    pertes_jr = np.array([0.0, 1.0, 2.0, 3.0], dtype="float64")
    probas_A = np.array([0.4, 0.3, 0.2, 0.1], dtype="float64")
    probas_B = np.array([0.7, 0.2, 0.1, 0.0], dtype="float64")
    poids_8 = np.array([2.3, 1.7, 2.1, 1.9, 2.3, 1.9, 1.9, 1.9])
    lot_realiste = np.array([2.31, 2.07, 2.45, 1.98, 2.22, 2.38,
                            2.14, 2.56, 2.03, 2.29, 2.17, 2.40])

    print("Exercice 1.5 - "
          "Espérance, variance et écart-type : élevage de poulets\n")
    print("A. Pertes journalières (poulets par jour)")
    E_A = esperance(pertes_jr, probas_A)
    Var_A = variance(pertes_jr, probas_A)
    sigma_A = ecart_type(pertes_jr, probas_A)
    E_B = esperance(pertes_jr, probas_B)
    Var_B = variance(pertes_jr, probas_B)
    sigma_B = ecart_type(pertes_jr, probas_B)
    E_cert = esperance(np.array([2.0]), np.array([1.0]))
    Var_cert = variance(np.array([2.0]), np.array([1.0]))
    sigma_cert = ecart_type(np.array([2.0]), np.array([1.0]))
    konig = esperance(pertes_jr**2, probas_A) - esperance(pertes_jr,
                                                          probas_A)**2
    verif_var = np.isclose(konig, Var_A, rtol=0.0, atol=1e-12)
    print(f"Lot A : E = {formater_nombre(E_A)} ; "
          f"Var = {formater_nombre(Var_A)} ; "
          f"écart-type = {formater_nombre(sigma_A)}")
    print(f"Lot B : E = {formater_nombre(E_B)} ; "
          f"Var = {formater_nombre(Var_B)} ; "
          f"écart-type = {formater_nombre(sigma_B)}")
    print(f"Loi certaine : E = {formater_nombre(E_cert)} ; "
          f"Var = {formater_nombre(Var_cert)} ; "
          f"écart-type = {formater_nombre(sigma_cert)}")
    print(f"Lot A, Var = E[X^2] - E[X]^2 : {formater_bool(verif_var)}")

    print("\nB. Échantillon de 8 poulets")
    moy_poids_8 = moyenne(poids_8)
    sigma_poids_8 = ecart_type_echantillon(poids_8)
    print(f"moyenne = {formater_nombre(moy_poids_8)} kg ; "
          f"écart-type = {formater_nombre(sigma_poids_8)} kg")
    a = moy_poids_8 - sigma_poids_8
    b = moy_poids_8 + sigma_poids_8
    print(f"part dans [{formater_nombre(a)}, {formater_nombre(b)}] kg : "
          f"{formater_pourcentage(proportion_dans_intervalle(poids_8, a, b))}")
    moy_realiste = moyenne(lot_realiste)
    sigma_realiste = ecart_type_echantillon(lot_realiste)
    print(f"lot réaliste de 12 poulets : "
          f"moyenne = {formater_nombre(moy_realiste)} kg ; "
          f"écart-type = {formater_nombre(sigma_realiste)} kg")

    mu_N = 2.0
    sigma_N = 0.2
    print(f"\nC. Loi normale (mu = {formater_nombre(mu_N)} kg ; "
          f"sigma = {formater_nombre(sigma_N)} kg)")
    for nom, x in (("densité en mu - sigma", mu_N - sigma_N),
                   ("densité en mu", mu_N),
                   ("densité en mu + sigma", mu_N + sigma_N)):
        f = densite_normale(x, mu_N, sigma_N)
        print(f"{nom} = {formater_nombre(f)} /kg")

    print("\nD. Simulation (graine 2026)")
    rng = np.random.default_rng(2026)
    lot_1000 = rng.normal(mu_N, sigma_N, size=1000)
    lot_100000 = rng.normal(mu_N, sigma_N, size=100000)
    for lot in (lot_1000, lot_100000):
        n = lot.size
        m = moyenne(lot)
        s = ecart_type_echantillon(lot)
        print(f"N = {n} : moyenne = {formater_nombre(m)} kg ; "
              f"écart-type = {formater_nombre(s)} kg")
        parts = [proportion_dans_intervalle(
            lot, mu_N - k*sigma_N, mu_N + k*sigma_N) for k in (1, 2, 3)]
        print(f"N = {n} : 1 sigma = {formater_pourcentage(parts[0])} ; "
              f"2 sigma = {formater_pourcentage(parts[1])} ; "
              f"3 sigma = {formater_pourcentage(parts[2])}")
    a, b = 1.8, 2.4
    part_vendable = proportion_dans_intervalle(lot_100000, a, b)
    nb_vendables = round(part_vendable * 1000)
    print(f"fourchette vendable [{formater_nombre(a)}, {formater_nombre(b)}]"
          f" kg : {formater_pourcentage(part_vendable)}, "
          f"soit {nb_vendables} poulets sur 1000")


if __name__ == "__main__":
    main()
