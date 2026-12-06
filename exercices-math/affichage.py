"""Fonction pour faciliter l'affichage du script"""


def formater_nombre(x):
    """Renvoie x à 4 décimales, sans jamais afficher -0.00."""
    return f"{round(x, 4) + 0.0:.4f}"


def formater_vecteur(v):
    """Renvoie un vecteur sous la forme (a, b, ...)."""
    return "(" + ", ".join(formater_nombre(x) for x in v) + ")"


def formater_couple(v):
    """Renvoie deux valeurs d'un même couple séparées par ;"""
    return " ; ".join(formater_nombre(x) for x in v)


def afficher_matrice(nom, M):
    """Affiche le nom suivi de la matrice, une ligne par ligne de M."""
    print(f"{nom} =")
    for ligne in M:
        print("  [" + ", ".join(formater_nombre(x) for x in ligne) + "]")


def formater_bool(b):
    """Renvoie 'vrai' ou 'faux' selon la valeur de b."""
    return "vrai" if b else "faux"


def formater_pourcentage(p):
    """Renvoie la proportion p (entre 0 et 1) en % à 2 décimales."""
    return f"{100.0 * p:.2f} %"
