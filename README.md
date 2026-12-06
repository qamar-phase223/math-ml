# math-ml

Ce dépôt contient les exercices de la phase 1 du parcours Data → QML : les fondements mathématiques du machine learning, implémentés en Python avec NumPy et vérifiés par des tests automatisés.

## Structure du dépôt

```
math-ml/
├── exercices-math/
│   ├── 01_produit_scalaire.py
│   ├── 02_matrices.py
│   ├── 03_modes_propres.py
│   ├── 04_gradient_energie.py
│   ├── 05_dispersion_poulets.py
│   ├── affichage.py
│   ├── gradient.py
│   ├── matrices.py
│   ├── propres.py
│   ├── statistiques.py
│   └── vecteurs.py
├── tests/
│   ├── test_gradient.py
│   ├── test_matrices.py
│   ├── test_propres.py
│   ├── test_statistiques.py
│   └── test_vecteurs.py
├── pytest.ini
├── requirements.txt
└── README.md
```

## Installation

```
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
```

## Tests et vérification du style

À exécuter depuis la racine du dépôt :

```
python -m pytest -v
python -m pycodestyle exercices-math tests
```

Le fichier `pytest.ini` déclare le dossier `exercices-math` dans le `pythonpath` et le dossier `tests` comme emplacement des tests. Les fichiers de test importent ainsi directement les modules (`from vecteurs import ...`) sans manipulation du chemin.

Résultat attendu : `89 passed` (10 cas pour l'exercice 1.1, 16 cas pour l'exercice 1.2, 22 cas pour l'exercice 1.3, 18 cas pour l'exercice 1.4, 23 cas pour l'exercice 1.5).

## Exercices

- `exercices-math/01_produit_scalaire.py` et `exercices-math/vecteurs.py` : produit scalaire, norme, angle entre deux vecteurs et application au travail d'une force.
- `exercices-math/02_matrices.py` et `exercices-math/matrices.py` : produit matrice-vecteur, produit matriciel et matrice de rotation, appliqués aux transformations du plan et au calcul d'une énergie consommée.
- `exercices-math/03_modes_propres.py` et `exercices-math/propres.py` : valeurs et vecteurs propres, modes propres d'un système masses-ressorts et comparaison avec les valeurs singulières.
- `exercices-math/04_gradient_energie.py` et `exercices-math/gradient.py` : dérivées partielles, règle de la chaîne et gradient de deux énergies potentielles, forces qui en dérivent et contrôle par différences finies.
- `exercices-math/05_dispersion_poulets.py` et `exercices-math/statistiques.py` : espérance, variance et écart-type d'une loi discrète et d'un échantillon, densité de la loi normale et simulation d'un lot, appliquées à un élevage de poulets de chair.

## Exercice 1.1 — Produit scalaire, norme et angle (`01_produit_scalaire.py` et `vecteurs.py`)

**Objectif** : calculer le produit scalaire, la norme et l'angle entre deux vecteurs, à la main puis avec NumPy, les appliquer au travail d'une force sur un déplacement, et transformer les résultats du calcul à la main en tests pytest.

### Contenu

| Fonction | Fichier | Rôle |
|---|---|---|
| `produit_scalaire` | `vecteurs.py` | Calcule le produit scalaire de deux vecteurs ; lève `ValueError` si leurs formes diffèrent. |
| `norme` | `vecteurs.py` | Calcule la norme euclidienne d'un vecteur à partir du produit scalaire. |
| `angle_degres` | `vecteurs.py` | Calcule l'angle entre deux vecteurs, en degrés ; lève `ValueError` si l'un des vecteurs est nul. Le cosinus est borné à [-1, 1] par `np.clip` avant l'appel à `arccos`. |
| `travail` | `vecteurs.py` | Calcule le travail W = F · d d'une force F sur un déplacement d. |
| `main` | `01_produit_scalaire.py` | Applique les fonctions à quatre forces sur deux déplacements (chariot sur sol horizontal et chariot sur une rampe), puis à deux vecteurs abstraits à 3 composantes, et vérifie l'inégalité de Cauchy-Schwarz. |

### Données

Repère, pour tous les vecteurs du plan : axe x horizontal, orienté vers la droite ; axe y vertical, orienté vers le haut.

- **A. Chariot sur sol horizontal** : déplacement d = (5.0, 0.0) m ; traction par une corde F1 = (6.0, 8.0) N ; poids F2 = (0.0, -50.0) N ; frottement F3 = (-6.0, 0.0) N.
- **B. Chariot tiré sur une rampe** : déplacement d4 = (5.0, 1.0) m, soit une montée de 1 m pour 5 m à l'horizontale ; traction parallèle à la pente F4 = (10.0, 2.0) N.
- **C. Vecteurs abstraits à 3 composantes, sans unité** : u = (2.0, -1.0, 3.0) et v = (4.0, 2.0, 1.0).

### Tests (`tests/test_vecteurs.py`)

Dix cas, écrits à partir du calcul à la main.

| Fonction testée | Cas couverts |
|---|---|
| `produit_scalaire` | Cas général, vecteurs perpendiculaires, vecteurs à 3 composantes, formes incompatibles (`ValueError` attendue). |
| `norme` | Cas général. |
| `angle_degres` | Angle aigu, vecteurs de sens opposés (180°), vecteurs de même direction et de même sens (0°), vecteur nul (`ValueError` attendue). |
| `travail` | Traction parallèle à la pente sur la rampe. |

Les comparaisons utilisent `pytest.approx`, avec une tolérance absolue (`abs=`) explicite lorsque la valeur attendue est nulle.

### Lancement

À exécuter depuis la racine du dépôt :

```
source .venv/Scripts/activate
python exercices-math/01_produit_scalaire.py
python -m pytest -v tests/test_vecteurs.py
```

### Résultats clés

| Vecteurs | Travail ou produit scalaire | Norme | Angle |
|---|---|---|---|
| F1 = (6.0, 8.0) N, d = (5.0, 0.0) m | 30.00 J | 10.00 N | 53.13° |
| F2 = (0.0, -50.0) N, d = (5.0, 0.0) m | 0.00 J | 50.00 N | 90.00° |
| F3 = (-6.0, 0.0) N, d = (5.0, 0.0) m | -30.00 J | 6.00 N | 180.00° |
| F4 = (10.0, 2.0) N, d4 = (5.0, 1.0) m | 52.00 J | 10.20 N | 0.00° |
| u = (2.0, -1.0, 3.0), v = (4.0, 2.0, 1.0) | 9.00 | 3.74 et 4.58 | 58.34° |

- **Tests** : `python -m pytest -v tests/test_vecteurs.py` affiche 10 passed.
- **Cauchy-Schwarz** : \|u · v\| = 9.00 ≤ \|u\| \|v\| = 17.15, inégalité vérifiée.
- **Vecteurs de même direction et de même sens** : pour F4 et d4, le cosinus calculé vaut 1.0000000000000002 au lieu de 1 en raison des arrondis de la virgule flottante, ce qui fait renvoyer `nan` à `arccos`. Le bornage du cosinus par `np.clip` corrige ce cas limite.
- **Tolérances des tests** : autour de 0, la tolérance relative par défaut de `pytest.approx` devient nulle ; une tolérance absolue est donc fixée explicitement (10⁻⁹ pour un produit scalaire, 10⁻⁵ degré pour un angle, l'arc cosinus amplifiant les erreurs d'arrondi au voisinage de 0°).

## Exercice 1.2 — Matrices et multiplication matricielle (`02_matrices.py` et `matrices.py`)

**Objectif** : voir une matrice comme une transformation du plan, calculer le produit matrice-vecteur et le produit matriciel comme des séries de produits scalaires, à la main puis avec NumPy, constater que l'ordre des transformations compte et maîtriser les formes (*shapes*) des tableaux.

### Contenu

| Fonction | Fichier | Rôle |
|---|---|---|
| `produit_matrice_vecteur` | `matrices.py` | Calcule A x, de forme `(m,)`, pour A de forme `(m, n)` et x de forme `(n,)` : chaque composante est le produit scalaire d'une ligne de A avec x. Lève `ValueError` si x n'est pas de forme `(n,)`, y compris s'il est de forme `(n, 1)`. |
| `produit_matriciel` | `matrices.py` | Calcule A B, de forme `(m, p)`, pour A de forme `(m, n)` et B de forme `(n, p)` : la colonne j du résultat est A fois la colonne j de B. Lève `ValueError` si A n'a pas autant de colonnes que B a de lignes. |
| `rotation` | `matrices.py` | Renvoie la matrice de rotation de forme `(2, 2)` d'un angle donné en degrés, dans le sens antihoraire. |
| `main` | `02_matrices.py` | Applique les fonctions aux sommets du carré unité et aux trois transformations, compare les compositions, vérifie les propriétés de la rotation et calcule l'énergie consommée par jour. |
| `formater_nombre`, `formater_vecteur`, `afficher_matrice`, `formater_bool` | `02_matrices.py` | Mettent en forme les résultats : 2 décimales sans `-0.00`, vecteurs entre parenthèses, matrices ligne par ligne, booléens en `vrai` ou `faux`. |

Le produit matriciel est construit uniquement à partir de `produit_scalaire` (exercice 1.1) : `produit_scalaire` est appelé par `produit_matrice_vecteur`, lui-même appelé par `produit_matriciel`. L'opérateur `@` n'est utilisé que dans les tests, comme référence.

### Données

Repère : origine O ; axe x horizontal, orienté vers la droite ; axe y vertical, orienté vers le haut ; grandeurs sans unité.

- **Carré unité** : sommets p0 = (0.0, 0.0), p1 = (1.0, 0.0), p2 = (1.0, 1.0) et p3 = (0.0, 1.0), rangés en colonnes dans la matrice P de forme `(2, 4)`.
- **Transformations** :
  - rotation d'un quart de tour, sens antihoraire : R = [[0.0, -1.0], [1.0, 0.0]] ;
  - étirement de facteur 2 selon x : E = [[2.0, 0.0], [0.0, 1.0]] ;
  - cisaillement horizontal : C = [[1.0, 1.0], [0.0, 1.0]].
- **Énergie consommée** : X, de forme `(4, 3)`, donne en heures la durée d'utilisation de trois appareils (colonnes) pendant quatre jours (lignes) ; w = (2.0, 3.0, 5.0) donne leurs puissances en kW.

### Tests (`tests/test_matrices.py`)

Seize cas, écrits à partir du calcul à la main.

| Groupe | Cas couverts | Tolérance |
|---|---|---|
| Produit matrice-vecteur | R p2, E p2, C p3, X w | `abs=1e-9` |
| Produit matriciel | E P, E C, C E, R^T R comparé à l'identité | `abs=1e-9` |
| Concordance avec NumPy | A de forme `(3, 2)` fois B de forme `(2, 4)`, comparé à `A @ B` | `abs=1e-12` |
| Rotation | `rotation(90.0)` égale R ; `rotation(0.0)` égale l'identité | `abs=1e-12` |
| Propriétés | E C différent de C E ; `rotation(30.0)` composée avec `rotation(60.0)` égale `rotation(90.0)` | `abs=1e-12` |
| Exceptions | vecteur de forme `(2,)` au lieu de `(3,)` ; vecteur rangé en colonne, de forme `(3, 1)` ; produit E X non défini | `ValueError` attendue |

Les valeurs attendues des matrices sont données sous forme de tableaux NumPy : `pytest.approx` refuse les listes imbriquées.

### Lancement

À exécuter depuis la racine du dépôt :

```
source .venv/Scripts/activate
python exercices-math/02_matrices.py
python -m pytest -v tests/test_matrices.py
```

### Résultats clés

| Calcul | Résultat | Interprétation |
|---|---|---|
| R p2 | (-1.00, 1.00) | Le point (1.0, 1.0) tourne d'un quart de tour. |
| E p2 | (2.00, 1.00) | Seule la composante x est doublée. |
| C p3 | (1.00, 1.00) | Le point (0.0, 1.0) glisse vers la droite. |
| E P | [[0.00, 2.00, 2.00, 0.00], [0.00, 0.00, 1.00, 1.00]] | Le carré devient un rectangle de 2 × 1. |
| E C et C E | [[2.00, 2.00], [0.00, 1.00]] et [[2.00, 1.00], [0.00, 1.00]] | L'ordre des transformations compte : E C ≠ C E. |
| (E C) p2, E (C p2), (C E) p2 | (4.00, 1.00), (4.00, 1.00), (3.00, 1.00) | Associativité vérifiée ; la transformation de droite agit en premier. |
| R^T R | [[1.00, 0.00], [0.00, 1.00]] | La transposée de R annule la rotation. |
| R R | [[-1.00, 0.00], [0.00, -1.00]] | Deux quarts de tour forment un demi-tour. |
| \|p2\| et \|R p2\| | 1.41 et 1.41 | La rotation conserve les longueurs. |
| X w | 12.00, 9.00, 11.00 et 20.00 kWh | Énergie consommée par jour ; total : 52.00 kWh. |

- **Tests** : `python -m pytest -v tests/test_matrices.py` affiche 16 passed.
- **Assemblage des colonnes** : `np.array` empile une liste de vecteurs en lignes, ce qui donnait la transposée de A B ; les colonnes sont assemblées par `np.column_stack`.
- **Formes `(n,)` et `(n, 1)`** : un vecteur rangé en colonne, de forme `(3, 1)`, est refusé par `produit_matrice_vecteur`, même s'il a le bon nombre d'éléments.
- **Affichage des zéros** : un résidu d'arrondi négatif, comme -1.2e-16, s'affiche `-0.00` avec le format `.2f`. L'expression `round(x, 2) + 0.0` le ramène à `0.00`.
- **Tolérance des rotations** : `rotation(180.0)` contient des résidus d'environ 1.2e-16 à la place des zéros, car `np.radians(180.0)` n'est pas exactement égal à π ; les tests de rotation utilisent donc une tolérance absolue de 10⁻¹².

## Exercice 1.3 — Valeurs propres, modes propres et valeurs singulières (`03_modes_propres.py` et `propres.py`)

**Objectif** : calculer les valeurs et vecteurs propres de matrices 2 × 2, à la main puis avec NumPy, en tirer les pulsations propres d'un système masses-ressorts, et comparer valeurs propres et valeurs singulières sur des matrices symétriques et non symétriques.

### Contenu

| Fonction | Fichier | Rôle |
|---|---|---|
| `matrice_raideur` | `propres.py` | Renvoie la matrice de raideur K, de forme `(2, 2)`, en N/m, de deux masses reliées par trois ressorts k1, k2 et k3 entre deux murs ; lève `ValueError` si une raideur n'est pas strictement positive. |
| `est_symetrique` | `propres.py` | Indique si une matrice de forme `(2, 2)` est égale à sa transposée, avec une tolérance absolue de 10⁻¹². |
| `valeurs_propres` | `propres.py` | Renvoie les deux valeurs propres, par ordre croissant, en résolvant le polynôme caractéristique ; lève `ValueError` si elles ne sont pas réelles (discriminant négatif) ou si la matrice n'est pas de forme `(2, 2)`. |
| `vecteur_propre` | `propres.py` | Renvoie le vecteur propre unitaire associé à une valeur propre, dont la première composante non nulle est positive ; la norme est calculée avec `produit_scalaire`. |
| `valeurs_singulieres` | `propres.py` | Renvoie les deux valeurs singulières, par ordre décroissant : racines carrées des valeurs propres de AᵀA, matrice calculée avec `produit_matriciel`. |
| `pulsations` | `propres.py` | Renvoie les pulsations propres ω = √(λ / m), en rad/s, par ordre croissant ; lève `ValueError` si la masse n'est pas strictement positive. |
| `main` | `03_modes_propres.py` | Calcule les modes propres de deux systèmes masses-ressorts et d'un système alourdi, compare valeurs propres et valeurs singulières sur quatre matrices, puis vérifie la trace, le déterminant et le produit des valeurs singulières de A. |
| `formater_nombre`, `formater_vecteur`, `formater_couple`, `afficher_matrice`, `formater_bool` | `03_modes_propres.py` | Mettent en forme les résultats : 4 décimales sans `-0.0000`, vecteurs entre parenthèses, couples séparés par ` ; `, matrices ligne par ligne, booléens en `vrai` ou `faux`. |

Le module réutilise `produit_scalaire` (exercice 1.1) et `produit_matriciel` (exercice 1.2). Ni l'opérateur `@` ni `np.linalg` ne sont utilisés dans le module et le script : `np.linalg` sert uniquement de référence dans deux tests de concordance.

### Données

**Système masses-ressorts.** Deux masses égales m glissent sans frottement sur un support horizontal ; le ressort k1 relie le mur de gauche à la première masse, k2 relie les deux masses, k3 relie la seconde masse au mur de droite. x1 et x2 sont les déplacements des masses à partir de l'équilibre, en m, positifs vers la droite. Le bilan des forces donne m x'' = −K x, avec K = [[k1 + k2, -k2], [-k2, k2 + k3]].

| Système | k1 (N/m) | k2 (N/m) | k3 (N/m) | m (kg) |
|---|---|---|---|---|
| Système 1 | 3.0 | 1.0 | 3.0 | 1.0 |
| Système 2 | 1.0 | 2.0 | 4.0 | 1.0 |
| Système 1 lourd | 3.0 | 1.0 | 3.0 | 4.0 |

**Matrices de comparaison**, sans unité, de forme `(2, 2)` :

- A = [[4.0, 0.0], [3.0, -5.0]], non symétrique ;
- A_s = [[9.0, -3.0], [-3.0, 1.0]], symétrique ;
- R = [[0.0, -1.0], [1.0, 0.0]], rotation d'un quart de tour ;
- D = [[2.0, 0.0], [0.0, 5.0]], diagonale.

### Tests (`tests/test_propres.py`)

Vingt-deux cas, écrits à partir du calcul à la main.

| Groupe | Cas couverts | Tolérance |
|---|---|---|
| Matrice de raideur | Systèmes 1 et 2 | `abs=1e-12` |
| Symétrie | K du système 1 (symétrique), A (non symétrique) | — |
| Valeurs propres | K des systèmes 1 et 2, A, A_s | `abs=1e-12` |
| Vecteurs propres | K du système 2 (λ = 2.0 et 7.0), A (λ = 4.0 et -5.0) : norme égale à 1 et A v = λ v | `abs=1e-12` |
| Orthogonalité | Produit scalaire des deux modes propres du système 2 | `abs=1e-12` |
| Valeurs singulières | D, R, A_s | `abs=1e-12` |
| Pulsations | Système 1, système 1 lourd | `abs=1e-12` |
| Concordance avec NumPy | `valeurs_propres` comparée à `np.linalg.eigvalsh` ; `valeurs_singulieres` comparée à `np.linalg.svd` | `abs=1e-12` |
| Exceptions | R, sans valeur propre réelle ; matrice de forme `(3, 3)` | `ValueError` attendue |

Les matrices d'entrée des tests sont écrites en dur, et non construites avec `matrice_raideur` : une erreur dans cette fonction ne fait échouer que son propre test.

### Lancement

À exécuter depuis la racine du dépôt :

```
source .venv/Scripts/activate
python exercices-math/03_modes_propres.py
python -m pytest -v tests/test_propres.py
```

### Résultats clés

| Système | Valeurs propres (N/m) | Pulsations (rad/s) | Modes propres |
|---|---|---|---|
| Système 1 | 3.0000 ; 5.0000 | 1.7321 ; 2.2361 | (0.7071, 0.7071) : masses en phase ; (0.7071, -0.7071) : masses en opposition |
| Système 2 | 2.0000 ; 7.0000 | 1.4142 ; 2.6458 | (0.8944, 0.4472) ; (0.4472, -0.8944) |
| Système 1 lourd | 3.0000 ; 5.0000 | 0.8660 ; 1.1180 | Mêmes modes que le système 1 |

| Matrice | Valeurs propres | Valeurs singulières | Interprétation |
|---|---|---|---|
| D | 2.0000 ; 5.0000 | 5.0000 ; 2.0000 | Matrice diagonale : les valeurs propres se lisent sur la diagonale. |
| R | Aucune valeur réelle | 1.0000 ; 1.0000 | La rotation ne laisse aucune direction sur sa droite et conserve les longueurs. |
| A_s | 0.0000 ; 10.0000 | 10.0000 ; 0.0000 | Matrice symétrique de rang 1 : tout le plan est aplati sur une droite. |
| A | -5.0000 ; 4.0000 | 6.3246 ; 3.1623 | Matrice non symétrique : vecteurs propres non orthogonaux (produit scalaire 0.3162) et valeurs singulières différentes des \|λ\|. |

- **Tests** : `python -m pytest -v tests/test_propres.py` affiche 22 passed ; `python -m pytest -v` affiche 48 passed pour l'ensemble du dépôt.
- **Symétrie de K** : le ressort k2 exerce sur les deux masses des forces égales et opposées (troisième loi de Newton), d'où K12 = K21 = -k2. Les valeurs propres sont donc réelles et les deux modes propres orthogonaux (produit scalaire 0.0000 pour les systèmes 1 et 2).
- **Effet de la masse** : quadrupler la masse laisse K et ses modes propres inchangés et divise les pulsations par √4 = 2.
- **Contrôles sur A** : trace(A) = -1.0 = somme des valeurs propres ; det(A) = -20.0 = produit des valeurs propres ; produit des valeurs singulières = 20.0 = \|det(A)\|.
- **Discriminant** : il est calculé sous la forme (a - d)² + 4bc, égale à trace² - 4 det.
- **Vecteurs propres** : ils sont testés par leurs propriétés (norme 1 et A v = λ v), et non par leurs composantes, car un vecteur propre n'est défini qu'à un facteur près.
- **Arrondis** : une valeur propre de AᵀA légèrement négative, due aux arrondis, est ramenée à 0 avant la racine carrée.

## Exercice 1.4 — Dérivées partielles, règle de la chaîne et gradient (`04_gradient_energie.py` et `gradient.py`)

**Objectif** : calculer à la main puis avec NumPy le gradient de deux énergies potentielles à deux variables, en déduire les forces par la relation F = −∇U, et contrôler chaque gradient par différence finie.

### Contenu

| Fonction | Fichier | Rôle |
|---|---|---|
| `vecteur_2` | `gradient.py` | Convertit un vecteur en `float64` et vérifie qu'il est de forme `(2,)` ; lève `ValueError` sinon. Renvoie une copie : le tableau reçu n'est jamais modifié. |
| `verifier_ressort` | `gradient.py` | Lève `ValueError` si la raideur k n'est pas strictement positive ou si la longueur à vide L0 est négative. |
| `energie_chariots` | `gradient.py` | Renvoie l'énergie potentielle U = ½ k1 x1² + ½ k2 (x2 − x1)² + ½ k3 x2², en J, des trois ressorts du système de deux chariots. |
| `gradient_chariots` | `gradient.py` | Renvoie le gradient de U, en N, à partir des dérivées partielles établies à la main (règle de la chaîne sur le terme du ressort central). |
| `energie_palet` | `gradient.py` | Renvoie l'énergie potentielle U = ½ k (r − L0)², en J, d'un palet relié à un point fixe O par un ressort, r étant la distance de O au palet, calculée avec `norme`. |
| `gradient_palet` | `gradient.py` | Renvoie le gradient ∇U = k (r − L0) p / r, en N ; lève `ValueError` si la norme de p est inférieure à 10⁻¹² m, le gradient n'étant pas défini en O. |
| `gradient_avant` | `gradient.py` | Renvoie le gradient d'une fonction reçue en argument par différence finie avant, [f(p + h eᵢ) − f(p)] / h ; lève `ValueError` si le pas h n'est pas strictement positif. |
| `gradient_centre` | `gradient.py` | Renvoie le gradient d'une fonction reçue en argument par différence finie centrée, [f(p + h eᵢ) − f(p − h eᵢ)] / (2h) ; lève `ValueError` si le pas h n'est pas strictement positif. |
| `main` | `04_gradient_energie.py` | Calcule énergies, gradients et forces pour les deux systèmes, vérifie ∇U = K x pour les chariots, compare les différences finies au gradient exact et mesure leur erreur pour trois pas. |
| `formater_nombre`, `formater_vecteur`, `formater_bool` | `affichage.py` | Mettent en forme les résultats : 4 décimales sans `-0.0000`, vecteurs entre parenthèses, booléens en `vrai` ou `faux`. |

`gradient_chariots` n'appelle pas `matrice_raideur` : la comparaison de ∇U avec K x, faite dans le script à l'aide de `matrice_raideur` (exercice 1.3) et de `produit_matrice_vecteur` (exercice 1.2), est donc une vérification indépendante. Les fonctions de différence finie reçoivent la fonction à dériver en argument ; le script leur passe une expression `lambda` qui fige les paramètres des ressorts. Ni l'opérateur `@`, ni `np.linalg`, ni `np.gradient` ne sont utilisés dans le module et le script.

### Données

**Chariots.** Système 1 de l'exercice 1.3 : k1 = 3.0 N/m, k2 = 1.0 N/m, k3 = 3.0 N/m. x = (x1, x2) est le vecteur des déplacements des deux chariots à partir de l'équilibre, en m, mesurés sur le même axe horizontal orienté vers la droite. Configurations étudiées : (2.0, 1.0), (1.0, 1.0), (1.0, -1.0) et (0.0, 0.0).

**Palet.** Un palet glisse sans frottement sur une table horizontale ; il est relié au point fixe O par un ressort articulé, de raideur k = 2.0 N/m et de longueur à vide L0 = 2.0 m, qui travaille en traction comme en compression. Repère : origine O, axe 1 horizontal vers la droite, axe 2 vers le haut, dans le plan de la table. Points étudiés, en m : P = (3.0, 4.0), ressort étiré ; Q = (0.6, -0.8), ressort comprimé ; S = (1.2, 1.6), à la distance L0 de O ; O = (0.0, 0.0).

**Pas des différences finies.** h = 0.1 m sur les chariots ; h = 10⁻⁵ m pour le contrôle du gradient du palet ; h = 0.1, 0.01 et 0.001 m pour la mesure de l'erreur au point P.

### Tests (`tests/test_gradient.py`)

Dix-huit cas, écrits à partir du calcul à la main.

| Groupe | Cas couverts | Tolérance |
|---|---|---|
| Énergies | Chariots en (2.0, 1.0) ; palet en P | `abs=1e-12` |
| Gradient des chariots | (2.0, 1.0), (1.0, 1.0), (1.0, -1.0), (0.0, 0.0) | `abs=1e-12` |
| Gradient du palet | P, Q, S | `abs=1e-12` |
| Différences finies sur les chariots | Différence avant et différence centrée, h = 0.1 m | `abs=1e-9` |
| Contrôle par différence finie | Différence centrée du palet en P et en Q, h = 10⁻⁵ m, comparée aux gradients calculés à la main | `abs=1e-6` |
| Non-modification | Le vecteur p est inchangé après l'appel de chaque fonction de différence finie | égalité exacte (`np.array_equal`) |
| Exceptions | Gradient du palet en O ; pas nul ; vecteur de forme `(3,)` | `ValueError` attendue |

Les fonctions passées aux différences finies dans les tests (`energie_chariots_ref`, `energie_palet_ref`) sont écrites en dur dans le fichier de tests, sans appeler les fonctions du module : une erreur dans `energie_chariots` ou `energie_palet` ne fait échouer que leurs propres tests.

### Lancement

À exécuter depuis la racine du dépôt :

```
source .venv/Scripts/activate
python exercices-math/04_gradient_energie.py
python -m pytest -v tests/test_gradient.py
```

### Résultats clés

| Chariots, configuration x (m) | Énergie U | Gradient ∇U | Force F = −∇U |
|---|---|---|---|
| (2.0, 1.0) | 8.0000 J | (7.0000, 2.0000) N | (-7.0000, -2.0000) N |
| (1.0, 1.0) | — | (3.0000, 3.0000) N | — |
| (1.0, -1.0) | — | (5.0000, -5.0000) N | — |

| Palet, point (m) | Énergie U | Force F = −∇U | Norme de F |
|---|---|---|---|
| P = (3.0, 4.0) | 9.0000 J | (-3.6000, -4.8000) N | 6.0000 N |
| Q = (0.6, -0.8) | 1.0000 J | (1.2000, -1.6000) N | 2.0000 N |
| S = (1.2, 1.6) | 0.0000 J | (0.0000, 0.0000) N | 0.0000 N |
| O = (0.0, 0.0) | — | gradient non défini | — |

| Pas h (m) | Erreur de la différence avant | Erreur de la différence centrée |
|---|---|---|
| 0.1 | 1.14e-01 N | 3.84e-04 N |
| 0.01 | 1.13e-02 N | 3.84e-06 N |
| 0.001 | 1.13e-03 N | 3.84e-08 N |

- **Tests** : `python -m pytest -v tests/test_gradient.py` affiche 18 passed ; `python -m pytest -v` affiche 66 passed pour l'ensemble du dépôt.
- **Énergie et matrice de raideur** : le gradient de l'énergie des chariots s'écrit ∇U = K x, avec la même matrice de raideur que celle obtenue par la deuxième loi de Newton à l'exercice 1.3 ; la méthode de l'énergie évite d'avoir à gérer le signe de chaque force.
- **Modes propres** : en x = (1.0, 1.0), ∇U = 3.0 x ; en x = (1.0, -1.0), ∇U = 5.0 x. Les facteurs 3.0 et 5.0 N/m sont les valeurs propres de K : dans la direction d'un vecteur propre, la force de rappel est colinéaire au déplacement.
- **Palet** : ∇U est colinéaire au vecteur position p, donc perpendiculaire aux courbes de niveau de U, qui sont des cercles centrés en O. La force est dirigée vers O lorsque le ressort est étiré (P) et s'en éloigne lorsqu'il est comprimé (Q) ; en S, le ressort est à sa longueur à vide et le palet est en équilibre.
- **Différences finies** : sur les chariots, dont l'énergie est un polynôme de degré 2, la différence centrée donne la dérivée exacte et la différence avant la dépasse de (h/2) · ∂²U/∂xᵢ², soit (7.2000, 2.2000) N au lieu de (7.0000, 2.0000) N. Sur le palet, quand h est divisé par 10, l'erreur de la différence avant est divisée par 10 et celle de la différence centrée par 100 : elles sont en O(h) et en O(h²).

## Exercice 1.5 — Espérance, variance, écart-type et loi normale (`05_dispersion_poulets.py` et `statistiques.py`)

**Objectif** : calculer à la main puis avec NumPy l'espérance, la variance et l'écart-type d'une loi discrète et d'un échantillon, modéliser le poids des poulets d'un lot par une loi normale, calculer sa densité et vérifier la règle 68-95-99.7 sur un lot simulé.

### Contenu

| Fonction | Fichier | Rôle |
|---|---|---|
| `esperance` | `statistiques.py` | Renvoie l'espérance Σ pᵢ xᵢ d'une loi discrète ; lève `ValueError` si les vecteurs sont vides, n'ont pas exactement un axe, ont des formes différentes, si une probabilité est négative ou si leur somme s'écarte de 1 de plus de 10⁻⁹. |
| `variance` | `statistiques.py` | Renvoie la variance Σ pᵢ (xᵢ − μ)², dans l'unité de X au carré ; appelle `esperance`, dont elle hérite les contrôles. |
| `ecart_type` | `statistiques.py` | Renvoie la racine carrée de la variance, dans l'unité de X. |
| `moyenne` | `statistiques.py` | Renvoie la moyenne d'un échantillon, traité comme une loi discrète de probabilités toutes égales à 1/n ; appelle `esperance`. Lève `ValueError` si l'échantillon est vide. |
| `ecart_type_echantillon` | `statistiques.py` | Renvoie l'écart-type d'un échantillon, la somme des carrés des écarts étant divisée par n ; appelle `ecart_type`. |
| `densite_normale` | `statistiques.py` | Renvoie la densité de la loi normale N(μ, σ²) en x, dans l'inverse de l'unité de x ; lève `ValueError` si σ n'est pas strictement positif. |
| `proportion_dans_intervalle` | `statistiques.py` | Renvoie la part des valeurs comprises dans [a, b], bornes incluses, calculée comme la moyenne de l'indicatrice ; lève `ValueError` si a > b. |
| `main` | `05_dispersion_poulets.py` | Calcule les indicateurs des pertes journalières et de l'échantillon, les densités de la loi normale, puis simule deux lots de poulets. |
| `formater_pourcentage` | `affichage.py` | Met en forme une proportion en pourcentage à 2 décimales ; ajoutée aux fonctions de formatage de l'exercice 1.4. |

Les fonctions s'appellent en chaîne (`ecart_type_echantillon` → `ecart_type` → `variance` → `esperance`) : les contrôles d'entrée ne sont écrits qu'une fois. Ni `np.mean`, ni `np.std`, ni `scipy` ne sont utilisés dans le module et le script : `np.mean` et `np.std` servent uniquement de référence dans deux tests de concordance.

### Données

- **Pertes journalières** (poulets perdus par jour, valeurs 0.0 à 3.0) : lot A, probabilités (0.4, 0.3, 0.2, 0.1) ; lot B, mieux suivi, probabilités (0.7, 0.2, 0.1, 0.0) ; loi certaine, X = 2.0 avec la probabilité 1, cas limite de contrôle.
- **Échantillon de huit poulets**, en kg : (2.3, 1.7, 2.1, 1.9, 2.3, 1.9, 1.9, 1.9).
- **Lot réaliste de douze poulets**, en kg, réservé aux tests de concordance.
- **Loi normale du poids d'un lot** : μ = 2.0 kg, σ = 0.2 kg ; fourchette vendable [1.8, 2.4] kg.
- **Simulation** : générateur `np.random.default_rng(2026)`, un lot de 1 000 poulets puis un lot de 100 000 poulets, tirés dans cet ordre.

### Tests (`tests/test_statistiques.py`)

Vingt-trois cas, écrits à partir du calcul à la main.

| Groupe | Cas couverts | Tolérance |
|---|---|---|
| Espérance | Lots A et B | `abs=1e-12` |
| Variance et écart-type | Lots A et B ; écart-type de la loi certaine | `abs=1e-12` |
| Échantillon | Moyenne et écart-type des huit poulets ; écart-type d'un échantillon de valeurs égales | `abs=1e-12` |
| Concordance avec NumPy | `moyenne` et `ecart_type_echantillon` comparées à `np.mean` et `np.std` sur le lot réaliste | `abs=1e-12` |
| Loi normale | Densité en μ, μ + σ et μ − σ | `abs=1e-12` |
| Proportion | Huit poulets dans [1.8, 2.2] kg et dans [2.5, 3.0] kg | `abs=1e-12` |
| Exceptions | Somme des probabilités différente de 1 ; probabilité négative ; formes différentes ; échantillon vide ; σ nul ; a > b | `ValueError` attendue |

### Lancement

À exécuter depuis la racine du dépôt :

```
source .venv/Scripts/activate
python exercices-math/05_dispersion_poulets.py
python -m pytest -v tests/test_statistiques.py
```

### Résultats clés

| Loi | Espérance | Variance | Écart-type |
|---|---|---|---|
| Lot A | 1.0000 poulet/jour | 1.0000 | 1.0000 poulet/jour |
| Lot B | 0.4000 poulet/jour | 0.4400 | 0.6633 poulet/jour |
| Loi certaine | 2.0000 | 0.0000 | 0.0000 |

| Simulation | Moyenne | Écart-type | Part à 1σ | Part à 2σ | Part à 3σ |
|---|---|---|---|---|---|
| N = 1 000 | 2.0042 kg | 0.2061 kg | 67.60 % | 94.50 % | 99.60 % |
| N = 100 000 | 1.9999 kg | 0.1994 kg | 68.36 % | 95.55 % | 99.74 % |

- **Tests** : `python -m pytest -v tests/test_statistiques.py` affiche 23 passed ; `python -m pytest -v` affiche 89 passed pour l'ensemble du dépôt.
- **Lots A et B** : le lot B perd moins en moyenne et de façon plus régulière. La formule de König-Huygens, Var(X) = E[X²] − E[X]², est vérifiée par le script sur le lot A.
- **Échantillon** : moyenne 2.0000 kg, écart-type 0.2000 kg ; 62.50 % des huit poulets tombent dans [μ − σ, μ + σ], contre 68.27 % pour la loi normale : avec huit valeurs, une proportion ne peut varier que par pas de 1/8.
- **Densité** : 1.9947 kg⁻¹ en μ et 1.2099 kg⁻¹ en μ ± σ. Une densité n'est pas une probabilité : elle peut dépasser 1, seule l'aire sous la courbe vaut 1.
- **Simulation** : la règle 68-95-99.7 est retrouvée à 0.1 point près sur 100 000 tirages, et l'écart se réduit quand le lot grandit. La même graine et le même ordre de tirage donnent des résultats identiques d'une machine à l'autre.
- **Fourchette vendable** : 81.92 % des poulets simulés pèsent entre 1.8 et 2.4 kg, soit environ 819 poulets sur un lot de 1 000. La règle 68-95-99.7 le prévoit en découpant la cloche : 34.13 % entre μ − σ et μ, plus 47.73 % entre μ et μ + 2σ, soit 81.86 %.
