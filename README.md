# FitZone — Pourquoi les abonnés partent, et ce que ça coûte

Projet de fin de module Data Mining · B3 ECE · Sujet 1 : FitZone

**Équipe :** Dany Agsous · Amel Amarouchene · Salma Bellamou · Yastene AISSAT · Chedi Jaballi

FitZone, c'est 14 salles de sport en Île-de-France et environ 10 000 abonnés. En un an, les résiliations ont augmenté de 30 %, et chaque responsable de salle a sa propre explication : le soir, le prix, la distance. Le comité de direction nous a posé 9 questions pour remplacer ces intuitions par des chiffres. Ce dépôt contient le code, les résultats et la démarche de chaque question.

---

## L'essentiel en trois points

1. **Ce n'est ni le créneau du soir, ni le prix qui font partir.** Ceux qui partent viennent peu, sont arrivés récemment et se plaignent.
2. **Quatre profils d'abonnés, dont deux très fragiles.** Les Insatisfaits et les Abonnés éloignés ne pèsent que 39 % des abonnés, mais 61 % des pertes.
3. **Trois décisions applicables tout de suite** représentent un potentiel de plus de 300 000 € par an (voir la synthèse en bas de page).

---

## Lancer le projet

Depuis la racine du projet, installer une fois :

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS / Linux : source .venv/bin/activate)
pip install -r requirements.txt
```

Puis tout lancer d'un coup (Q1 à Q9, environ 15 secondes) :

```bash
python lancer_tout.py
```

Le script lance les cinq parties l'une après l'autre, puis affiche un bilan. Si une partie échoue, les suivantes tournent quand même et l'erreur est indiquée à la fin.

Chaque partie peut aussi s'exécuter seule, toujours depuis la racine :

```bash
python -m src.q1_q2_exploration   # Q1-Q2 (Dany)
python -m src.q3_q4_regression    # Q3-Q4 (Amel)
python -m src.q5_q6_ciblage       # Q5-Q6 (Salma)
python -m src.q7_q8_segments      # Q7-Q8 (Yastene)
python -m src.q9_atypiques        # Q9    (Chedi)
```

Les figures sont enregistrées dans `resultats/figures/`, les tableaux dans `resultats/tableaux/`, toujours préfixés par le numéro de la question (`q5_…`).

## Organisation du dépôt

```
Projet_Fitzone_datamining/
├── data/                  FitZone_abonnes.csv, FitZone_salles.csv (données brutes)
├── src/
│   ├── chargement.py      nettoyage commun à toutes les questions
│   ├── q1_q2_exploration.py
│   ├── q3_q4_regression.py
│   ├── q5_q6_ciblage.py
│   ├── q7_q8_segments.py
│   └── q9_atypiques.py
├── resultats/
│   ├── figures/           graphiques (PNG)
│   └── tableaux/          tableaux de résultats (CSV)
├── rapport/               un rapport détaillé par question (q1_q2.md … q9.md)
├── slides/                le PDF de la présentation
├── lancer_tout.py         lance tout le projet (Q1 à Q9)
├── requirements.txt
└── README.md
```

## Règles communes du groupe

- **Un seul nettoyage pour tout le monde** (`src/chargement.py`) : les cinq parties partent exactement des mêmes 794 abonnés, donc leurs réponses ne peuvent pas se contredire.
- **`random_state=42`** partout, pour que chaque résultat soit reproductible.
- **Standardisation** dès qu'un algorithme calcule des distances (kNN, k-means, DBSCAN) : sinon la variable aux plus grands nombres décide seule.
- **Hypothèses communes :** une séance de coaching coûte **20 €** à FitZone ; les montants sont ramenés à l'échelle de **10 000 abonnés** (× 10 000 / 794).

## Les données

Le fichier brut contient 840 lignes. Avant le moindre calcul, `chargement.py` :

| Problème trouvé | Ce qu'on a fait |
|---|---|
| 40 lignes en double | supprimées |
| 6 valeurs impossibles (prix nul ou négatif, ancienneté négative) | lignes retirées |
| 20 nombres de séances de coaching manquants | complétés par la valeur médiane de la formule de l'abonné |
| 20 créneaux manquants | marqués « non renseigné » |
| Distance livrée en mètres | convertie en kilomètres |
| Fichier des salles séparé | fusionné avec celui des abonnés |

Il reste **794 abonnés fiables**, dont 24 % ont résilié.

---

## Démarche question par question

Le rapport complet de chaque question (méthode détaillée, graphiques expliqués, limites) est dans le dossier `rapport/`.

### Q1 — Qu'est-ce qui distingue un abonné qui reste d'un abonné qui part ? (Dany)

- **Ce qu'on a compris :** décrire les partants face aux restants, et tester deux théories du comité : « les abonnés du soir sont les plus fidèles » et « c'est le prix qui fait partir ».
- **Méthode et pourquoi :** comparaison des moyennes et des taux de départ par tranche, puis tests statistiques (Welch, chi², Fisher). Les deux théories sont testées **à formule égale**, car la formule influence à la fois le prix, le créneau et le départ.
- **Ce qu'on en conclut :** quatre vrais signaux. Sous 10 visites par mois, 49 % des abonnés partent, contre 4,5 % au-delà de 20. Avant 6 mois d'ancienneté : 45 %. Dès 2 réclamations : 42 %, contre 19 % sans réclamation. En Essentiel : 35 %, contre 6 % en Premium. Le soir (23 %) n'est pas plus fidèle que la moyenne. À formule égale, partants et restants paient presque le même prix (moins de 1 € d'écart).

![Taux de résiliation par variable](resultats/figures/q1_taux_par_variable.png)

### Q2 — La distance domicile-salle explique-t-elle tout ? (Dany)

- **Méthode et pourquoi :** un kNN (k = 31, la méthode de classification du cours), avec des données standardisées, évalué par l'AUC en validation croisée sur 5 plis. On compare le modèle avec et sans la distance. Règle de décision : si la perte d'AUC est plus petite que l'écart-type, la distance n'apporte rien de significatif.
- **Ce qu'on en conclut :** avec la distance seule, l'AUC vaut 0,53, à peine mieux que le hasard (0,50). Sans la distance, le modèle complet passe de 0,747 à 0,738 : la perte (0,009) est plus petite que l'écart-type (0,032). **La distance compte un peu (15 % de départs à moins d'1 km, 32 % au-delà de 8 km), mais elle n'explique pas les départs.**

### Q3 — Combien de fois viendra par mois un abonné qui signe demain ? (Amel)

- **Ce qu'on a compris :** prévoir la fréquentation avec ce qu'on connaît le jour de la signature : la formule, le créneau et la distance.
- **Méthode et pourquoi :** régression linéaire, testée sur 30 % d'abonnés jamais vus par le modèle. Le prix est écarté car il fait doublon avec la formule.
- **Ce qu'on en conclut :** l'erreur baisse de 27 % par rapport à une prévision « tout le monde à la moyenne » (RMSE de 3,4 visites contre 4,6). Un Premium du soir viendra environ 23 fois par mois, contre 13 à 16 pour les autres formules, à **±7 visites près** (95 % des cas).

### Q4 — De quoi dépend vraiment la fréquentation ? (Amel)

- **Méthode et pourquoi :** même régression avec toutes les variables d'un abonné déjà connu. Pour mesurer le poids de chaque facteur, on le retire et on regarde combien le modèle perd.
- **Ce qu'on en conclut :** le modèle explique 67 % de la fréquentation, avec une marge de **±5 visites**. **Le coaching domine tout le reste** : chaque séance va avec environ 2 visites de plus par mois, et chaque réclamation avec une visite de moins. C'est un lien, pas forcément une cause.

![Résidus du modèle Q4](resultats/figures/q4_residus.png)

### Q5 — 400 abonnés en fin d'engagement, 80 appels possibles : lesquels appeler ? (Salma)

- **Méthode et pourquoi :** un kNN donne à chaque abonné un score de risque de départ. Le k est choisi par validation croisée (AUC) : 31, pour ne pas aller au bout de la liste testée. On appelle les 20 % de scores les plus élevés, et on compare au hasard.
- **Ce qu'on a vérifié :** sur le jeu de test, l'AUC vaut 0,75. Le résultat est confirmé sur 5 découpages différents des données.
- **Ce qu'on en conclut :** **le ciblage touche deux fois plus de futurs partants que le hasard** (46 % des appelés seraient vraiment partis, contre 23 %). Le profil à appeler : Essentiel, environ 11 mois d'ancienneté, peu de visites. Avec nos hypothèses (5 € l'appel, 30 % de réussite, 6 mois gardés), environ 1 200 € par mois de plus qu'au hasard.

![Ciblage kNN contre hasard](resultats/figures/q6_knn_hasard.png)

### Q6 — Si on double l'équipe d'appel, récupère-t-on deux fois plus de monde ? (Salma)

- **Ce qu'on en conclut :** **non**. En passant à 160 appels, on joint 77 % de partants en plus, pas 100 % : les appels supplémentaires visent des abonnés moins à risque (17 partants trouvés au lieu de 22 sur les premiers). Le doublement reste rentable avec nos hypothèses (environ +1 500 € par mois), mais ce gain varie de 800 à 1 600 € selon l'échantillon : **à tester un mois avant d'embaucher**.

### Q7 — Combien de types d'abonnés a-t-on réellement ? (Yastene)

- **Ce qu'on a compris :** le marketing veut quatre messages, avec des noms parlants. On regroupe les abonnés qui se ressemblent, sans dire à l'algorithme qui part.
- **Méthode et pourquoi :** k-means sur 6 variables standardisées (ancienneté, prix, distance, visites, coaching, réclamations), avec `n_init=10`. Le coude est mou et la silhouette préfère 2 groupes (0,43) ; mais 2 groupes ne font que séparer les Premium des autres. Comme dans le cours, **le métier tranche** : 4 groupes (silhouette de 0,27, presque autant que 0,28 pour 3).
- **Ce qu'on a vérifié :** en relançant k-means avec 5 autres graines, 98,6 % à 100 % des abonnés retombent dans le même groupe.
- **Ce qu'on en conclut :**

| Segment | Abonnés | Ce qui le définit | Départs | Message |
|---|---|---|---|---|
| Piliers Premium | 21 % | 5 ans d'ancienneté, Premium, beaucoup de coaching | 6 % | « Merci de votre fidélité : parrainez un proche. » |
| Réguliers tranquilles | 39 % | dans la moyenne, aucune réclamation | 19 % | « Essayez la formule au-dessus : un mois offert. » |
| Insatisfaits | 24 % | 1,3 réclamation en moyenne | 38 % | « Vous nous avez signalé un problème : voici ce que nous avons changé. » |
| Abonnés éloignés | 15 % | 6,6 km de leur salle | 36 % | « Venez dans la salle FitZone la plus proche de chez vous ou du travail. » |

![Les quatre segments face au départ](resultats/figures/q7_resiliation_segments.png)

### Q8 — Quel groupe rapporte, lequel coûte, lequel ne mérite pas un euro ? (Yastene)

- **Méthode et pourquoi :** marge d'un abonné = prix − séances de coaching × 20 €. Les pertes dues aux départs sont comptées en marge (un abonné parti ne paie plus, mais on ne paie plus son coaching). On vérifie ensuite la réponse pour un coût de séance de 0 à 40 €.
- **Ce qu'on en conclut :**
  - **Rapporte le plus :** les Réguliers tranquilles, environ 93 000 € de marge par mois à l'échelle de FitZone. En chiffre d'affaires brut, ce sont les Piliers Premium, mais 77 % de ce qu'ils paient repart en coaching.
  - **Coûte le plus :** les Piliers Premium (environ 102 000 € de coaching par mois).
  - **Ne mérite pas un euro de fidélisation :** les Piliers Premium, qui ne partent presque pas (6 %).
  - Cette réponse reste la même dès 3,50 € la séance. Si les Insatisfaits partaient autant que les Réguliers, FitZone garderait 473 abonnés, soit environ 128 000 € sur un an.

![Revenus, coaching et pertes par segment](resultats/figures/q8_bilan_segments.png)

### Q9 — Les abonnés qui ne ressemblent à personne (Chedi)

- **Méthode et pourquoi :** DBSCAN, car k-means range chaque abonné dans un groupe même s'il ne ressemble à personne. Mêmes 6 variables que la Q7, standardisées. minPts = 12 (2 × 6 colonnes, règle du cours) et ε = 2,03, lu là où la courbe des distances au 12ᵉ voisin décolle (quantile 95 %).
- **Ce qu'on a vérifié :** en faisant varier ε de −20 % à +20 %, on retrouve toujours le même noyau d'abonnés (un ε plus petit en ajoute d'autres, un ε plus grand n'en garde qu'une partie). La boîte à moustaches, qui regarde une seule colonne à la fois, en signale 114 : elle prend chaque valeur extrême pour un atypique, alors que DBSCAN cherche les profils entiers isolés.
- **Ce qu'on en conclut :** **12 atypiques (1,5 %), soit environ 150 chez FitZone**, et aucun n'a résilié. Parmi eux, 5 « super-utilisateurs » du coaching (6 à 9 séances par mois) coûtent plus qu'ils ne paient : environ **−3 400 € par mois**, soit 41 000 € par an. Mais le vrai sujet n'est pas l'atypique : 90 abonnés ont une marge négative, dont seulement 6 atypiques. C'est le coaching inclus sans limite qui coûte.

![Les atypiques sur visites et coaching](resultats/figures/q9_atypiques_visites_coaching.png)

---

## Synthèse : trois décisions pour FitZone

| Décision | Pourquoi (le chiffre) | Gain attendu |
|---|---|---|
| **1. Plafonner le coaching inclus à 3 séances par mois**, et facturer les suivantes | Les Piliers Premium dépensent 77 % de leur abonnement en coaching (Q8) ; 5 super-utilisateurs coûtent plus qu'ils ne paient (Q9). Le plafond ne touche que 33 abonnés sur 794 (4 %) ; le Premium moyen prend 2,3 séances. | 61 séances au-delà de 3 par mois sur l'échantillon, soit 1 220 € par mois, **≈ 184 000 € par an** à l'échelle de FitZone, que ces séances soient facturées ou plus payées au coach |
| **2. Traiter et suivre chaque réclamation des Insatisfaits** | Dès 2 réclamations, 42 % de départs (Q1) ; chaque réclamation va avec une visite de moins par mois (Q4) ; les Insatisfaits partent deux fois plus que les Réguliers (Q7). | S'ils retombaient à 19 % de départs : 473 abonnés gardés, **≈ 128 000 € par an** (Q8) |
| **3. Appeler chaque mois les 80 abonnés au plus fort risque**, désignés par le score kNN | Deux fois plus de futurs partants joints qu'au hasard, avec la même équipe (Q5). Doubler l'équipe ne double pas le résultat (Q6). | **≈ 14 000 € par an** de plus qu'un appel au hasard (+1 200 € par mois) |

**Au total, un potentiel de plus de 300 000 € par an.** Les gains ne s'additionnent pas parfaitement (un Insatisfait peut aussi faire partie des appelés), et ils reposent sur des hypothèses : 20 € la séance, un échantillon représentatif des 10 000 abonnés, 30 % de réussite des appels. Nous recommandons de **tester chaque décision sur un mois** avant de la généraliser.

## Limites

- **Un échantillon de 794 abonnés :** le passage à 10 000 suppose qu'il est représentatif ; les montants sont des ordres de grandeur.
- **Aucun coût réel dans les données :** les 20 € la séance sont une hypothèse (testée de 0 à 40 € en Q8), et les marges ne comptent ni le loyer ni le personnel.
- **Des liens, pas des causes :** les réclamations, le coaching ou la distance vont avec les départs ou la fréquentation, sans que l'on puisse prouver qu'ils les provoquent.
- **Des segments qui se recouvrent en partie** (silhouette de 0,27) : la frontière entre certains profils est floue.
