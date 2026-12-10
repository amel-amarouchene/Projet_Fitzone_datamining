# Q9 : les abonnés atypiques (DBSCAN) et ce qu'ils coûtent
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from src.chargement import charger_et_nettoyer

COUT_SEANCE = 20 
NB_ABONNES_FITZONE = 10_000   

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)

os.makedirs("resultats/figures", exist_ok=True)
os.makedirs("resultats/tableaux", exist_ok=True)

donnees = charger_et_nettoyer()
print("Nombre d'abonnes apres nettoyage :", len(donnees))
variables_profil = ["anciennete_mois", "prix_mensuel_eur", "distance_km",
                    "visites_par_mois", "seances_coaching", "reclamations"]
# Standardise, car DBSCAN calcule des distances
X = StandardScaler().fit_transform(donnees[variables_profil])
# minPts = 2 x le nombre de colonnes (règle du cours)
MIN_PTS = 2 * len(variables_profil)
print("minPts =", MIN_PTS)
# ε lu là où la courbe des distances au 12e voisin décolle (quantile 95 %)
voisins = NearestNeighbors(n_neighbors=MIN_PTS).fit(X)
distances, _ = voisins.kneighbors(X)
distance_k = np.sort(distances[:, -1])

EPS = np.quantile(distance_k, 0.95)
print(f"ε (quantile 95 % des distances) = {EPS:.2f} écarts-types")

figure, axe = plt.subplots(figsize=(8, 4))
axe.plot(distance_k)
axe.axhline(EPS, color="red", linestyle="--", label=f"ε = {EPS:.2f} (quantile 95 %)")
axe.set_xlabel("Abonnés, triés par distance")
axe.set_ylabel(f"Distance au {MIN_PTS}e voisin")
axe.set_title("Q9 - Choix de ε : la courbe décolle pour les derniers abonnés")
axe.legend()
figure.tight_layout()
figure.savefig("resultats/figures/q9_choix_epsilon.png", dpi=150)
plt.close(figure)

# Un abonné est atypique (-1) s'il a trop peu de voisins proches
etiquettes = DBSCAN(eps=EPS, min_samples=MIN_PTS).fit_predict(X)

donnees["atypique"] = (etiquettes == -1).astype(int)
nb_atypiques = donnees["atypique"].sum()
print("\n--- Q9 : résultat de DBSCAN ---")
print(pd.Series(etiquettes).value_counts().rename("abonnes"))
print(f"Abonnés atypiques : {nb_atypiques} sur {len(donnees)} ({nb_atypiques / len(donnees):.1%})")

# Stabilité : on fait varier ε de -20 % à +20 %
atypiques_reference = set(donnees.index[donnees["atypique"] == 1])
lignes = []
for facteur in [0.8, 0.9, 1.0, 1.1, 1.2]:
    autres = DBSCAN(eps=EPS * facteur, min_samples=MIN_PTS).fit_predict(X)
    atypiques_autres = set(donnees.index[autres == -1])
    lignes.append({
        "epsilon": round(EPS * facteur, 2),
        "atypiques": len(atypiques_autres),
        "en_commun_avec_la_reference": len(atypiques_autres & atypiques_reference),
    })
stabilite = pd.DataFrame(lignes)
print("\n--- Q9 : stabilité quand ε varie ---")
print(stabilite)
stabilite.to_csv("resultats/tableaux/q9_stabilite_epsilon.csv", index=False, encoding="utf-8-sig")

# Comparaison avec la boîte à moustaches, qui regarde une colonne à la fois
hors_boite = pd.DataFrame(index=donnees.index)
for colonne in variables_profil:
    q1 = donnees[colonne].quantile(0.25)
    q3 = donnees[colonne].quantile(0.75)
    iqr = q3 - q1
    hors_boite[colonne] = (donnees[colonne] < q1 - 1.5 * iqr) | (donnees[colonne] > q3 + 1.5 * iqr)

print("\n--- Q9 : valeurs hors de la boîte à moustaches, colonne par colonne ---")
print(hors_boite.sum().rename("abonnes"))


donnees["atypique_boite"] = hors_boite.any(axis=1).astype(int)
comparaison = pd.crosstab(donnees["atypique"], donnees["atypique_boite"],
                          rownames=["DBSCAN"], colnames=["boîte à moustaches"])
print("\n--- Q9 : DBSCAN contre boîte à moustaches (1 = atypique) ---")
print(comparaison)
comparaison.to_csv("resultats/tableaux/q9_dbscan_contre_boite.csv", encoding="utf-8-sig")

figure, axe = plt.subplots(figsize=(9, 5))
axe.boxplot(X)
axe.set_xticklabels(variables_profil, rotation=30, ha="right")
axe.set_ylabel("Valeur standardisée (écarts-types)")
axe.set_title("Q9 - Boîtes à moustaches : une colonne à la fois")
figure.tight_layout()
figure.savefig("resultats/figures/q9_boites_a_moustaches.png", dpi=150)
plt.close(figure)

# Portrait des atypiques face aux autres abonnés
portrait = donnees.groupby("atypique")[variables_profil + ["resilie"]].mean().T
portrait.columns = ["autres_abonnes", "atypiques"]
print("\n--- Q9 : moyennes des atypiques et des autres ---")
print(portrait.round(2))
portrait.round(2).to_csv("resultats/tableaux/q9_portrait_atypiques.csv", encoding="utf-8-sig")

formules = pd.crosstab(donnees["atypique"], donnees["formule"], normalize="index")
formules.index = ["autres_abonnes", "atypiques"]
print("\n--- Q9 : formules (part de chaque groupe) ---")
print(formules.round(2))


liste = donnees[donnees["atypique"] == 1][["abonne_id", "formule"] + variables_profil + ["resilie"]]
liste.to_csv("resultats/tableaux/q9_liste_atypiques.csv", index=False, encoding="utf-8-sig")

figure, axe = plt.subplots(figsize=(8, 5))
normaux = donnees[donnees["atypique"] == 0]
atypiques = donnees[donnees["atypique"] == 1]
axe.scatter(normaux["visites_par_mois"], normaux["seances_coaching"],
            s=12, color="lightgray", label="autres abonnés")
axe.scatter(atypiques["visites_par_mois"], atypiques["seances_coaching"],
            s=40, color="red", label="atypiques (DBSCAN)")
axe.set_xlabel("Visites par mois")
axe.set_ylabel("Séances de coaching par mois")
axe.set_title("Q9 - Où se trouvent les abonnés atypiques")
axe.legend()
figure.tight_layout()
figure.savefig("resultats/figures/q9_atypiques_visites_coaching.png", dpi=150)
plt.close(figure)

# Marge = prix - séances x 20 €, puis passage à l'échelle de FitZone
donnees["marge_eur"] = donnees["prix_mensuel_eur"] - donnees["seances_coaching"] * COUT_SEANCE

argent = donnees.groupby("atypique")["marge_eur"].agg(["count", "mean", "sum"])
argent.index = ["autres_abonnes", "atypiques"]
argent.columns = ["abonnes", "marge_moyenne_eur", "marge_totale_eur"]
argent["marge_negative"] = [
    ((donnees["atypique"] == 0) & (donnees["marge_eur"] < 0)).sum(),
    ((donnees["atypique"] == 1) & (donnees["marge_eur"] < 0)).sum(),
]
print("\n--- Q9 : marge mensuelle (échantillon) ---")
print(argent.round(1))


echelle = NB_ABONNES_FITZONE / len(donnees)
argent["abonnes_fitzone"] = (argent["abonnes"] * echelle).round()
argent["marge_totale_fitzone_eur"] = (argent["marge_totale_eur"] * echelle).round()
argent.round(2).to_csv("resultats/tableaux/q9_marge_atypiques.csv", encoding="utf-8-sig")

marge_atypiques = argent.loc["atypiques", "marge_totale_eur"]
print(f"\nChez FitZone : environ {argent.loc['atypiques', 'abonnes_fitzone']:.0f} abonnés atypiques, "
      f"dont environ {argent.loc['atypiques', 'marge_negative'] * echelle:.0f} à marge négative.")
if marge_atypiques < 0:
    print(f"=> Oui, on perd de l'argent avec eux : environ {-marge_atypiques * echelle:.0f} €/mois, "
          f"soit {-marge_atypiques * echelle * 12:.0f} € sur 12 mois (si l'échantillon est représentatif).")
else:
    print(f"=> Non, ils rapportent encore environ {marge_atypiques * echelle:.0f} €/mois au total.")

print(f"Attention : {argent['marge_negative'].sum()} abonnés de l'échantillon ont une marge négative, "
      f"et seulement {argent.loc['atypiques', 'marge_negative']} sont atypiques. "
      "Le problème vient du coaching, pas seulement des atypiques.")

print("\nTerminé : tableaux dans resultats/tableaux/, figures dans resultats/figures/")
