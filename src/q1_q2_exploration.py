import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.chargement import charger_et_nettoyer

os.makedirs("resultats/figures", exist_ok=True)
os.makedirs("resultats/tableaux", exist_ok=True)

donnees = charger_et_nettoyer()
print("Nombre d'abonnés après nettoyage :", len(donnees))

taux_global = donnees["resilie"].mean()
print(f"Taux de résiliation global : {taux_global:.1%}")

colonnes_numeriques = [
    "anciennete_mois", "prix_mensuel_eur", "distance_km",
    "visites_par_mois", "seances_coaching", "reclamations",
]

colonnes_comparees = colonnes_numeriques + ["surface_m2", "nb_coachs"]
moyennes = donnees.groupby("resilie")[colonnes_comparees].mean().T
moyennes.columns = ["restants", "partants"]
moyennes["ecart"] = moyennes["partants"] - moyennes["restants"]
print("\n--- Q1 : moyennes des restants et des partants ---")
print(moyennes.round(2))
moyennes.round(2).to_csv("resultats/tableaux/q1_moyennes_partants_restants.csv",
 encoding="utf-8-sig")

def taux_par_groupe(colonne):
    """Taux de résiliation et nombre d'abonnés pour chaque valeur d'une colonne.

    observed=True : on ne garde que les tranches qui contiennent des abonnés.
    On garde le nombre d'abonnés pour ne pas tirer de conclusion sur 5 personnes.
    """
    return donnees.groupby(colonne, observed=True).agg(
        taux_resiliation=("resilie", "mean"),
        abonnes=("resilie", "count"),
    )
donnees["tranche_anciennete"] = pd.cut(
    donnees["anciennete_mois"], [0, 6, 12, 24, 48, np.inf],
    labels=["0-5 mois", "6-11", "12-23", "24-47", "48+"], right=False)
donnees["tranche_visites"] = pd.cut(
    donnees["visites_par_mois"], [0, 10, 15, 20, np.inf],
    labels=["0-9 visites", "10-14", "15-19", "20+"], right=False)
donnees["tranche_reclamations"] = pd.cut(
    donnees["reclamations"], [0, 1, 2, np.inf],
    labels=["0", "1", "2 et +"], right=False)
donnees["tranche_distance"] = pd.cut(
    donnees["distance_km"], [0, 1, 2, 3, 5, 8, np.inf],
    labels=["0-1 km", "1-2", "2-3", "3-5", "5-8", "8+"], right=False)

variables_q1 = ["tranche_anciennete", "tranche_visites", "tranche_reclamations",
 "tranche_distance", "creneau_habituel", "formule"]

figure, axes = plt.subplots(2, 3, figsize=(15, 8))
for variable, axe in zip(variables_q1, axes.flatten()):
    tableau = taux_par_groupe(variable)
    print(f"\n--- Q1 : taux de résiliation par {variable} ---")
    print(tableau.round(3))
    tableau.round(3).to_csv(f"resultats/tableaux/q1_taux_{variable}.csv", encoding="utf-8-sig")

    axe.bar(tableau.index.astype(str), tableau["taux_resiliation"] * 100, color="steelblue")
    axe.axhline(taux_global * 100, color="red", linestyle="--", label="taux global")
    axe.set_title(variable)
    axe.set_ylabel("Résiliations (%)")
    axe.tick_params(axis="x", rotation=30)
axes[0, 0].legend()
figure.suptitle("Q1 - Taux de résiliation par variable")
figure.tight_layout()
figure.savefig("resultats/figures/q1_taux_par_variable.png", dpi=150)
plt.close(figure)

par_creneau = taux_par_groupe("creneau_habituel")
taux_soir = par_creneau.loc["soir", "taux_resiliation"]
ecart_soir = (taux_soir - taux_global) * 100
print(f"\nSoir : {taux_soir:.1%} de résiliation contre {taux_global:.1%} en moyenne "
      f"({ecart_soir:+.1f} points)")


creneau_formule = donnees.pivot_table(index="creneau_habituel", columns="formule",
                                      values="resilie", aggfunc="mean")
print("\n--- Q1 : taux de résiliation par créneau, à formule égale ---")
print(creneau_formule.round(3))
creneau_formule.round(3).to_csv("resultats/tableaux/q1_creneau_a_formule_egale.csv",
 encoding="utf-8-sig")

prix_formule = donnees.pivot_table(index="formule", columns="resilie",
                                   values="prix_mensuel_eur", aggfunc="mean")
prix_formule.columns = ["prix_restants", "prix_partants"]
prix_formule["ecart_eur"] = prix_formule["prix_partants"] - prix_formule["prix_restants"]
print("\n--- Q1 : prix moyen des restants et des partants, à formule égale ---")
print(prix_formule.round(2))
prix_formule.round(2).to_csv("resultats/tableaux/q1_prix_a_formule_egale.csv",
 encoding="utf-8-sig")