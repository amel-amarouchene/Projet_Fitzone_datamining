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