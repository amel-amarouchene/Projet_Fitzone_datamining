import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.chargement import charger_et_nettoyer

COUT_SEANCE = 20
NB_ABONNES_FITZONE = 10_000

VARIABLES_PROFIL = ["anciennete_mois", "prix_mensuel_eur", "distance_km",
                    "visites_par_mois", "seances_coaching", "reclamations"]


def standardiser(donnees):
    X = StandardScaler().fit_transform(donnees[VARIABLES_PROFIL])
    print("Moyennes après standardisation (doivent valoir 0) :", X.mean(axis=0).round(2))
    return X


def analyser_q7_q8():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    os.makedirs("resultats/figures", exist_ok=True)
    os.makedirs("resultats/tableaux", exist_ok=True)

    donnees = charger_et_nettoyer()
    print("Nombre d'abonnes apres nettoyage :", len(donnees))
    X = standardiser(donnees)

    print("\nTermine : tableaux dans resultats/tableaux/, figures dans resultats/figures/")


if __name__ == "__main__":
    analyser_q7_q8()

