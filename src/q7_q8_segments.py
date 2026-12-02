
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

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)

os.makedirs("resultats/figures", exist_ok=True)
os.makedirs("resultats/tableaux", exist_ok=True)

donnees = charger_et_nettoyer()
print("Nombre d'abonnés après nettoyage :", len(donnees))

variables_profil = ["anciennete_mois", "prix_mensuel_eur", "distance_km",
                    "visites_par_mois", "seances_coaching", "reclamations"]

X = StandardScaler().fit_transform(donnees[variables_profil])
print("Moyennes après standardisation (doivent valoir 0) :", X.mean(axis=0).round(2))