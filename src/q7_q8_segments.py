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
    print("Moyennes apres standardisation (doivent valoir 0) :", X.mean(axis=0).round(2))
    return X


def methode_du_coude(X):
    valeurs_k = list(range(1, 9))
    inerties = []
    for k in valeurs_k:
        modele = KMeans(n_clusters=k, n_init=10, random_state=42)
        modele.fit(X)
        inerties.append(modele.inertia_)

    gains = [float("nan")]
    for i in range(1, len(inerties)):
        gains.append(inerties[i - 1] - inerties[i])

    choix_k = pd.DataFrame({"k": valeurs_k, "inertie": inerties, "gain": gains})
    print("\nQ7 : inertie et gain pour chaque k")
    print(choix_k.round(1))

    figure, axe = plt.subplots(figsize=(7, 4))
    axe.plot(choix_k["k"], choix_k["inertie"], marker="o")
    axe.set_xlabel("Nombre de groupes k")
    axe.set_ylabel("Inertie")
    axe.set_title("Methode du coude")
    figure.tight_layout()
    figure.savefig("resultats/figures/q7_coude.png", dpi=150)
    plt.close(figure)
    return choix_k


def analyser_q7_q8():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    os.makedirs("resultats/figures", exist_ok=True)
    os.makedirs("resultats/tableaux", exist_ok=True)

    donnees = charger_et_nettoyer()
    print("Nombre d'abonnes apres nettoyage :", len(donnees))
    X = standardiser(donnees)

    choix_k = methode_du_coude(X)

    print("\nTermine : tableaux dans resultats/tableaux/, figures dans resultats/figures/")


if __name__ == "__main__":
    analyser_q7_q8()

