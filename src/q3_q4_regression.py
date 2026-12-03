from narwhals import corr
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Importation du fichier chargement.py
from chargement import charger_et_nettoyer

# Chargement des données nettoyées
df = charger_et_nettoyer()

# Variable cible (y)
y = df['visites_par_mois']

## 2. Colonnes numériques 
cols_abonnes = [
    'visites_par_mois',
    'seances_coaching',
    'prix_mensuel_eur',
    'anciennete_mois',
    'reclamations',
    'distance_domicile_m'
]

# Filtrage des colonnes présentes dans le DataFrame
cols_presentes = [c for c in cols_abonnes if c in df.columns]

# Matrice de corrélation 2D
matrice_corr = df[cols_presentes].corr()

# Affichage terminal
print("--- Coefficients de corrélation avec 'visites_par_mois' ---")
print(matrice_corr['visites_par_mois'].sort_values(ascending=False))


# Graphique 1 : Matrice de Corrélation - FitZone Abonnés
plt.figure(figsize=(8, 6))
sns.heatmap(matrice_corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Matrice de Corrélation - FitZone Abonnés")
plt.tight_layout()


# Export de la matrice de corrélation en PNG
plt.savefig("resultats/figureS/matrice_correlation.png", dpi=300, bbox_inches='tight')

plt.show()

FORMULES = ["Essentiel", "Premium", "Confort"]
CRENEAUX = ["midi", "soir", "variable", "non renseigné"]
VARIABLES_COMPORTEMENT = ["anciennete_mois", "seances_coaching", "reclamations"]

EXEMPLES_NOUVEAUX_ABONNES = pd.DataFrame([
    {"formule": "Essentiel", "creneau_habituel": "matin", "distance_km": 3},
    {"formule": "Confort", "creneau_habituel": "soir", "distance_km": 2},
    {"formule": "Premium", "creneau_habituel": "soir", "distance_km": 2},
])

# Ajout des variables_inscription et variables_explicatives :

def variables_inscription(donnees):
    
    variables = pd.DataFrame(index=donnees.index)
    for formule in FORMULES:
        variables[f"formule_{formule}"] = (donnees["formule"] == formule).astype(int)
    for creneau in CRENEAUX:
        variables[f"creneau_{creneau}"] = (donnees["creneau_habituel"] == creneau).astype(int)
    variables["distance_km"] = donnees["distance_km"]
    return variables


def variables_explicatives(donnees):
    
    variables = variables_inscription(donnees)
    for colonne in VARIABLES_COMPORTEMENT:
        variables[colonne] = donnees[colonne]
    return variables



