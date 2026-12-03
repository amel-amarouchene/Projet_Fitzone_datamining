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

print(matrice_corr['visites_par_mois'].sort_values(ascending=False))


# Graphique 1 : Matrice de Corrélation - FitZone Abonnés
plt.figure(figsize=(8, 6))
sns.heatmap(matrice_corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Matrice de Corrélation - FitZone Abonnés")
plt.tight_layout()


# Export de la matrice de corrélation en PNG
plt.savefig("resultats/figureS/matrice_correlation.png", dpi=300, bbox_inches='tight')

# plt.show()   #Commenté pour éviter de bloquer l'exécution du reste de code 


FORMULES = ["Essentiel", "Premium"]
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


# ENTRAÎNEMENT ET ÉVALUATION DE MON PREMIER MODÈLE AVEC LES VARIABLES INSCRIPTION 

# Modèle de prédiction ( avec les variables Inscription )
X_inscription = variables_inscription(df)
modele_inscription = LinearRegression().fit(X_inscription, y)
pred_inscription = modele_inscription.predict(X_inscription)

r2_inscription = r2_score(y, pred_inscription)
rmse_inscription = np.sqrt(mean_squared_error(y, pred_inscription))


# Affichage des métriques de performance de mon modèle 

print(
    f"Modèle Inscription : R² = {r2_inscription:.4f} | RMSE ="
    f" {rmse_inscription:.4f}"
)

intercept_1 = modele_inscription.intercept_
print(f"intercept = {intercept_1:.2f}")
for nom_var, pente in zip(X_inscription.columns, modele_inscription.coef_):
  print(f"pente ({nom_var}) = {pente:.2f}")

# PRÉDICTION DE NOMBRES DES VISITES POUR LES NOUVEAUX ABONNÉS ( exemple )

X_exemples = variables_inscription(EXEMPLES_NOUVEAUX_ABONNES)
EXEMPLES_NOUVEAUX_ABONNES["visites_predites_Inscription"] = modele_inscription.predict(
    X_exemples
)

print(
    EXEMPLES_NOUVEAUX_ABONNES[[
        "formule",
        "creneau_habituel",
        "distance_km",
        "visites_predites_Inscription",
    ]]
)


# MODÈLE 2 avec les variables explicatives (INSCRIPTION + COMPORTEMENT )

X_explicatives = variables_explicatives(df)
modele_complet = LinearRegression().fit(X_explicatives, y)
pred_complet = modele_complet.predict(X_explicatives)

r2_complet = r2_score(y, pred_complet)
rmse_complet = np.sqrt(mean_squared_error(y, pred_complet))


# 3. # Affichage des métriques de performance de mon modèle 2 

print(
    f"Modèle 2 avec les variables explicatives  : R² = {r2_complet:.4f} | RMSE = {rmse_complet:.4f}"
)

intercept_2 = modele_complet.intercept_
print(f"intercept = {intercept_2:.2f}")
for nom_var, pente in zip(X_explicatives.columns, modele_complet.coef_):
  print(f"pente ({nom_var}) = {pente:.2f}")

