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
plt.savefig("resultats/figures/matrice_correlation.png", dpi=300, bbox_inches='tight')

# plt.show()   #Commenté pour éviter de bloquer l'exécution du reste de code 

# Catégories transformées en colonnes 0/1. Celles qui manquent servent de
# référence : les coefficients se lisent « par rapport à un Confort du matin ».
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

#   MODÈLE 1 avec les variables inscription
X_inscription = variables_inscription(df)

# Découpage 70/30 
X_inscr_train, X_inscr_test, y_train, y_test = train_test_split(
    X_inscription, y, test_size=0.3, random_state=42
)

# Entraînement sur les 70% du mes données
modele_inscription = LinearRegression().fit(X_inscr_train, y_train)

# Prédiction sur les 30% de Test
pred_inscription = modele_inscription.predict(X_inscr_test)

# Métriques de performance évaluées sur la partie test 
r2_inscription = r2_score(y_test, pred_inscription)
rmse_inscription = np.sqrt(mean_squared_error(y_test, pred_inscription))

print(
    f"Modèle Inscription (Test) : R² = {r2_inscription:.4f} | RMSE ="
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


# MODÈLE 2 avec les valeurs explicatives (Inscription + Comportement) 
X_explicatif = variables_explicatives(df)
X_expl_train, X_expl_test, y_train, y_test = train_test_split(
    X_explicatif, y, test_size=0.3, random_state=42
)

modele_explicatif = LinearRegression().fit(X_expl_train, y_train)
pred_explicatif = modele_explicatif.predict(X_expl_test)

# Métriques du Modèle 2
r2_explicatif = r2_score(y_test, pred_explicatif)
rmse_explicatif = np.sqrt(mean_squared_error(y_test, pred_explicatif))

print(
    f"Modèle Explicatif (Test) : R² = {r2_explicatif:.4f} | RMSE ="
    f" {rmse_explicatif:.4f}"
)

intercept_2 = modele_explicatif.intercept_
print(f"intercept = {intercept_2:.2f}")
for nom_var, pente in zip(X_explicatif.columns, modele_explicatif.coef_):
  print(f"pente ({nom_var}) = {pente:.2f}")
