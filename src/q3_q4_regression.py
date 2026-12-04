import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score , mean_absolute_error
from sklearn.model_selection import train_test_split

# Importation du fichier chargement.py
from src.chargement import charger_et_nettoyer

# Chargement des données nettoyées
df = charger_et_nettoyer()

# Variable cible (y)
y = df['visites_par_mois']

##  Colonnes numériques 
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
    " Ce qu'on connaît le jour de l'inscription : formule, créneau, distance."
    variables = pd.DataFrame(index=donnees.index)
    for formule in FORMULES:
        variables[f"formule_{formule}"] = (donnees["formule"] == formule).astype(int)
    for creneau in CRENEAUX:
        variables[f"creneau_{creneau}"] = (donnees["creneau_habituel"] == creneau).astype(int)
    variables["distance_km"] = donnees["distance_km"]
    return variables


def variables_explicatives(donnees):
    " Variables de l'inscription + ce qu'on sait du comportement de l'abonné (variables comportement)."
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


# Montre que le prix est fixé par la formule, donc inutile dans le modèle."
tableau_prix = (
    df.groupby("formule")["prix_mensuel_eur"]
    .agg(["min", "mean", "max"])
    .round(1)
)
tableau_prix.to_csv(
    "resultats/tableaux/q3_prix_par_formule.csv", encoding="utf-8-sig"
)

# Résidus = réel - prévu 
res1 = y_test - pred_inscription
res2 = y_test - pred_explicatif

# Coefficients du modèle 1
coef = pd.Series(list(modele_inscription.coef_) + [modele_inscription.intercept_],
                 index=list(X_inscription.columns) + ["constante"], name="visites").round(2)
coef.to_csv("resultats/tableaux/q3_coefficients.csv", encoding="utf-8-sig")
#Coefficients du Modèle 2
coef2 = pd.Series(list(modele_explicatif.coef_) + [modele_explicatif.intercept_],
                  index=list(X_explicatif.columns) + ["constante"], name="visites").round(2)
coef2.to_csv("resultats/tableaux/q4_coefficients.csv", encoding="utf-8-sig")

# Métriques de performance 
def metriques(vrai, pred):
    return {"rmse": np.sqrt(mean_squared_error(vrai, pred)),
            "mae": mean_absolute_error(vrai, pred),
            "r2": r2_score(vrai, pred)}

metr = pd.DataFrame({
    "moyenne pour tous (test)": metriques(y_test, np.full(len(y_test), y_train.mean())),
    "Q3 inscription (apprentissage)": metriques(y_train, modele_inscription.predict(X_inscr_train)),
    "Q3 inscription (test)": metriques(y_test, pred_inscription),
    "Q4 explicatif (apprentissage)": metriques(y_train, modele_explicatif.predict(X_expl_train)),
    "Q4 explicatif (test)": metriques(y_test, pred_explicatif),
}).T.round(3)
metr.to_csv("resultats/tableaux/q3_q4_metriques.csv", encoding="utf-8-sig")

 # Apport des variables : R² perdu 
" on compare le R² avec et sans la variable. Plus la perte est grande, plus la fréquentation dépend de cette variable."

groupes = {
    "seances_coaching": ["seances_coaching"],
    "distance_km": ["distance_km"],
    "reclamations": ["reclamations"],
    "creneau_habituel": [c for c in X_explicatif.columns if c.startswith("creneau_")],
    "formule": [c for c in X_explicatif.columns if c.startswith("formule_")],
    "anciennete_mois": ["anciennete_mois"],
}

apport = {}
for nom, colonnes in groupes.items():
    restantes = [c for c in X_explicatif.columns if c not in colonnes]
    m = LinearRegression().fit(X_expl_train[restantes], y_train)
    apport[nom] = r2_explicatif - r2_score(y_test, m.predict(X_expl_test[restantes]))

apport = pd.Series(apport, name="r2_perdu_si_retiree").sort_values(ascending=False).round(3)
apport.to_csv("resultats/tableaux/q4_apport_des_variables.csv", encoding="utf-8-sig")

# Marges d'erreur à 95 % (modèles 1 et 2)
bas1, haut1 = np.percentile(res1, [2.5, 97.5])
bas2, haut2 = np.percentile(res2, [2.5, 97.5])
marges = pd.DataFrame({"borne_basse_95": [bas1, bas2], "borne_haute_95": [haut1, haut2]},
                      index=["Q3 inscription", "Q4 explicatif"]).round(1)
marges.to_csv("resultats/tableaux/q4_marges_erreur.csv", encoding="utf-8-sig")

#  Exemples d'abonnés (Fichier contenant des exemples de prédiction du nombre de visites à partir des VI) 
ex = EXEMPLES_NOUVEAUX_ABONNES.copy()
ex["visites_prevues"] = ex["visites_predites_Inscription"].round(1)
ex["de"] = (ex["visites_predites_Inscription"] + bas1).round(1)
ex["a"] = (ex["visites_predites_Inscription"] + haut1).round(1)
ex[["formule", "creneau_habituel", "distance_km", "visites_prevues", "de", "a"]].to_csv(
    "resultats/tableaux/q3_exemples_previsions.csv", index=False, encoding="utf-8-sig")

# Graphique des résidus du modèle 1 ( inscription )
plt.figure(figsize=(7, 4.5))
plt.scatter(pred_inscription, res1, alpha=0.5)
plt.axhline(0, color="black", linestyle="--")
plt.title("Q3 - Résidus sur les abonnés de test")
plt.xlabel("Visites prévues par mois")
plt.ylabel("Résidu (réel - prévu)")
plt.tight_layout()
plt.savefig("resultats/figures/q3_residus.png", dpi=150, bbox_inches="tight")
plt.close()

# Graphique des résidus du Modèle 2
plt.figure(figsize=(7, 4.5))
plt.scatter(pred_explicatif, res2, alpha=0.5)
plt.axhline(0, color="black", linestyle="--")
plt.title("Q4 - Résidus sur les abonnés de test")
plt.xlabel("Visites prévues par mois")
plt.ylabel("Résidu (réel - prévu)")
plt.tight_layout()
plt.savefig("resultats/figures/q4_residus.png", dpi=150, bbox_inches="tight")
plt.close()
