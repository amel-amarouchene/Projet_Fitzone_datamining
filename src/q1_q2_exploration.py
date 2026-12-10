# Q1-Q2 : qui part, qui reste, et le rôle de la distance
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, norm, t as student_t, ttest_ind, ttest_rel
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

# Fourchette de confiance d'un taux (méthode de Wilson)
def intervalle_wilson(partants, abonnes, niveau=0.95):
    """Intervalle de confiance de Wilson pour une proportion."""
    proportion = partants / abonnes
    if abonnes == 0:
        return 0.0, 0.0
    z = norm.ppf((1 + niveau) / 2)
    denominateur = 1 + z * z / abonnes
    centre = (proportion + z * z / (2 * abonnes)) / denominateur
    demi_largeur = z * np.sqrt(proportion * (1 - proportion) / abonnes + z * z / (4 * abonnes * abonnes)) / denominateur
    return max(0.0, centre - demi_largeur), min(1.0, centre + demi_largeur)

colonnes_numeriques = [
    "anciennete_mois", "prix_mensuel_eur", "distance_km",
    "visites_par_mois", "seances_coaching", "reclamations",
]

# Moyennes des restants et des partants
colonnes_comparees = colonnes_numeriques + ["surface_m2", "nb_coachs"]
moyennes = donnees.groupby("resilie")[colonnes_comparees].mean().T
moyennes.columns = ["restants", "partants"]
moyennes["ecart"] = moyennes["partants"] - moyennes["restants"]
print("\n--- Q1 : moyennes des restants et des partants ---")
print(moyennes.round(2))
moyennes.round(2).to_csv("resultats/tableaux/q1_moyennes_partants_restants.csv",
 encoding="utf-8-sig")

def taux_par_groupe(colonne):
    return donnees.groupby(colonne, observed=True).agg(
        taux_resiliation=("resilie", "mean"),
        abonnes=("resilie", "count"),
    )
# Découpage en tranches pour lire un taux de départ par tranche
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

# Théorie du comité : le soir serait plus fidèle (tests du chi-deux et de Fisher)
par_creneau = taux_par_groupe("creneau_habituel")
taux_soir = par_creneau.loc["soir", "taux_resiliation"]
ecart_soir = (taux_soir - taux_global) * 100
print(f"\nSoir : {taux_soir:.1%} de résiliation contre {taux_global:.1%} en moyenne "
      f"({ecart_soir:+.1f} points)")

effectifs_creneau = donnees.groupby("creneau_habituel", observed=True)["resilie"].agg(["sum", "count"])
effectifs_creneau["reste"] = effectifs_creneau["count"] - effectifs_creneau["sum"]
contingence_creneau = effectifs_creneau[["sum", "reste"]].values
chi2_creneau, p_creneau, ddl_creneau, _ = chi2_contingency(contingence_creneau)
nb_soir = par_creneau.loc["soir", "abonnes"]
nb_restants_soir = nb_soir - par_creneau.loc["soir", "taux_resiliation"] * nb_soir
borne_bas, borne_haut = intervalle_wilson(
    round(par_creneau.loc["soir", "taux_resiliation"] * nb_soir), int(nb_soir))
print(f"IC 95 % du taux du soir : [{borne_bas:.1%}, {borne_haut:.1%}]")
print(f"Test chi-deux entre les créneaux : chi2={chi2_creneau:.2f}, ddl={ddl_creneau}, p={p_creneau:.4f}")

soir = donnees["creneau_habituel"].eq("soir")
contingence_soir = pd.crosstab(soir, donnees["resilie"])
_, p_soir = fisher_exact(contingence_soir.values)
print(f"Test soir contre les autres créneaux : p={p_soir:.4f}")


# Comparaisons à formule égale, pour ne pas confondre avec l'effet de la formule
creneau_formule = donnees.pivot_table(index="creneau_habituel", columns="formule",
                                      values="resilie", aggfunc="mean")
print("\n--- Q1 : taux de résiliation par créneau, à formule égale ---")
print(creneau_formule.round(3))
creneau_formule.round(3).to_csv("resultats/tableaux/q1_creneau_a_formule_egale.csv",
 encoding="utf-8-sig")

# Théorie du comité : le prix ferait partir (test de Welch à formule égale)
prix_formule = donnees.pivot_table(index="formule", columns="resilie",
 values="prix_mensuel_eur", aggfunc="mean")
prix_formule.columns = ["prix_restants", "prix_partants"]
prix_formule["ecart_eur"] = prix_formule["prix_partants"] - prix_formule["prix_restants"]
print("\n--- Q1 : prix moyen des restants et des partants, à formule égale ---")
print(prix_formule.round(2))
prix_formule.round(2).to_csv("resultats/tableaux/q1_prix_a_formule_egale.csv",
 encoding="utf-8-sig")

tests_prix = []
for formule in donnees["formule"].dropna().unique():
    reste = donnees[(donnees["formule"] == formule) & (donnees["resilie"] == 0)]["prix_mensuel_eur"]
    part = donnees[(donnees["formule"] == formule) & (donnees["resilie"] == 1)]["prix_mensuel_eur"]
    stat, p_valeur = ttest_ind(reste, part, equal_var=False)
    tests_prix.append({"formule": formule, "stat_t": stat, "p_valeur": p_valeur,
                       "n_restants": len(reste), "n_partants": len(part)})
tests_prix = pd.DataFrame(tests_prix).set_index("formule")
print("\n--- Q1 : tests Welch du prix, à formule égale ---")
print(tests_prix.round(4))
tests_prix.round(4).to_csv("resultats/tableaux/q1_tests_prix_a_formule_egale.csv",
                           encoding="utf-8-sig")

# Corrélations : elles ne voient que les liens en ligne droite
colonnes_correlation = colonnes_numeriques + ["resilie"]
correlations = donnees[colonnes_correlation].corr()
print("\n--- Q1 : corrélation de chaque variable avec la résiliation ---")
print(correlations["resilie"].drop("resilie").sort_values().round(3))
correlations.round(3).to_csv("resultats/tableaux/q1_matrice_correlation.csv",
encoding="utf-8-sig")

correlation_max = correlations["resilie"].drop("resilie").abs().max()
par_anciennete = taux_par_groupe("tranche_anciennete")["taux_resiliation"]
facteur = par_anciennete.iloc[0] / par_anciennete.iloc[-1] 
print(f"Piège : aucune corrélation ne dépasse {correlation_max:.2f} en valeur absolue, "
      f"alors que le taux de départ est divisé par {facteur:.0f} "
      f"entre les nouveaux abonnés et ceux de plus de 4 ans.")

figure, axe = plt.subplots(figsize=(8, 7))
image = axe.imshow(correlations, cmap="coolwarm", vmin=-1, vmax=1)
axe.set_xticks(range(len(colonnes_correlation)))
axe.set_xticklabels(colonnes_correlation, rotation=45, ha="right")
axe.set_yticks(range(len(colonnes_correlation)))
axe.set_yticklabels(colonnes_correlation)

for i in range(len(colonnes_correlation)):
    for j in range(len(colonnes_correlation)):
        axe.text(j, i, f"{correlations.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
figure.colorbar(image)
axe.set_title("Q1 - Matrice de corrélation")
figure.tight_layout()
figure.savefig("resultats/figures/q1_matrice_correlation.png", dpi=150)
plt.close(figure)

# Q2 : départs selon la distance, à formule puis à fréquentation égale
par_distance = taux_par_groupe("tranche_distance")
print("\n--- Q2 : taux de résiliation par tranche de distance ---")
print(par_distance.round(3))


distance_formule = donnees.pivot_table(index="tranche_distance", columns="formule",
values="resilie", aggfunc="mean", observed=True)
print("\n--- Q2 : taux de résiliation par distance, à formule égale ---")
print(distance_formule.round(3))
distance_formule.round(3).to_csv("resultats/tableaux/q2_distance_a_formule_egale.csv",
encoding="utf-8-sig")

figure, axe = plt.subplots(figsize=(9, 5))
distance_formule.mul(100).plot(kind="bar", ax=axe)
axe.axhline(taux_global * 100, color="red", linestyle="--", label="taux global")
axe.set_ylabel("Résiliations (%)")
axe.set_xlabel("Distance domicile-salle (km)")
axe.set_title("Q2 - Résiliation selon la distance, à formule égale")
axe.legend()
figure.tight_layout()
figure.savefig("resultats/figures/q2_distance_a_formule_egale.png", dpi=150)
plt.close(figure)

donnees["niveau_visites"] = pd.cut(
    donnees["visites_par_mois"], [0, 13, 17, np.inf],
    labels=["0-12 visites", "13-16", "17+"], right=False)
distance_visites = donnees.pivot_table(index="niveau_visites", columns="tranche_distance",
 values="resilie", aggfunc="mean", observed=True)
print("\n--- Q2 : taux de résiliation par distance, à fréquentation égale ---")
print(distance_visites.round(3))
distance_visites.round(3).to_csv("resultats/tableaux/q2_distance_a_frequentation_egale.csv",
     encoding="utf-8-sig")

donnees["formule_essentiel"] = (donnees["formule"] == "Essentiel").astype(int)
donnees["formule_premium"] = (donnees["formule"] == "Premium").astype(int)

toutes_les_variables = ["anciennete_mois", "visites_par_mois", "seances_coaching",
                        "reclamations", "distance_km", "formule_essentiel", "formule_premium"]
sans_distance = [v for v in toutes_les_variables if v != "distance_km"]

# kNN avec et sans la distance : si on perd peu sans elle, elle n'explique pas les départs
jeux_de_variables = {
    "distance seule": ["distance_km"],
    "toutes les variables": toutes_les_variables,
    "toutes sauf la distance": sans_distance,
}

# k = 31 voisins ; validation croisée en 5 plis, AUC (0,5 = hasard, 1 = parfait)
K = 31
cible = donnees["resilie"]

validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

lignes = []
for nom, variables in jeux_de_variables.items():
    modele = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K))
    scores = cross_val_score(modele, donnees[variables], cible,
                             cv=validation, scoring="roc_auc")
    lignes.append({"variables": nom, "auc_moyenne": scores.mean(),
                   "ecart_type": scores.std(), "scores_5_plis": scores})

resultats_auc = pd.DataFrame(lignes).set_index("variables")
print(f"\n AUC du kNN (k={K}), validation croisée en 5 tours ---")
print(resultats_auc.round(3))
resultats_export = resultats_auc.drop(columns="scores_5_plis").round(3)
resultats_export.to_csv("resultats/tableaux/q2_auc_knn.csv", encoding="utf-8-sig")

# Perte d'AUC sans la distance, comparée à l'écart-type
auc_avec_distance = resultats_auc.loc["toutes les variables", "scores_5_plis"]
auc_sans_distance = resultats_auc.loc["toutes sauf la distance", "scores_5_plis"]
diffs_5_plis = auc_avec_distance - auc_sans_distance
perte = diffs_5_plis.mean()
stat_t, p_value = ttest_rel(auc_avec_distance, auc_sans_distance)
degre_liberte = len(diffs_5_plis) - 1
t_critique = student_t.ppf(0.975, df=degre_liberte)
marge = t_critique * diffs_5_plis.std(ddof=1) / np.sqrt(len(diffs_5_plis))
ic_bas, ic_haut = perte - marge, perte + marge
print(f"AUC perdue en retirant la distance : {perte:.3f}")
print(f"IC 95 % apparié de la perte : [{ic_bas:.3f}, {ic_haut:.3f}]")
print(f"Test t apparié sur les 5 plis : t={stat_t:.3f}, p={p_value:.4f}")
# Règle de l'organisation : si retirer la distance fait perdre moins que l'écart-type,
# la différence n'est pas significative.
ecart_type = float(resultats_auc.loc["toutes les variables", "ecart_type"])
print(f"Écart-type de l'AUC (toutes les variables) : {ecart_type:.3f}")
if perte < ecart_type:
    print("=> Perte plus petite que l'écart-type : la distance n'apporte rien de significatif.")
else:
    print("=> Perte plus grande que l'écart-type : la distance apporte une vraie information.")
pd.DataFrame({
    "pli": [1, 2, 3, 4, 5],
    "auc_avec_distance": auc_avec_distance,
    "auc_sans_distance": auc_sans_distance,
    "difference": diffs_5_plis,
}).to_csv("resultats/tableaux/q2_auc_knn_scores_par_plis.csv",
          index=False, encoding="utf-8-sig")

figure, axe = plt.subplots(figsize=(8, 5))
axe.bar(resultats_auc.index, resultats_auc["auc_moyenne"],
        yerr=resultats_auc["ecart_type"], capsize=8, color="steelblue")
axe.axhline(0.5, color="red", linestyle="--", label="hasard (AUC = 0,5)")
axe.set_ylim(0.4, 1)
axe.set_ylabel("AUC (moyenne ± écart-type)")
axe.set_title(f"Q2 - Ce que la distance apporte au kNN (k={K})")
axe.legend()
figure.tight_layout()
figure.savefig("resultats/figures/q2_auc_knn.png", dpi=150)
plt.close(figure)

# Vérification : la conclusion ne dépend pas du choix de k
lignes = []
for k in [11, 21, 31, 51]:
    ligne = {"k": k}
    for nom in ["toutes les variables", "toutes sauf la distance"]:
        modele = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
        scores = cross_val_score(modele, donnees[jeux_de_variables[nom]], cible,
                                 cv=validation, scoring="roc_auc")
        ligne[nom] = scores.mean()
    lignes.append(ligne)

verification_k = pd.DataFrame(lignes).set_index("k")
verification_k["perte_sans_distance"] = (verification_k["toutes les variables"]
                                         - verification_k["toutes sauf la distance"])
print("\n--- Q2 : vérification pour plusieurs valeurs de k ---")
print(verification_k.round(3))
verification_k.round(3).to_csv("resultats/tableaux/q2_verification_k.csv", encoding="utf-8-sig")

print("\nTerminé : tableaux dans resultats/tableaux/, figures dans resultats/figures/")
