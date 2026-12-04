import os
import numpy as np
import pandas as pd
from src.chargement import charger_et_nettoyer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score
import matplotlib.pyplot as plt

def configurer_style():

    plt.rcParams.update({
        "figure.facecolor": "#F8FAFC",
        "axes.facecolor": "#F8FAFC",
        "savefig.facecolor": "#F8FAFC",

        "font.family": "DejaVu Sans",
        "font.size": 11,

        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.titlecolor": "#0F172A",
        "axes.titlepad": 18,

        "axes.labelsize": 11,
        "axes.labelcolor": "#334155",

        "xtick.color": "#475569",
        "ytick.color": "#475569",

        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,

        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,

        "grid.color": "#CBD5E1",
        "grid.alpha": 0.5,
        "grid.linestyle": "--",

        "legend.frameon": False,

        "lines.linewidth": 2.5,
        "lines.markersize": 7,

        "savefig.dpi": 300
    })

    plt.rcParams["axes.prop_cycle"] = plt.cycler(
        color=["#2563EB", "#14B8A6", "#F59E0B", "#94A3B8"]
    )

def verifier_donnees(donnees):

    print("Dimensions des donnees :", donnees.shape)

    print("Apercu des donnees :")
    print(donnees.head())

    print("Types des colonnes :")
    print(donnees.dtypes)

    print("Valeurs manquantes :")
    print(donnees.isna().sum())

    print("Identifiants en double :",
          donnees["abonne_id"].duplicated().sum())

    print("Repartition des resiliations :")
    print(donnees["resilie"].value_counts())

    print("Taux de resiliation (%) :",
          round(donnees["resilie"].mean() * 100, 2))


def selectionner_variables(donnees):

    variables = ["anciennete_mois",
                 "visites_par_mois",
                 "reclamations",
                 "seances_coaching",
                 "distance_km",
                 "formule",
                 "creneau_habituel"]

    X = donnees[variables]
    y = donnees["resilie"]

    print("Variables explicatives :")
    print(X.head())

    print("Variable cible :")
    print(y.head())

    print("Dimensions de X :", X.shape)
    print("Dimensions de y :", y.shape)

    return X, y


def separer_donnees(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    print("Dimensions de X_train :", X_train.shape)
    print("Dimensions de X_test :", X_test.shape)

    print("Dimensions de y_train :", y_train.shape)
    print("Dimensions de y_test :", y_test.shape)

    print("Repartition des classes en entrainement :")
    print(y_train.value_counts())

    print("Repartition des classes en test :")
    print(y_test.value_counts())

    print("Taux de resiliation en entrainement (%) :",
          round(y_train.mean() * 100, 2))

    print("Taux de resiliation en test (%) :",
          round(y_test.mean() * 100, 2))

    return X_train, X_test, y_train, y_test

def construire_modele(k):

    variables_numeriques = ["anciennete_mois",
                            "visites_par_mois",
                            "reclamations",
                            "seances_coaching",
                            "distance_km"]

    variables_categorielles = ["formule",
                               "creneau_habituel"]

    preparation = ColumnTransformer([
        ("numerique", StandardScaler(), variables_numeriques),
        ("categorielle", OneHotEncoder(handle_unknown="ignore"),
         variables_categorielles)
    ])

    modele = make_pipeline(
        preparation,
        KNeighborsClassifier(n_neighbors=k)
    )

    return modele

def rechercher_k(X_train, y_train):

    valeurs_k = [1, 3, 5, 7, 11, 15, 21, 31, 51]

    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    moyennes_auc = []
    ecarts_types = []

    for k in valeurs_k:

        modele = construire_modele(k)

        scores = cross_val_score(
            modele, X_train, y_train,
            cv=cv, scoring="roc_auc"
        )

        moyenne = scores.mean()
        ecart_type = scores.std()

        moyennes_auc.append(moyenne)
        ecarts_types.append(ecart_type)

        print("k :", k,
              "AUC moyenne :", round(moyenne, 3),
              "Ecart-type :", round(ecart_type, 3))

    
    indice_max = moyennes_auc.index(max(moyennes_auc))

    print("k avec la meilleure AUC :", valeurs_k[indice_max])

    print("Meilleure AUC moyenne :",
          round(moyennes_auc[indice_max], 3))

    k_retenu = 31

    print("Valeur de k retenue :", k_retenu)

    return valeurs_k, moyennes_auc, ecarts_types, k_retenu




def tracer_auc(valeurs_k, moyennes_auc, ecarts_types):

    plt.figure(figsize=(10, 6))

    plt.errorbar(
        valeurs_k, moyennes_auc,
        yerr=ecarts_types,
        marker="o",
        capsize=5,
        color="#2563EB",
        ecolor="#94A3B8",
        label="AUC moyenne"
    )

    plt.axhline(
        y=0.5,
        linestyle="--",
        color="#94A3B8",
        label="Hasard"
    )

    for k, auc in zip(valeurs_k, moyennes_auc):

        plt.annotate(
            str(round(auc, 3)),
            (k, auc),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=9
        )

    plt.xlabel("Nombre de voisins (k)")
    plt.ylabel("AUC moyenne")

    plt.title("FitZone | Performance du modele kNN")

    plt.xticks(valeurs_k)
    plt.ylim(0.45, 0.85)
    plt.legend(loc="lower right")

    plt.savefig(
        "resultats/figures/q5_auc_selon_k.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()



def entrainer_et_evaluer(X_train, X_test, y_train, y_test, k_retenu):

    modele = construire_modele(k_retenu)

    modele.fit(X_train, y_train)

    probabilites = modele.predict_proba(X_test)[:, 1]

    auc_test = roc_auc_score(y_test, probabilites)

    print("Evaluation finale du modele :")

    print("Nombre de voisins :", k_retenu)

    print("Nombre de probabilites :", len(probabilites))

    print("Premieres probabilites de resiliation :")
    print(probabilites[:10])

    print("AUC sur le test :", round(auc_test, 3))

    return modele, probabilites, auc_test


def evaluer_ciblage(X_test, y_test, probabilites, taux_ciblage):

    resultats = X_test.copy()

    resultats["resilie"] = y_test

    resultats["probabilite_resiliation"] = probabilites

    resultats = resultats.sort_values(
        by="probabilite_resiliation",
        ascending=False,
        kind="stable"
    )

    nombre_appels = round(len(resultats) * taux_ciblage)

    resultats["appel"] = 0

    indices_appeles = resultats.head(nombre_appels).index

    resultats.loc[indices_appeles, "appel"] = 1

    abonnes_appeles = resultats.head(nombre_appels)

    vrais_positifs = abonnes_appeles["resilie"].sum()

    precision = precision_score(
        resultats["resilie"], resultats["appel"]
    )

    rappel = recall_score(
        resultats["resilie"], resultats["appel"]
    )

    taux_resiliation = y_test.mean()

    detection_aleatoire = nombre_appels * taux_resiliation

    gain = vrais_positifs - detection_aleatoire

    multiplicateur = vrais_positifs / detection_aleatoire

    print("Ciblage a", taux_ciblage * 100, "%")
    print("Nombre d'appels :", nombre_appels)
    print("Nombre de vrais resiliants detectes :", vrais_positifs)
    print("Precision (%) :", round(precision * 100, 2))
    print("Rappel (%) :", round(rappel * 100, 2))
    print("Resiliants detectes au hasard :",
          round(detection_aleatoire, 2))
    print("Resiliants supplementaires detectes :",
          round(gain, 2))
    print("Multiplicateur :", round(multiplicateur, 2))

    return resultats


def comparer_ciblages(resultats_q5, resultats_q6):

    appels_q5 = resultats_q5["appel"].sum()
    appels_q6 = resultats_q6["appel"].sum()

    detectes_q5 = resultats_q5.loc[
        resultats_q5["appel"] == 1, "resilie"
    ].sum()

    detectes_q6 = resultats_q6.loc[
        resultats_q6["appel"] == 1, "resilie"
    ].sum()

    appels_supplementaires = appels_q6 - appels_q5

    resiliants_supplementaires = detectes_q6 - detectes_q5

    precision_supplementaire = (
        resiliants_supplementaires / appels_supplementaires
    )

    multiplicateur_detection = detectes_q6 / detectes_q5

    augmentation_detection = (
        (detectes_q6 - detectes_q5) / detectes_q5
    ) * 100

    print("Comparaison Q5 et Q6 :")

    print("Appels supplementaires :",
          appels_supplementaires)

    print("Resiliants detectes en Q5 :", detectes_q5)

    print("Resiliants detectes en Q6 :", detectes_q6)

    print("Resiliants supplementaires detectes :",
          resiliants_supplementaires)

    print("Precision des appels supplementaires (%) :",
          round(precision_supplementaire * 100, 2))

    print("Multiplicateur de detection :",
          round(multiplicateur_detection, 2))

    print("Augmentation de la detection (%) :",
          round(augmentation_detection, 2))


def verifier_stabilite(X_train, y_train, k_retenu):

    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    mesures = []

    for numero, (indices_train, indices_val) in enumerate(
        cv.split(X_train, y_train), start=1
    ):

        X_apprentissage = X_train.iloc[indices_train]
        y_apprentissage = y_train.iloc[indices_train]

        X_validation = X_train.iloc[indices_val]
        y_validation = y_train.iloc[indices_val]

        modele = construire_modele(k_retenu)

        modele.fit(X_apprentissage, y_apprentissage)

        probabilites = modele.predict_proba(X_validation)[:, 1]

        print("Fold :", numero)

        for taux in [0.20, 0.40]:

            resultats = evaluer_ciblage(
                X_validation, y_validation,
                probabilites, taux
            )

            nombre_appels = resultats["appel"].sum()

            detectes = resultats.loc[
                resultats["appel"] == 1, "resilie"
            ].sum()

            precision = precision_score(
                resultats["resilie"], resultats["appel"]
            )

            rappel = recall_score(
                resultats["resilie"], resultats["appel"]
            )

            hasard = nombre_appels * y_validation.mean()

            multiplicateur = detectes / hasard

            mesures.append({
                "fold": numero,
                "taux_ciblage": taux,
                "appels": nombre_appels,
                "detectes": detectes,
                "precision": precision,
                "rappel": rappel,
                "multiplicateur": multiplicateur
            })

    tableau = pd.DataFrame(mesures)

    print("Resultats des cinq folds :")
    print(tableau)

    for taux in [0.20, 0.40]:

        selection = tableau[tableau["taux_ciblage"] == taux]

        print("Stabilite du ciblage a", taux * 100, "%")

        for colonne in ["precision", "rappel", "multiplicateur"]:

            moyenne = np.mean(selection[colonne])
            ecart_type = np.std(selection[colonne])

            print(colonne,
                  "Moyenne :", round(moyenne, 3),
                  "Ecart-type :", round(ecart_type, 3))

    multiplicateurs_q6_q5 = []
    gains_supplementaires = []

    for numero in range(1, 6):

        selection = tableau[tableau["fold"] == numero]

        detectes_q5 = selection.loc[
            selection["taux_ciblage"] == 0.20,
            "detectes"
        ].iloc[0]

        detectes_q6 = selection.loc[
            selection["taux_ciblage"] == 0.40,
            "detectes"
        ].iloc[0]

        multiplicateurs_q6_q5.append(
            detectes_q6 / detectes_q5
        )

        gains_supplementaires.append(
            detectes_q6 - detectes_q5
        )

    print("Stabilite du doublement des appels :")

    print("Multiplicateur Q6/Q5 moyen :",
          round(np.mean(multiplicateurs_q6_q5), 3))

    print("Ecart-type du multiplicateur Q6/Q5 :",
          round(np.std(multiplicateurs_q6_q5), 3))

    print("Gain supplementaire moyen :",
          round(np.mean(gains_supplementaires), 3))

    print("Ecart-type du gain supplementaire :",
          round(np.std(gains_supplementaires), 3))

    return tableau


def analyser_economie_q5(donnees, resultats_q5):

    nombre_contrats = 400
    taux_ciblage = 0.20

    # Hypotheses economiques a valider avec le groupe
    taux_reussite = 0.30
    cout_appel = 5
    mois_fidelisation = 6

    prix_moyen = donnees["prix_mensuel_eur"].mean()

    nombre_appels = round(nombre_contrats * taux_ciblage)

    precision = precision_score(
        resultats_q5["resilie"],
        resultats_q5["appel"]
    )

    taux_resiliation = resultats_q5["resilie"].mean()

    detectes_knn = nombre_appels * precision

    detectes_hasard = nombre_appels * taux_resiliation

    fidelises_knn = detectes_knn * taux_reussite

    fidelises_hasard = detectes_hasard * taux_reussite

    cout_total = nombre_appels * cout_appel

    ca_knn = (
        fidelises_knn * prix_moyen * mois_fidelisation
    )

    ca_hasard = (
        fidelises_hasard * prix_moyen * mois_fidelisation
    )

    gain_knn = ca_knn - cout_total

    gain_hasard = ca_hasard - cout_total

    gain_supplementaire = gain_knn - gain_hasard

    print("Analyse economique Q5 :")

    print("Nombre de contrats :", nombre_contrats)

    print("Nombre d'appels :", nombre_appels)

    print("Prix moyen mensuel (euros) :",
          round(prix_moyen, 2))

    print("Taux de reussite suppose (%) :",
          taux_reussite * 100)

    print("Cout total des appels (euros) :",
          cout_total)

    print("Resiliants detectes par le kNN :",
          round(detectes_knn, 2))

    print("Resiliants detectes au hasard :",
          round(detectes_hasard, 2))

    print("Abonnes fidelises par le kNN :",
          round(fidelises_knn, 2))

    print("Abonnes fidelises au hasard :",
          round(fidelises_hasard, 2))

    print("CA conserve avec le kNN (euros) :",
          round(ca_knn, 2))

    print("CA conserve avec le hasard (euros) :",
          round(ca_hasard, 2))

    print("Gain apres cout des appels kNN (euros) :",
          round(gain_knn, 2))

    print("Gain apres cout des appels hasard (euros) :",
          round(gain_hasard, 2))

    print("Gain supplementaire du kNN (euros) :",
          round(gain_supplementaire, 2))

    return gain_knn, gain_hasard, gain_supplementaire


def analyser_economie_q6(donnees, resultats_q5, resultats_q6):

    nombre_contrats = 400

    # Memes hypotheses economiques que la Q5
    taux_reussite = 0.30
    cout_appel = 5
    mois_fidelisation = 6

    prix_moyen = donnees["prix_mensuel_eur"].mean()

    appels_q5 = round(nombre_contrats * 0.20)
    appels_q6 = round(nombre_contrats * 0.40)

    precision_q5 = precision_score(
        resultats_q5["resilie"],
        resultats_q5["appel"]
    )

    precision_q6 = precision_score(
        resultats_q6["resilie"],
        resultats_q6["appel"]
    )

    detectes_q5 = appels_q5 * precision_q5

    detectes_q6 = appels_q6 * precision_q6

    appels_supplementaires = appels_q6 - appels_q5

    detectes_supplementaires = detectes_q6 - detectes_q5

    fidelises_q6 = detectes_q6 * taux_reussite

    fidelises_supplementaires = (
        detectes_supplementaires * taux_reussite
    )

    cout_total_q6 = appels_q6 * cout_appel

    cout_supplementaire = (
        appels_supplementaires * cout_appel
    )

    ca_q6 = (
        fidelises_q6 * prix_moyen * mois_fidelisation
    )

    ca_supplementaire = (
        fidelises_supplementaires
        * prix_moyen * mois_fidelisation
    )

    gain_q6 = ca_q6 - cout_total_q6

    gain_marginal = ca_supplementaire - cout_supplementaire

    print("Analyse economique Q6 :")

    print("Nombre total d'appels :", appels_q6)

    print("Nombre d'appels supplementaires :",
          appels_supplementaires)

    print("Resiliants detectes en Q6 :",
          round(detectes_q6, 2))

    print("Resiliants supplementaires detectes :",
          round(detectes_supplementaires, 2))

    print("Abonnes fidelises en Q6 :",
          round(fidelises_q6, 2))

    print("Abonnes supplementaires fidelises :",
          round(fidelises_supplementaires, 2))

    print("Cout total Q6 (euros) :",
          cout_total_q6)

    print("Cout des appels supplementaires (euros) :",
          cout_supplementaire)

    print("CA conserve Q6 (euros) :",
          round(ca_q6, 2))

    print("CA supplementaire conserve (euros) :",
          round(ca_supplementaire, 2))

    print("Gain Q6 apres cout des appels (euros) :",
          round(gain_q6, 2))

    print("Gain marginal des 80 appels (euros) :",
          round(gain_marginal, 2))

    if gain_marginal > 0:
        print("Les appels supplementaires sont interessants")
    elif gain_marginal == 0:
        print("Les appels supplementaires atteignent l'equilibre")
    else:
        print("Les appels supplementaires ne sont pas rentables")

    return gain_q6, gain_marginal

def analyser_profils(resultats_q5):

    abonnes_appeles = resultats_q5[
        resultats_q5["appel"] == 1
    ]

    abonnes_non_appeles = resultats_q5[
        resultats_q5["appel"] == 0
    ]

    print("Analyse du profil des abonnes a risque :")

    print("Nombre d'abonnes appeles :",
          len(abonnes_appeles))

    print("Nombre d'abonnes non appeles :",
          len(abonnes_non_appeles))

    variables_numeriques = [
        "anciennete_mois",
        "visites_par_mois",
        "reclamations",
        "seances_coaching",
        "distance_km"
    ]

    moyenne_appeles = (
        abonnes_appeles[variables_numeriques].mean()
    )

    moyenne_non_appeles = (
        abonnes_non_appeles[variables_numeriques].mean()
    )

    tableau_profils = pd.DataFrame({
        "Abonnes appeles": moyenne_appeles,
        "Abonnes non appeles": moyenne_non_appeles
    })

    tableau_profils["Difference"] = (
        moyenne_appeles - moyenne_non_appeles
    )

    print("Comparaison des variables numeriques :")
    print(tableau_profils.round(2))

    # Comparaison des formules d'abonnement

    tableau_formules = pd.crosstab(
        resultats_q5["formule"],
        resultats_q5["appel"],
        normalize="columns"
    ) * 100

    tableau_formules.columns = [
        "Abonnes non appeles (%)",
        "Abonnes appeles (%)"
    ]

    print("Repartition des formules :")
    print(tableau_formules.round(2))

    # Comparaison des creneaux habituels

    tableau_creneaux = pd.crosstab(
        resultats_q5["creneau_habituel"],
        resultats_q5["appel"],
        normalize="columns"
    ) * 100

    tableau_creneaux.columns = [
        "Abonnes non appeles (%)",
        "Abonnes appeles (%)"
    ]

    print("Repartition des creneaux habituels :")
    print(tableau_creneaux.round(2))

    return tableau_profils, tableau_formules, tableau_creneaux


def exporter_tableaux(
    valeurs_k, moyennes_auc, ecarts_types,
    resultats_q5, resultats_q6, tableau_stabilite,
    gain_knn, gain_hasard, gain_supplementaire,
    gain_q6, gain_marginal,
    tableau_profils, tableau_formules, tableau_creneaux
):

    dossier = "resultats/tableaux"

    os.makedirs(dossier, exist_ok=True)

    # Tableau des AUC selon k

    tableau_auc = pd.DataFrame({
        "k": valeurs_k,
        "AUC moyenne": moyennes_auc,
        "Ecart-type": ecarts_types
    })

    tableau_auc.round(3).to_csv(
        dossier + "/q5_auc_selon_k.csv",
        index=False
    )

    # Tableau comparatif Q5 et Q6

    mesures = []

    for taux, resultats in [
        (0.20, resultats_q5),
        (0.40, resultats_q6)
    ]:

        appels = resultats["appel"].sum()

        detectes = resultats.loc[
            resultats["appel"] == 1, "resilie"
        ].sum()

        precision = precision_score(
            resultats["resilie"],
            resultats["appel"]
        )

        rappel = recall_score(
            resultats["resilie"],
            resultats["appel"]
        )

        hasard = appels * resultats["resilie"].mean()

        mesures.append({
            "Taux ciblage (%)": taux * 100,
            "Nombre appels": appels,
            "Resiliants detectes": detectes,
            "Precision (%)": precision * 100,
            "Rappel (%)": rappel * 100,
            "Detection hasard": hasard,
            "Gain detection": detectes - hasard,
            "Multiplicateur": detectes / hasard
        })

    tableau_comparaison = pd.DataFrame(mesures)

    tableau_comparaison.round(2).to_csv(
        dossier + "/q5_q6_comparaison.csv",
        index=False
    )

    # Tableau de validation croisee

    tableau_stabilite.round(4).to_csv(
        dossier + "/q5_q6_validation_croisee.csv",
        index=False
    )

    # Tableau des resultats economiques

    tableau_economie = pd.DataFrame({
        "Indicateur": [
            "Gain Q5 kNN",
            "Gain Q5 hasard",
            "Gain supplementaire Q5",
            "Gain total Q6",
            "Gain marginal Q6"
        ],
        "Montant euros": [
            gain_knn,
            gain_hasard,
            gain_supplementaire,
            gain_q6,
            gain_marginal
        ]
    })

    tableau_economie.round(2).to_csv(
        dossier + "/q5_q6_economie.csv",
        index=False
    )

    # Tableaux des profils

    tableau_profils.round(2).to_csv(
        dossier + "/q5_profils_numeriques.csv"
    )

    tableau_formules.round(2).to_csv(
        dossier + "/q5_profils_formules.csv"
    )

    tableau_creneaux.round(2).to_csv(
        dossier + "/q5_profils_creneaux.csv"
    )

    print("Les sept tableaux CSV ont ete enregistres.")


def tracer_graphiques(
    resultats_q5, resultats_q6, tableau_stabilite,
    gain_knn, gain_hasard, gain_q6, tableau_formules
):

    dossier = "resultats/figures"

    os.makedirs(dossier, exist_ok=True)

    appels_q5 = resultats_q5["appel"].sum()
    appels_q6 = resultats_q6["appel"].sum()

    detectes_q5 = resultats_q5.loc[
        resultats_q5["appel"] == 1, "resilie"
    ].sum()

    detectes_q6 = resultats_q6.loc[
        resultats_q6["appel"] == 1, "resilie"
    ].sum()

    total_resiliants = resultats_q5["resilie"].sum()

    precision_q5 = detectes_q5 / appels_q5 * 100
    precision_q6 = detectes_q6 / appels_q6 * 100

    rappel_q5 = detectes_q5 / total_resiliants * 100
    rappel_q6 = detectes_q6 / total_resiliants * 100

    # Graphique 1 : precision et rappel

    plt.figure(figsize=(8, 5))

    plt.bar([0, 1], [precision_q5, rappel_q5],
            width=0.35, label="Q5 - 20 %")

    plt.bar([0.35, 1.35], [precision_q6, rappel_q6],
            width=0.35, label="Q6 - 40 %")

    plt.xticks([0.175, 1.175], ["Precision", "Rappel"])
    plt.ylabel("Pourcentage (%)")
    plt.ylim(0, 100)
    plt.title("Comparaison de la precision et du rappel")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    plt.savefig(
        dossier + "/q6_precision_rappel.png",
        dpi=150, bbox_inches="tight"
    )

    plt.close()

    # Graphique 2 : kNN contre hasard

    taux_resiliation = resultats_q5["resilie"].mean()

    hasard_q5 = appels_q5 * taux_resiliation
    hasard_q6 = appels_q6 * taux_resiliation

    plt.figure(figsize=(8, 5))

    plt.bar([0, 1], [hasard_q5, hasard_q6],
            width=0.35, label="Hasard")

    plt.bar([0.35, 1.35], [detectes_q5, detectes_q6],
            width=0.35, label="kNN")

    plt.xticks([0.175, 1.175], ["Q5", "Q6"])
    plt.ylabel("Nombre de resiliants detectes")
    plt.title("Comparaison du kNN avec le hasard")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    plt.savefig(
        dossier + "/q6_knn_hasard.png",
        dpi=150, bbox_inches="tight"
    )

    plt.close()

    # Graphique 3 : rendement des appels supplementaires

    appels_supplementaires = appels_q6 - appels_q5

    detectes_supplementaires = detectes_q6 - detectes_q5

    categories = [
        "Premiers appels",
        "Appels supplementaires"
    ]

    resiliants = [
        detectes_q5,
        detectes_supplementaires
    ]

    non_resiliants = [
        appels_q5 - detectes_q5,
        appels_supplementaires - detectes_supplementaires
    ]

    plt.figure(figsize=(8, 5))

    plt.bar(categories, resiliants,
            label="Resiliants", color="seagreen")

    plt.bar(categories, non_resiliants,
            bottom=resiliants,
            label="Non-resiliants", color="gray")

    plt.ylabel("Nombre d'abonnes")
    plt.title("Rendement des appels supplementaires")
    plt.legend()

    plt.savefig(
        dossier + "/q6_rendement_appels.png",
        dpi=150, bbox_inches="tight"
    )

    plt.close()

    # Graphique 4 : stabilite sur les cinq folds

    stabilite_q5 = tableau_stabilite[
        tableau_stabilite["taux_ciblage"] == 0.20
    ]

    stabilite_q6 = tableau_stabilite[
        tableau_stabilite["taux_ciblage"] == 0.40
    ]

    plt.figure(figsize=(8, 5))

    plt.plot(
        stabilite_q5["fold"],
        stabilite_q5["multiplicateur"],
        marker="o", label="Q5"
    )

    plt.plot(
        stabilite_q6["fold"],
        stabilite_q6["multiplicateur"],
        marker="o", label="Q6"
    )

    plt.axhline(y=1, linestyle="--",
                color="gray", label="Hasard")

    plt.xlabel("Fold")
    plt.ylabel("Multiplicateur par rapport au hasard")
    plt.xticks([1, 2, 3, 4, 5])
    plt.title("Stabilite du ciblage sur les cinq folds")
    plt.legend()
    plt.grid()

    plt.savefig(
        dossier + "/q6_stabilite_ciblage.png",
        dpi=150, bbox_inches="tight"
    )

    plt.close()

    # Graphique 5 : comparaison economique

    plt.figure(figsize=(8, 5))

    plt.bar(
        ["Q5 hasard", "Q5 kNN", "Q6 kNN"],
        [gain_hasard, gain_knn, gain_q6],
        color=["gray", "steelblue", "seagreen"]
    )

    plt.ylabel("Gain estime (euros)")
    plt.title("Comparaison economique des strategies")
    plt.axhline(y=0, color="black")
    plt.grid(axis="y", alpha=0.3)

    plt.savefig(
        dossier + "/q6_comparaison_economique.png",
        dpi=150, bbox_inches="tight"
    )

    plt.close()

    # Graphique 6 : profil selon la formule

    tableau_formules.plot(
        kind="bar", figsize=(8, 5)
    )

    plt.ylabel("Pourcentage (%)")
    plt.xlabel("Formule d'abonnement")
    plt.title("Profil des abonnes cibles selon la formule")
    plt.xticks(rotation=0)
    plt.ylim(0, 100)
    plt.grid(axis="y", alpha=0.3)

    plt.savefig(
        dossier + "/q5_profils_formules.png",
        dpi=150, bbox_inches="tight"
    )

    plt.close()

    print("Les six graphiques ont ete enregistres.")


if __name__ == "__main__":

    configurer_style()

    donnees = charger_et_nettoyer()

    verifier_donnees(donnees)

    X, y = selectionner_variables(donnees)

    X_train, X_test, y_train, y_test = separer_donnees(X, y)

    valeurs_k, moyennes_auc, ecarts_types, k_retenu = rechercher_k(
        X_train, y_train
    )

    tracer_auc(valeurs_k, moyennes_auc, ecarts_types)

    modele, probabilites, auc_test = entrainer_et_evaluer(
        X_train, X_test, y_train, y_test, k_retenu
    )

    resultats_q5 = evaluer_ciblage(
        X_test, y_test, probabilites, 0.20
    )

    resultats_q6 = evaluer_ciblage(
        X_test, y_test, probabilites, 0.40
    )

    comparer_ciblages(resultats_q5, resultats_q6)
    
    tableau_stabilite = verifier_stabilite(
        X_train, y_train, k_retenu
    )
    gain_knn, gain_hasard, gain_supplementaire = analyser_economie_q5(
        donnees, resultats_q5
    )
    gain_q6, gain_marginal = analyser_economie_q6(
        donnees, resultats_q5, resultats_q6
    )
    tableau_profils, tableau_formules, tableau_creneaux = analyser_profils(
        resultats_q5
    )
    exporter_tableaux(
        valeurs_k, moyennes_auc, ecarts_types,
        resultats_q5, resultats_q6, tableau_stabilite,
        gain_knn, gain_hasard, gain_supplementaire,
        gain_q6, gain_marginal,
        tableau_profils, tableau_formules, tableau_creneaux
    )
    tracer_graphiques(
        resultats_q5, resultats_q6, tableau_stabilite,
        gain_knn, gain_hasard, gain_q6, tableau_formules
    )