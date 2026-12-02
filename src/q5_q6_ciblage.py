

from src.chargement import charger_et_nettoyer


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


if __name__ == "__main__":
    donnees = charger_et_nettoyer()
    verifier_donnees(donnees)
    X, y = selectionner_variables(donnees)

