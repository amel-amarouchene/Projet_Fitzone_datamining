

from src.chargement import charger_et_nettoyer
from sklearn.model_selection import train_test_split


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


if __name__ == "__main__":
    donnees = charger_et_nettoyer()
    verifier_donnees(donnees)
    X, y = selectionner_variables(donnees)
    X_train, X_test, y_train, y_test = separer_donnees(X, y)

