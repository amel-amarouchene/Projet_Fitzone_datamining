# Nettoyage commun : toutes les questions partent de ces 794 abonnés
import pandas as pd

FICHIER_ABONNES = "data/FitZone_abonnes.csv"
FICHIER_SALLES = "data/FitZone_salles.csv"

COLONNES_NUMERIQUES = ["anciennete_mois", "prix_mensuel_eur", "distance_domicile_m",
                       "visites_par_mois", "seances_coaching", "reclamations"]
# Supprime les 40 lignes en double
def supprimer_doublons(abonnes):
    print("Lignes en double :", abonnes.duplicated().sum())
    abonnes = abonnes.drop_duplicates()

    print("Identifiants encore en double :", abonnes["abonne_id"].duplicated().sum())
    return abonnes



# Convertit en nombres ; une valeur illisible devient manquante
def convertir_en_nombres(abonnes):
    abonnes = abonnes.copy()
    for colonne in COLONNES_NUMERIQUES:
        abonnes[colonne] = pd.to_numeric(abonnes[colonne], errors="coerce")
    return abonnes



# Retire les valeurs impossibles (ancienneté négative, prix nul ou négatif)
def supprimer_valeurs_impossibles(abonnes):
    impossibles = (abonnes["anciennete_mois"] < 0) | (abonnes["prix_mensuel_eur"] <= 0)
    print("Valeurs impossibles retirees :", impossibles.sum())
    return abonnes[~impossibles].copy()



# Coaching manquant : médiane de la formule ; créneau manquant : « non renseigné »
def completer_valeurs_manquantes(abonnes):
    print("Coaching manquant :", abonnes["seances_coaching"].isna().sum())
    mediane_formule = abonnes.groupby("formule")["seances_coaching"].transform("median")
    abonnes["seances_coaching"] = abonnes["seances_coaching"].fillna(mediane_formule)

    print("Creneau manquant :", abonnes["creneau_habituel"].isna().sum())
    abonnes["creneau_habituel"] = abonnes["creneau_habituel"].fillna("non renseigné")
    return abonnes


# Distance en km (livrée en mètres) et résiliation en 0/1
def preparer_colonnes(abonnes):
    abonnes["distance_km"] = abonnes["distance_domicile_m"] / 1000
    abonnes["a_resilie"] = abonnes["a_resilie"].str.strip().str.lower()
    abonnes["resilie"] = (abonnes["a_resilie"] == "oui").astype(int)
    return abonnes



# Ajoute les infos de la salle de chaque abonné
def fusionner_avec_salles(abonnes, salles):
    donnees = pd.merge(abonnes, salles, on="salle", how="left")
    print("Lignes avant / apres fusion :", len(abonnes), "/", len(donnees))
    print("Abonnes sans salle :", donnees["ville"].isna().sum())
    return donnees



# Enchaîne toutes les étapes du nettoyage
def charger_et_nettoyer():
    abonnes = pd.read_csv(FICHIER_ABONNES, encoding="utf-8")
    salles = pd.read_csv(FICHIER_SALLES, encoding="utf-8")
    print("Lignes au depart :", len(abonnes))

    abonnes = supprimer_doublons(abonnes)
    abonnes = convertir_en_nombres(abonnes)
    abonnes = supprimer_valeurs_impossibles(abonnes)
    abonnes = completer_valeurs_manquantes(abonnes)
    abonnes = preparer_colonnes(abonnes)
    donnees = fusionner_avec_salles(abonnes, salles)

    print("Valeurs manquantes a la fin :", donnees.isna().sum().sum())
    print("Abonnes gardes :", len(donnees))
    return donnees


if __name__ == "__main__":
    donnees = charger_et_nettoyer()
    print("Taux de resiliation :", round(donnees["resilie"].mean(), 3))