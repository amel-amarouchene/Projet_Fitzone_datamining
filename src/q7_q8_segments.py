# Q7-Q8 : segments d'abonnés (k-means) et ce que chacun rapporte
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.chargement import charger_et_nettoyer

# Hypothèses du groupe : 20 € la séance de coaching, 10 000 abonnés chez FitZone
COUT_SEANCE = 20
NB_ABONNES_FITZONE = 10_000

# 6 variables de profil ; la résiliation n'entre pas dans le calcul
VARIABLES_PROFIL = ["anciennete_mois", "prix_mensuel_eur", "distance_km",
                    "visites_par_mois", "seances_coaching", "reclamations"]


# Standardise : sinon l'ancienneté (0 à 96) déciderait seule des groupes
def standardiser(donnees):
    X = StandardScaler().fit_transform(donnees[VARIABLES_PROFIL])
    print("Moyennes apres standardisation (doivent valoir 0) :", X.mean(axis=0).round(2))
    return X


# Inertie pour k de 1 à 8 (méthode du coude)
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


# Silhouette pour k de 2 à 8 : plus elle est haute, plus les groupes sont séparés
def ajouter_silhouette(X, choix_k):
    silhouettes = [float("nan")]
    for k in range(2, 9):
        modele = KMeans(n_clusters=k, n_init=10, random_state=42)
        etiquettes = modele.fit_predict(X)
        silhouettes.append(silhouette_score(X, etiquettes))

    choix_k["silhouette"] = silhouettes
    print("\n--- Q7 : choix du nombre de groupes ---")
    print(choix_k.round(3))
    choix_k.round(3).to_csv("resultats/tableaux/q7_choix_nombre_groupes.csv",
                            index=False, encoding="utf-8")

    valeurs_k = choix_k["k"].values[1:]
    valeurs_s = choix_k["silhouette"].values[1:]
    couleurs = []
    for k in valeurs_k:
        if k == 4:
            couleurs.append("tab:blue")
        else:
            couleurs.append("lightgray")

    figure, axe = plt.subplots(figsize=(7, 4))
    axe.bar(valeurs_k, valeurs_s, color=couleurs)
    for k, s in zip(valeurs_k, valeurs_s):
        axe.text(k, s + 0.01, f"{s:.2f}", ha="center")
    axe.set_ylim(0, 0.5)
    axe.set_xlabel("Nombre de groupes k")
    axe.set_ylabel("Silhouette moyenne (de 0 à 1)")
    axe.set_title("Q7 - Silhouette selon k (en bleu : k = 4 retenu)")
    figure.tight_layout()
    figure.savefig("resultats/figures/q7_silhouette.png", dpi=150)
    plt.close(figure)
    return choix_k


# k = 2 ne sépare que les formules, on garde 4 groupes, puis on vérifie leur stabilité
def faire_les_groupes(X, donnees):
    tableau = donnees[["abonne_id", "formule"]].copy()

    modele_2 = KMeans(n_clusters=2, n_init=10, random_state=42).fit(X)
    tableau["groupe_k2"] = modele_2.labels_
    print("\n--- Q7 : avec k = 2, les groupes ne font que séparer les formules ---")
    print(tableau.pivot_table(index="groupe_k2", columns="formule", values="abonne_id",
                              aggfunc="count", fill_value=0))

    modele = KMeans(n_clusters=4, n_init=10, random_state=42).fit(X)
    tableau["groupe"] = modele.labels_
    print(f"Silhouette pour k = 4 : {silhouette_score(X, modele.labels_):.3f}")

    # Stabilité : avec 5 autres graines, combien d'abonnés restent dans le même groupe ?
    print("\n--- Q7 : stabilité des groupes avec d'autres graines ---")
    for graine in [0, 1, 2, 7, 123]:
        tableau["autre"] = KMeans(n_clusters=4, n_init=10, random_state=graine).fit_predict(X)
        croise = tableau.pivot_table(index="groupe", columns="autre", values="abonne_id",
                                     aggfunc="count", fill_value=0)
        restes_ensemble = croise.max(axis=1).sum()
        print(f"graine {graine} : {restes_ensemble / len(tableau) * 100:.1f} % "
              "des abonnés dans le même groupe")
    return modele


# Moyennes de chaque groupe en valeurs réelles, et taux de départ (regardé après coup)
def decrire_groupes(donnees):
    profil = donnees.groupby("groupe")[VARIABLES_PROFIL].mean()
    profil["abonnes"] = donnees.groupby("groupe")["abonne_id"].count()

    formules = donnees.pivot_table(index="groupe", columns="formule", values="abonne_id",
                                   aggfunc="count", fill_value=0)
    for formule in ["Essentiel", "Confort", "Premium"]:
        profil["part_" + formule.lower()] = formules[formule] / profil["abonnes"]

    profil["taux_resiliation"] = donnees.groupby("groupe")["resilie"].mean()
    print("\n--- Q7 : profil de chaque groupe (valeurs d'origine) ---")
    print(profil.round(2))
    return profil


MESSAGES = {
    "Piliers Premium": "Merci de votre fidélité : parrainez un proche.",
    "Abonnés éloignés": "Venez dans la salle FitZone la plus proche de chez vous ou du travail.",
    "Insatisfaits": "Vous nous avez signalé un problème : voici ce que nous avons changé.",
    "Réguliers tranquilles": "Essayez la formule au-dessus : un mois de Confort ou de Premium offert.",
}


# Nom de la ligne qui a la plus grande (ou plus petite) valeur
def plus_grand(serie):
    return serie.sort_values().index[-1]


def plus_petit(serie):
    return serie.sort_values().index[0]


# Nomme les groupes d'après leurs moyennes, pas d'après leur numéro
def nommer_groupes(profil):
    restants = list(profil.index)
    noms = {}

    groupe = plus_grand(profil.loc[restants, "prix_mensuel_eur"])
    noms[groupe] = "Piliers Premium"
    restants.remove(groupe)

    groupe = plus_grand(profil.loc[restants, "distance_km"])
    noms[groupe] = "Abonnés éloignés"
    restants.remove(groupe)

    groupe = plus_grand(profil.loc[restants, "reclamations"])
    noms[groupe] = "Insatisfaits"
    restants.remove(groupe)

    noms[restants[0]] = "Réguliers tranquilles"
    return noms


def tracer_segments(profil, taux_global):
    taux = profil["taux_resiliation"].sort_values() * 100
    figure, axe = plt.subplots(figsize=(7, 4))
    axe.barh(taux.index, taux.values, color="steelblue")
    axe.axvline(taux_global * 100, color="red", linestyle="--", label="moyenne FitZone")
    axe.set_xlabel("Résiliations (%) - regardées après coup")
    axe.set_title("Q7 - Les quatre segments face au départ")
    axe.legend()
    figure.tight_layout()
    figure.savefig("resultats/figures/q7_resiliation_segments.png", dpi=150)
    plt.close(figure)


# Marge = prix - séances x 20 €
def ajouter_marge(donnees, cout_seance=COUT_SEANCE):
    donnees = donnees.copy()
    donnees["cout_coaching_eur"] = donnees["seances_coaching"] * cout_seance
    donnees["marge_eur"] = donnees["prix_mensuel_eur"] - donnees["cout_coaching_eur"]
    return donnees


# Bilan mensuel par segment ; les pertes sont la marge des abonnés partis
def bilan_mensuel(donnees):
    bilan = donnees.groupby("segment").agg(
        abonnes=("abonne_id", "count"),
        revenus_eur=("prix_mensuel_eur", "sum"),
        seances=("seances_coaching", "sum"),
        cout_coaching_eur=("cout_coaching_eur", "sum"),
        marge_eur=("marge_eur", "sum"),
        taux_resiliation=("resilie", "mean"),
    )
    partants = donnees[donnees["resilie"] == 1]
    bilan["pertes_departs_eur"] = partants.groupby("segment")["marge_eur"].sum()
    bilan["marge_par_abonne_eur"] = bilan["marge_eur"] / bilan["abonnes"]
    bilan["pertes_par_abonne_eur"] = bilan["pertes_departs_eur"] / bilan["abonnes"]
    bilan["part_chiffre_affaires"] = bilan["revenus_eur"] / bilan["revenus_eur"].sum()
    bilan["part_pertes"] = bilan["pertes_departs_eur"] / bilan["pertes_departs_eur"].sum()
    print("\n--- Q8 : bilan mensuel par segment (échantillon) ---")
    print(bilan.round(2))
    bilan.round(2).to_csv("resultats/tableaux/q8_bilan_segments.csv", encoding="utf-8")

    figure, axe = plt.subplots(figsize=(9, 5))
    bilan[["revenus_eur", "cout_coaching_eur", "pertes_departs_eur"]].plot(kind="bar", ax=axe)
    axe.set_ylabel("€ par mois (échantillon)")
    axe.set_xlabel("")
    axe.set_title("Q8 - Ce que rapporte et coûte chaque segment")
    axe.tick_params(axis="x", rotation=0)
    figure.tight_layout()
    figure.savefig("resultats/figures/q8_bilan_segments.png", dpi=150)
    plt.close(figure)
    return bilan


# Répond aux 3 sous-questions de la Q8
def repondre_q8(bilan, echelle):
    plus_gros_ca = plus_grand(bilan["revenus_eur"])
    print(f"\nEn chiffre d'affaires : {plus_gros_ca} rapporte le plus "
          f"({bilan.loc[plus_gros_ca, 'part_chiffre_affaires'] * 100:.0f} % du total).")

    rapporte = plus_grand(bilan["marge_eur"])
    print(f"Après le coaching, rapporte le plus : {rapporte}, marge de "
          f"{bilan.loc[rapporte, 'marge_eur']:.0f} €/mois (environ "
          f"{bilan.loc[rapporte, 'marge_eur'] * echelle:.0f} €/mois chez FitZone, "
          "si l'échantillon est représentatif).")

    coute = plus_grand(bilan["cout_coaching_eur"])
    part = bilan.loc[coute, "cout_coaching_eur"] / bilan.loc[coute, "revenus_eur"]
    print(f"Coûte le plus : {coute}, {bilan.loc[coute, 'cout_coaching_eur']:.0f} €/mois de "
          f"coaching, soit {part * 100:.0f} % de ce qu'il rapporte.")

    perd = plus_grand(bilan["pertes_departs_eur"])
    print(f"Fait perdre le plus en départs : {perd}, "
          f"{bilan.loc[perd, 'pertes_departs_eur']:.0f} €/mois "
          f"({bilan.loc[perd, 'part_pertes'] * 100:.0f} % des pertes).")

    deux_a_risque = list(bilan["taux_resiliation"].sort_values().index[-2:])
    part_deux = bilan.loc[deux_a_risque, "part_pertes"].sum()
    part_abonnes = bilan.loc[deux_a_risque, "abonnes"].sum() / bilan["abonnes"].sum()
    print(f"{deux_a_risque[1]} et {deux_a_risque[0]} : {part_abonnes * 100:.0f} % des abonnés, "
          f"mais {part_deux * 100:.0f} % des pertes dues aux départs.")

    pas_un_euro = plus_petit(bilan["pertes_par_abonne_eur"])
    print(f"Ne mérite pas un euro de fidélisation : {pas_un_euro}, "
          f"{bilan.loc[pas_un_euro, 'taux_resiliation'] * 100:.0f} % de départs et seulement "
          f"{bilan.loc[pas_un_euro, 'pertes_par_abonne_eur']:.2f} € perdus par abonné et par mois.")
    return rapporte


# Refait le calcul de 0 à 40 € la séance : la réponse change-t-elle ?
def sensibilite_cout_seance(donnees, bilan, rapporte):
    tableau = donnees[["segment", "prix_mensuel_eur", "seances_coaching"]].copy()
    lignes = []
    for cout in range(0, 41, 5):
        tableau["marge"] = tableau["prix_mensuel_eur"] - tableau["seances_coaching"] * cout
        marges = tableau.groupby("segment")["marge"].sum()
        ligne = {"cout_seance_eur": cout}
        for segment in marges.index:
            ligne[segment] = round(marges[segment])
        ligne["rapporte_le_plus"] = plus_grand(marges)
        lignes.append(ligne)
    sensibilite = pd.DataFrame(lignes)
    print("\n--- Q8 : marge mensuelle selon le coût d'une séance ---")
    print(sensibilite)
    sensibilite.to_csv("resultats/tableaux/q8_sensibilite_cout_seance.csv",
                       index=False, encoding="utf-8")

    revenus_p = bilan.loc["Piliers Premium", "revenus_eur"]
    seances_p = bilan.loc["Piliers Premium", "seances"]
    print(f"Au-delà de {revenus_p / seances_p:.1f} € la séance, "
          "les Piliers Premium coûtent plus qu'ils ne rapportent.")

    revenus_g = bilan.loc[rapporte, "revenus_eur"]
    seances_g = bilan.loc[rapporte, "seances"]
    seuil = (revenus_p - revenus_g) / (seances_p - seances_g)
    print(f"En dessous de {seuil:.1f} € la séance, ce sont les Piliers Premium qui rapportent "
          f"le plus. Au-dessus, la réponse « {rapporte} » ne change plus (testé jusqu'à 40 €).")


# Scénario : le segment le plus à risque partirait comme son voisin plus fidèle
def gain_segment_a_risque(bilan, centres, echelle):
    a_risque = plus_grand(bilan["taux_resiliation"])
    taux_risque = bilan.loc[a_risque, "taux_resiliation"]

    voisin = ""
    distance_min = float("inf")
    for nom in bilan.index:
        if bilan.loc[nom, "taux_resiliation"] < taux_risque:
            ecart = centres.loc[a_risque] - centres.loc[nom]
            distance = np.sqrt((ecart ** 2).sum())
            if distance < distance_min:
                distance_min = distance
                voisin = nom

    taux_voisin = bilan.loc[voisin, "taux_resiliation"]
    departs_evites = bilan.loc[a_risque, "abonnes"] * (taux_risque - taux_voisin)
    gain_mensuel = departs_evites * bilan.loc[a_risque, "marge_par_abonne_eur"]

    print(f"\nSegment le plus à risque : {a_risque} ({taux_risque * 100:.1f} % de départs).")
    print(f"Segment voisin plus fidèle : {voisin} ({taux_voisin * 100:.1f} % de départs).")
    print(f"Échantillon : {departs_evites:.0f} départs évités, {gain_mensuel:.0f} €/mois gardés.")
    print(f"FitZone (10 000 abonnés) : {departs_evites * echelle:.0f} départs évités, "
          f"{gain_mensuel * echelle:.0f} €/mois, soit {gain_mensuel * echelle * 12:.0f} € "
          "sur 12 mois (si l'échantillon est représentatif).")

    gain = pd.DataFrame([{
        "segment_a_risque": a_risque,
        "taux_actuel": round(taux_risque, 3),
        "segment_voisin": voisin,
        "taux_vise": round(taux_voisin, 3),
        "departs_evites_fitzone": round(departs_evites * echelle),
        "gain_mensuel_fitzone_eur": round(gain_mensuel * echelle),
        "gain_12_mois_fitzone_eur": round(gain_mensuel * echelle * 12),
    }])
    gain.to_csv("resultats/tableaux/q8_gain_segment_a_risque.csv", index=False, encoding="utf-8")


def analyser_q7_q8():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    os.makedirs("resultats/figures", exist_ok=True)
    os.makedirs("resultats/tableaux", exist_ok=True)

    donnees = charger_et_nettoyer()
    print("Nombre d'abonnes apres nettoyage :", len(donnees))
    X = standardiser(donnees)

    choix_k = methode_du_coude(X)

    choix_k = ajouter_silhouette(X, choix_k)

    modele = faire_les_groupes(X, donnees)
    donnees["groupe"] = modele.labels_

    profil = decrire_groupes(donnees)

    noms = nommer_groupes(profil)
    donnees["segment"] = donnees["groupe"].replace(noms)
    profil = profil.rename(index=noms)
    profil.index.name = "segment"
    profil["message_marketing"] = [MESSAGES[nom] for nom in profil.index]
    print("\n--- Q7 : les 4 segments ---")
    print(profil[["abonnes", "anciennete_mois", "prix_mensuel_eur", "distance_km",
                  "visites_par_mois", "reclamations", "taux_resiliation"]].round(2))
    profil.round(3).to_csv("resultats/tableaux/q7_profil_segments.csv", encoding="utf-8")
    centres = pd.DataFrame(modele.cluster_centers_, columns=VARIABLES_PROFIL).rename(index=noms)
    tracer_segments(profil, donnees["resilie"].mean())

    donnees = ajouter_marge(donnees)
    bilan = bilan_mensuel(donnees)

    # Échelle FitZone : 10 000 / 794
    echelle = NB_ABONNES_FITZONE / len(donnees)
    rapporte = repondre_q8(bilan, echelle)

    sensibilite_cout_seance(donnees, bilan, rapporte)

    gain_segment_a_risque(bilan, centres, echelle)

    print("\nTermine : tableaux dans resultats/tableaux/, figures dans resultats/figures/")


if __name__ == "__main__":
    analyser_q7_q8()

