# Lance tout le projet FitZone, de la Q1 à la Q9 : python lancer_tout.py (depuis la racine)

import subprocess
import sys
import time

# Les 5 parties, dans l'ordre des questions
PARTIES = [
    ("Q1-Q2 : qui part, et le rôle de la distance (Dany)", "src.q1_q2_exploration"),
    ("Q3-Q4 : prévoir et expliquer la fréquentation (Amel)", "src.q3_q4_regression"),
    ("Q5-Q6 : qui appeler, et doubler l'équipe (Salma)", "src.q5_q6_ciblage"),
    ("Q7-Q8 : segments d'abonnés et rentabilité (Yastene)", "src.q7_q8_segments"),
    ("Q9 : les abonnés atypiques (Chedi)", "src.q9_atypiques"),
]

reussies = []
echouees = []
debut_total = time.time()

for titre, module in PARTIES:
    print()
    print("=" * 70)
    print(titre)
    print("=" * 70)
    debut = time.time()

    # Pareil que taper « python -m src.nom_du_fichier » dans le terminal
    resultat = subprocess.run([sys.executable, "-m", module])

    duree = time.time() - debut
    if resultat.returncode == 0:
        reussies.append(titre)
        print(f"-> Terminé en {duree:.0f} s")
    else:
        # Une partie qui plante n'empêche pas les suivantes de tourner
        echouees.append(titre)
        print(f"-> ERREUR dans {module} (voir le message ci-dessus)")

print()
print("=" * 70)
print(f"Bilan : {len(reussies)} partie(s) sur {len(PARTIES)} terminée(s) en {time.time() - debut_total:.0f} s")
for titre in echouees:
    print("   Échec :", titre)
print("Figures : resultats/figures/   Tableaux : resultats/tableaux/   Rapports : rapport/")
print("=" * 70)

# Code 1 si une partie a échoué
if len(echouees) > 0:
    sys.exit(1)
