import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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