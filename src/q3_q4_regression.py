import pandas as pd
import numpy as np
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