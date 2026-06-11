# 🧠 Decisio - ML Retail Assistant

> Assistant décisionnel pour magasins basé sur le Machine Learning | Segmentation produit | Prévision de demande | Alerte rupture | Analyse panier

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-2.0+-000000.svg?style=flat&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-F7931E.svg?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🎯 Objectif du projet

**Decisio** est une application web SaaS qui aide les gestionnaires de magasins à prendre des **décisions rapides et simples** grâce à l'intelligence artificielle.

Le but est de **transformer des données brutes en actions concrètes** :
- Passer d'une logique **réactive** à une logique **prédictive**
- Proposer des **recommandations claires** (pas de résultats techniques complexes)
- Aider à **optimiser les stocks, les promotions et la fidélisation**

---

## 🧩 Modules ML disponibles

| Module | Fonction | Bénéfice métier |
|--------|----------|-----------------|
| **🧩 Profil produit** | Clustering DBSCAN pour segmenter les produits | Promotions ciblées, bundles, optimisation stock |
| **📈 Niveau de demande** | Régression Random Forest (Faible/Moyen/Fort) | Anticiper les réapprovisionnements |
| **⚠️ Risque rupture** | Classification Random Forest (OK / Attention) | Éviter les ruptures de stock |
| **🛒 Taille panier** | Classification Logistique (Petit / Grand panier) | Fidélisation, service premium, upsell |

---

##  Architecture technique

##  Description des fichiers

| Fichier/Dossier | Description |
|-----------------|-------------|
| `app.py` | Application Flask principale, contient les routes et la logique de prédiction |
| `models/` | Dossier contenant tous les modèles ML pré-entraînés au format joblib |
| `static/style.css` | Feuille de style CSS pour l'interface utilisateur |
| `templates/` | Dossier des templates HTML (Jinja2) |
| `train_bo1.py` | Script d'entraînement du modèle DBSCAN (segmentation produit) |
| `train_bo2.py` | Script d'entraînement du modèle de régression (demande) |
| `train_bo3.py` | Script d'entraînement du modèle de classification (rupture) |
| `train_bo4.py` | Script d'entraînement du modèle de classification (panier) |
| `requirements.txt` | Liste des dépendances Python nécessaires |
| `README.md` | Documentation du projet |

##  Modèles ML

| Modèle | Algorithme | Usage |
|--------|-----------|-------|
| `bo1_dbscan_bundle.joblib` | DBSCAN + NearestNeighbors | Segmentation des produits en clusters marketing |
| `bo2_sales_reg.joblib` | RandomForestRegressor | Prédiction du niveau de demande (Faible/Moyen/Fort) |
| `bo3_stockout_clf.joblib` | RandomForestClassifier | Détection du risque de rupture de stock |
| `bo4_order_clf.joblib` | LogisticRegression | Classification de la taille du panier (Petit/Grand) |
| `bo4_meta.joblib` | Métadonnées | Seuil du quantile 75% pour la classification panier |

## 🚀 Installation et exécution locale

### 1. Cloner le dépôt
git clone https://github.com/farahbenchikha/ML_FLask_Project.git

cd ML_FLask_Project/Decisio

├── requirements.txt # Dépendances Python

└── README.md # Documentation

### 2. Créer un environnement virtuel
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python3 -m venv venv
source venv/bin/activate

### 3. Installer les dépendances
pip install -r requirements.txt

### 4. Lancer l'application
python app.py

### 5. Accéder à l'application
Ouvre ton navigateur et va sur : http://127.0.0.1:5000

### Données d'entraînement
| Fichier | Description | Utilisation |
|--------|----------|-----------------|
| **ecommerce_data_messy.csv** | Données produits (prix, ventes, stock, retours) | BO1, BO2, BO3 |
| **data.csv** | Données transactions clients (pays, montant, quantités) | BO4 |


## 🎨 Interface utilisateur

L'application propose une interface **simple et intuitive** :

- **Accueil** : Présentation des modules
- **Tableau de bord** : Accès rapide aux 4 modules
- **Chaque module** contient :
  - Un formulaire avec des champs expliqués en langage "magasin"
  - Un bouton "Exemple" pour tester rapidement
  - Un résultat clair + recommandations actions (marketing/logistique)

---

## 🧠 Détail des modèles ML

### BO1 - Segmentation produit (DBSCAN)

| Élément | Description |
|---------|-------------|
| **Algorithme** | DBSCAN + NearestNeighbors |
| **Features** | prix, prix concurrent, stock, ventes, délai, taux de retour |
| **Sortie** | Cluster (0=Star, 1=Sensible prix, 2=Risque, 3=Niche) |

### BO2 - Niveau de demande (Régression)

| Élément | Description |
|---------|-------------|
| **Algorithme** | RandomForestRegressor |
| **Sortie** | Faible (<25) / Moyenne (25-70) / Forte (>70) |

### BO3 - Risque rupture (Classification)

| Élément | Description |
|---------|-------------|
| **Algorithme** | RandomForestClassifier |
| **Sortie** | OK (pas de rupture) / Attention (rupture probable) |

### BO4 - Taille panier (Classification)

| Élément | Description |
|---------|-------------|
| **Algorithme** | LogisticRegression |
| **Seuil** | Quantile 75% du montant total |
| **Sortie** | Petit panier / Grand panier |

---

## 🔧 Préprocessing des données

Chaque script d'entraînement inclut un nettoyage robuste :

- Conversion des virgules en points (`,` → `.`)
- Suppression des caractères non numériques (€, $, espaces)
- Gestion des valeurs manquantes (`unknown`, `?`, `NaN` → imputation)
- Encodage des variables catégorielles (OneHotEncoder)

---

## 📦 Dépendances principales
- flask              # Framework web
- pandas             # Manipulation de données
- numpy              # Calculs numériques
- scikit-learn       # Modèles ML (DBSCAN, RandomForest, Logistic)
- joblib             # Sauvegarde/chargement des modèles
