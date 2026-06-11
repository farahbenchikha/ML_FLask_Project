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

## 🏗️ Architecture technique

---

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
