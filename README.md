# 🏦 Détection de Fraude Bancaire

Projet de Machine Learning appliqué à la détection de transactions frauduleuses sur un dataset de cartes bancaires réelles (anonymisé).

---

## 📌 Objectif

Identifier automatiquement les transactions frauduleuses parmi ~285 000 opérations bancaires, dans un contexte de **fort déséquilibre de classes** (fraudes = 0.17% des transactions).

---

## 📂 Dataset

- **Source** : [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Taille** : 284 807 transactions
- **Features** : 28 composantes PCA anonymisées (V1–V28) + `Time`, `Amount`, `Class`
- **Classe cible** : `0` = Non-Fraude, `1` = Fraude

---

## ⚙️ Pipeline ML

### 1. Exploration & Analyse
- Visualisation du déséquilibre de classes
- Distribution temporelle des fraudes vs transactions normales
- Analyse des montants par classe (boxplot)

### 2. Prétraitement
- Normalisation de `Amount` et `Time` avec `StandardScaler`
- Split stratifié 80/20 (`train_test_split` avec `stratify=y`)

### 3. Modèles entraînés

| Modèle | Approche | Gestion du déséquilibre |
|---|---|---|
| **Isolation Forest** | Non-supervisé (détection d'anomalies) | `contamination=0.002` |
| **Random Forest** | Supervisé | `class_weight='balanced'` |
| **XGBoost** | Supervisé + Boosting | SMOTE (suréchantillonnage synthétique) |

### 4. Évaluation
- `classification_report` (Precision, Recall, F1-Score)
- Matrice de confusion
- Focus sur le **Recall de la classe 1** (minimiser les fraudes manquées)

---

## 🧪 Technologies

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-latest-green)
![Imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-red)
![Pandas](https://img.shields.io/badge/Pandas-latest-lightblue)

- Python, Pandas, NumPy
- Scikit-learn (Isolation Forest, Random Forest, StandardScaler)
- XGBoost
- Imbalanced-learn (SMOTE)
- Matplotlib, Seaborn

---

## 🚀 Lancer le projet

```bash
# Cloner le dépôt
git clone https://github.com/Rafikdjm/fraud-detection.git
cd fraud-detection

# Installer les dépendances
pip install -r requirements.txt

# Télécharger le dataset (Kaggle)
# Placer creditcard.csv dans le dossier racine

# Lancer le notebook
jupyter notebook bancaire.ipynb
```

---

## 📊 Résultats clés

- **Isolation Forest** : bonne détection sans labels, mais précision limitée
- **Random Forest** : fort Recall sur la classe fraude grâce à `class_weight='balanced'`
- **XGBoost + SMOTE** : meilleur compromis Precision/Recall sur la classe minoritaire

---

## 👤 Auteur

**Rafik** — Étudiant en MSc Data Science, AI & Management  
[GitHub](https://github.com/Rafikdjm)
