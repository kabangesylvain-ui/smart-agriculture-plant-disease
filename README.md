<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:11998e,100:38ef7d&height=200&section=header&text=Smart%20Agriculture&fontSize=52&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=D%C3%A9tection%20des%20maladies%20des%20plantes%20par%20vision%20par%20ordinateur&descSize=18&descAlignY=60" alt="Bannière Smart Agriculture" width="100%">

<img src="https://readme-typing-svg.herokuapp.com?font=Fira+Code&weight=600&size=20&pause=1200&color=11998E&center=true&vCenter=true&width=780&lines=54+305+images+%C2%B7+38+classes+de+maladies;Classification+97%2C8+%25+%C2%B7+Segmentation+IoU+95%2C76+%25;EfficientNet+%C2%B7+YOLOv8+%C2%B7+DeepLabV3%2B;API+FastAPI+%2B+dashboard+Streamlit" alt="Texte animé">

<br>

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF)](https://docs.ultralytics.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.95-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.22-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

**Projet Master 2 · Data Science · Vision par ordinateur appliquée à l'agriculture**

*Détecter, localiser et segmenter les maladies foliaires à partir d'une simple photo de feuille.*

</div>

---

> **En 30 secondes.** Un système de **vision par ordinateur à trois niveaux** entraîné sur **54 305 images** (PlantVillage, 38 classes) : **classer** la maladie (**97,8 %** d'exactitude), la **localiser** dans l'image (YOLOv8, mAP50 **44,9 %**) et **segmenter** la zone atteinte (DeepLabV3+, IoU **95,76 %**). L'ensemble est exposé par une **API FastAPI** et un **dashboard Streamlit** avec authentification et suivi de capteurs.

---

## 📑 Table des matières

| | Section | | Section |
|---|---------|---|---------|
| 1 | [Contexte et objectif](#-contexte-et-objectif) | 8 | [Analyse critique](#-analyse-critique) |
| 2 | [Le problème central](#-le-problème-central) | 9 | [Vidéo de démonstration](#-vidéo-de-démonstration) |
| 3 | [Description du projet](#-description-du-projet) | 10 | [Installation et lancement](#-installation-et-lancement) |
| 4 | [Données](#-données) | 11 | [Structure du projet](#-structure-du-projet) |
| 5 | [Modèles et architecture](#-modèles-et-architecture) | 12 | [Technologies](#-technologies) |
| 6 | [Résultats commentés](#-résultats-commentés) | 13 | [Compétences démontrées](#-compétences-démontrées) |
| 7 | [Dashboard Streamlit](#-dashboard-streamlit) | 14 | [Limites et perspectives](#-limites-et-perspectives) |

---

## 🎯 Contexte et objectif

Les maladies des plantes provoquent des **pertes de rendement importantes**. Les repérer à l'œil nu demande de l'expertise, du temps et des déplacements : la **détection manuelle est lente et coûteuse**, et un diagnostic tardif laisse la maladie se propager.

**Objectif :** concevoir un système de vision par ordinateur qui, à partir d'une photo de feuille, **identifie la maladie, la localise et délimite la zone atteinte**, puis rend ce diagnostic accessible via une API et une interface web.

| # | Objectif spécifique |
|---|---------------------|
| 1 | **Classer** la feuille parmi 38 classes (espèce et maladie) |
| 2 | **Détecter** la zone malade avec une boîte englobante |
| 3 | **Segmenter** précisément la surface atteinte, au pixel près |
| 4 | Comparer plusieurs architectures et mesurer chaque tâche avec sa métrique |
| 5 | Exposer les modèles derrière une **API REST** |
| 6 | Fournir un **dashboard** utilisable par un non-spécialiste |

## 🧩 Le problème central

> **Comment passer d'une photo de feuille à un diagnostic exploitable (quelle maladie, où, sur quelle surface), avec des modèles assez fiables pour être utiles et assez légers pour être déployés ?**

| Difficulté | Pourquoi c'est difficile | Réponse apportée |
|------------|--------------------------|------------------|
| **38 classes proches** | Plusieurs maladies d'une même espèce se ressemblent visuellement | EfficientNet (B0 à B3), comparaison de variantes |
| **Savoir où est la maladie** | Une étiquette de classe ne localise rien | Détection d'objets (YOLOv8n) |
| **Mesurer l'étendue** | Une boîte englobe aussi du fond sain | Segmentation sémantique (DeepLabV3+) |
| **Trois tâches, trois métriques** | Accuracy, mAP et IoU ne se comparent pas | Chaque modèle est évalué avec sa métrique propre |
| **Utilisabilité** | Un notebook ne sert pas un agriculteur | API FastAPI et dashboard Streamlit |
| **Lecture des résultats** | 38 classes rendent une matrice de confusion dense | Métriques par classe et graphiques d'analyse |

## 📖 Description du projet

Le projet couvre toute la chaîne : **exploration des données, entraînement de trois familles de modèles, évaluation, puis mise à disposition** via une API et un dashboard. Le dashboard comprend une page d'accueil, une page de connexion, des paramètres, un suivi de **capteurs IoT** et des statistiques globales du jeu de données.

## 🗂️ Données

| **Caractéristique** | **Valeur** |
|---------------------|------------|
| **Nom** | PlantVillage |
| **Images** | 54 305 |
| **Classes** | 38 classes de maladies (espèces et états sains) |
| **Format** | JPG, RGB |

### Distribution des classes

<p align="center">
  <img src="images/EDA.png" alt="Distribution des classes" width="85%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Le nombre d'images par classe, issu de l'analyse exploratoire. <!-- À COMPLÉTER : classe la plus fournie / la moins fournie --> |
| 🧠 **Interprétation** | Ce graphique conditionne tout le reste : si les classes sont **déséquilibrées**, l'exactitude globale peut masquer de mauvais résultats sur les classes rares. C'est pourquoi les métriques **par classe** sont présentées plus bas. |

## 🧠 Modèles et architecture

<p align="center">
  <img src="architecture.png" alt="Schéma d'architecture" width="85%">
</p>

```mermaid
flowchart LR
    A["📷 Photo de feuille"] --> B["⚙️ API FastAPI"]
    B --> C["🏷️ Classification<br/>EfficientNet B0-B3"]
    B --> D["📦 Détection<br/>YOLOv8n"]
    B --> E["🎨 Segmentation<br/>DeepLabV3+"]
    C --> F["🖥️ Dashboard Streamlit"]
    D --> F
    E --> F
```

| **Tâche** | **Modèle** | **Métrique** | **Résultat** | **Rôle** |
|-----------|------------|--------------|-------------:|----------|
| **Classification** | EfficientNet B0-B3 | Exactitude | **97,8 %** | Quelle maladie ? |
| **Détection d'objets** | YOLOv8n | mAP50 | **44,9 %** | Où est-elle ? |
| **Segmentation sémantique** | DeepLabV3+ | IoU | **95,76 %** | Quelle surface est atteinte ? |

> **Attention à la lecture :** ces trois chiffres **ne se comparent pas entre eux**. Une exactitude de 97,8 % et un mAP50 de 44,9 % mesurent des choses différentes, sur des tâches de difficulté différente.

## 📈 Résultats commentés

### 1 · Matrice de confusion

<p align="center">
  <img src="images/Matrice%20de%20confusion.png" alt="Matrice de confusion" width="85%">
</p>

| | |
|---|---|
| 👁️ **Observation** | La matrice croise la classe réelle (lignes) et la classe prédite (colonnes) sur les 38 classes. <!-- À COMPLÉTER : 2 ou 3 classes les plus confondues --> |
| 🧠 **Interprétation** | Une **diagonale dense** traduit les bonnes prédictions, ce qui est cohérent avec 97,8 % d'exactitude. Les erreurs se lisent **hors diagonale** : elles révèlent les maladies que le modèle confond entre elles, souvent des maladies proches d'une même espèce. C'est l'outil qui dit **où** le modèle se trompe, pas seulement **combien**. |

### 2 · Métriques par classe

<p align="center">
  <img src="images/M%C3%A9trique.png" alt="Métriques par classe" width="85%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Précision, rappel et F1 pour chacune des 38 classes. <!-- À COMPLÉTER : classe la plus faible --> |
| 🧠 **Interprétation** | L'exactitude globale est une **moyenne** : elle peut cacher une classe mal reconnue. Le rappel est le chiffre à surveiller en agriculture, car **manquer une plante malade** coûte plus cher qu'une fausse alerte. |

### 3 · Graphiques d'analyse

<p align="center">
  <img src="images/Graphique.png" alt="Graphiques d'analyse" width="85%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Courbes et graphiques de suivi des entraînements. <!-- À COMPLÉTER : nombre d'époques, courbes de perte, convergence --> |
| 🧠 **Interprétation** | Des courbes d'entraînement et de validation **proches** indiquent l'absence de surapprentissage marqué. Un écart croissant entre les deux signalerait que le modèle mémorise au lieu de généraliser. |

## 🖥️ Dashboard Streamlit

Le dashboard donne accès aux modèles à un utilisateur non technique. Il contient cinq écrans.

### 1 · Page d'accueil

<p align="center">
  <img src="images/Page%20d'accueil.png" alt="Page d'accueil" width="85%">
</p>

| | |
|---|---|
| 🧠 **Ce que ça démontre** | Le point d'entrée de l'application : un utilisateur arrive sur une interface qui présente le service, sans connaître PyTorch ni l'API. |

### 2 · Page de connexion

<p align="center">
  <img src="images/Page%20de%20connexion.png" alt="Page de connexion" width="85%">
</p>

| | |
|---|---|
| 🧠 **Ce que ça démontre** | Un **contrôle d'accès** : l'application n'est pas ouverte à tous. C'est un réflexe de mise en production, qui prépare une gestion des utilisateurs et des droits. |

### 3 · Paramètres

<p align="center">
  <img src="images/param%C3%A8tre.png" alt="Paramètres" width="85%">
</p>

| | |
|---|---|
| 🧠 **Ce que ça démontre** | Les réglages sont **accessibles depuis l'interface** plutôt que codés en dur, ce qui permet d'ajuster le comportement sans toucher au code. <!-- À COMPLÉTER : paramètres disponibles --> |

### 4 · Capteurs IoT

<p align="center">
  <img src="images/capteur.png" alt="Capteurs IoT" width="85%">
</p>

| | |
|---|---|
| 🧠 **Ce que ça démontre** | L'ouverture vers l'**agriculture connectée** : croiser le diagnostic visuel avec des mesures de terrain (humidité, température, etc.) pour contextualiser le risque. <!-- À COMPLÉTER : mesures réelles ou simulées ? --> |

### 5 · Statistiques globales du dataset

<p align="center">
  <img src="images/%F0%9F%93%8B%20Statistiques%20globales%20du%20dataset.png" alt="Statistiques globales du dataset" width="85%">
</p>

| | |
|---|---|
| 🧠 **Ce que ça démontre** | La **transparence sur les données** : l'utilisateur voit sur quoi les modèles ont été entraînés, ce qui aide à juger leur domaine de validité. |

## 🔬 Analyse critique

Un projet de vision par ordinateur ne se juge pas seulement à ses meilleurs chiffres. Voici les points de vigilance, la cause et le correctif prévu.

| Constat | Pourquoi c'est important | Correctif prévu |
|---------|--------------------------|-----------------|
| **mAP50 de 44,9 %**, nettement plus bas que les autres tâches | La détection est le **maillon faible** du système : la localisation est moins fiable que la classification | Variante plus grande de YOLOv8 (s, m), davantage d'époques, vérification de la qualité des boîtes annotées |
| **PlantVillage est photographié en conditions contrôlées** (feuille isolée sur fond uniforme) | Les 97,8 % ne se transfèrent pas automatiquement à des photos de **terrain** (fond complexe, lumière variable) | Tester sur un jeu de photos réelles (par exemple PlantDoc) ou sur des images prises au champ |
| **Plusieurs images d'une même feuille** existent dans PlantVillage | Un découpage entraînement / test fait au niveau de l'image peut **gonfler** l'exactitude (fuite de données) | Vérifier que le découpage sépare les feuilles et non les images, et le documenter |
| **Origine des annotations** de détection et de segmentation | PlantVillage fournit des étiquettes de classe, pas des boîtes ni des masques | Préciser comment ces annotations ont été produites (outil, génération automatique, annotation manuelle) |
| **Cultures du jeu de données** | PlantVillage ne couvre qu'un nombre limité d'espèces (à ma connaissance, pas l'olivier, le palmier-dattier ni les agrumes, importants en Tunisie) | Constituer un jeu local sur les cultures tunisiennes |
| **Un seul indicateur par tâche** | L'exactitude moyenne masque les classes faibles | Présenter F1 et rappel par classe (déjà le cas) et un intervalle de confiance |
| **Tableau des modèles répété** | Lourdeur de lecture | Un seul tableau (corrigé dans cette version) |
| **Noms de fichiers d'images** avec espaces, accents et émoji | Fragiles sur GitHub et dans les URL | Renommer en minuscules sans accent (`matrice_confusion.png`) |

> Ces points sont **assumés et documentés** : savoir où s'arrête la validité d'un modèle fait partie de la rigueur attendue d'un data scientist.

## 🎥 Vidéo de démonstration

[▶️ Regarder la démonstration complète du projet (10 min 16 s)](https://drive.google.com/file/d/1D3X0OknKJvb_A9PUGH0aEeouIggXTfbv/view?usp=sharing)

## 🚀 Installation et lancement

### Prérequis

- Python 3.10
- GPU conseillé pour l'entraînement (l'inférence fonctionne aussi sur CPU)
- Le jeu de données [PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset), à télécharger séparément

<details open>
<summary><b>📦 Étapes d'installation</b></summary>

**1. Cloner le dépôt**

```bash
git clone https://github.com/kabangesylvain-ui/smart-agriculture-plant-disease.git
cd smart-agriculture-plant-disease
```

**2. Créer un environnement virtuel**

```bash
python -m venv venv

# Windows (CMD / PowerShell)
venv\Scripts\activate

# Windows (Git Bash)
source venv/Scripts/activate

# macOS / Linux
source venv/bin/activate
```

**3. Installer les dépendances**

```bash
pip install -r requirements.txt
```

**4. Lancer l'API FastAPI**

```bash
uvicorn api.main:app --reload --port 8000
```

La documentation interactive est disponible sur http://localhost:8000/docs.

**5. Lancer le dashboard Streamlit**

```bash
streamlit run app.py
```

</details>

> Les noms de modules (`api.main`, `app.py`) sont à adapter à l'organisation réelle du dépôt.

## 📁 Structure du projet

<details>
<summary><b>Afficher l'arborescence</b></summary>

```
smart-agriculture-plant-disease/
├── images/               # Captures d'écran et graphiques du README
├── architecture.png      # Schéma d'architecture
├── notebooks/            # Exploration, entraînement et évaluation
├── api/                  # API FastAPI (inférence des trois modèles)
├── models/               # Poids des modèles (non versionnés si volumineux)
├── app.py                # Dashboard Streamlit
├── requirements.txt
└── README.md
```

</details>

## 🧰 Technologies

| Domaine | Outils |
|---------|--------|
| **Langage** | Python 3.10 |
| **Deep learning** | PyTorch 2.0 |
| **Classification** | EfficientNet (B0 à B3) |
| **Détection** | YOLOv8n (Ultralytics) |
| **Segmentation** | DeepLabV3+ |
| **API** | FastAPI |
| **Dashboard** | Streamlit |
| **Données** | PlantVillage (54 305 images, 38 classes) |

## 🏆 Compétences démontrées

- **Vision par ordinateur** sur trois tâches : classification, détection, segmentation
- Entraînement et comparaison d'architectures (**EfficientNet, YOLOv8, DeepLabV3+**)
- **Évaluation rigoureuse** : métrique adaptée à chaque tâche, matrice de confusion, métriques par classe
- **Mise en production** : API REST (FastAPI) et dashboard (Streamlit) avec authentification
- Ouverture à l'**IoT** et à l'agriculture connectée
- **Esprit critique** : limites de généralisation, qualité des annotations, risque de fuite de données

## 🚧 Limites et perspectives

**Limites**

- Les performances sont mesurées sur **PlantVillage**, photographié en conditions contrôlées : elles ne garantissent pas la même fiabilité sur des photos de terrain.
- La **détection** (mAP50 44,9 %) est nettement moins performante que la classification et la segmentation.
- Le jeu de données couvre un nombre limité d'espèces, qui ne correspondent pas toutes aux cultures tunisiennes.
- Un diagnostic automatique est une **aide à la décision** : il ne remplace pas l'avis d'un agronome.

**Perspectives**

- Évaluer sur des **photos réelles de terrain** et sur des cultures locales
- Améliorer la détection (modèle plus grand, meilleure annotation)
- Vérifier et documenter le découpage entraînement / test
- Embarquer le modèle sur **mobile ou en périphérie** (EfficientNet est adapté)
- Relier le diagnostic aux **capteurs** pour recommander une action (traitement, irrigation)
- Conteneuriser l'ensemble avec Docker

---

<div align="center">

### 👤 Auteur

**Sylvain Kabange Mbuya** · Master 2 Data Science

[![GitHub](https://img.shields.io/badge/GitHub-kabangesylvain--ui-181717?logo=github)](https://github.com/kabangesylvain-ui)

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:38ef7d,100:11998e&height=100&section=footer" alt="" width="100%">

</div>
