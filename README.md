# Reconnaissance de gestes de la main en temps réel

## 1. Description

Ce projet consiste à développer une application capable de reconnaître cinq gestes de la main en temps réel à partir d'une webcam.

Les cinq gestes reconnus sont :

- `fist`
- `one_finger`
- `two_fingers`
- `open_hand`
- `thumbs_up`

Le système utilise OpenCV pour le traitement d'image et Scikit-learn pour l'entraînement et la classification des gestes.

L'objectif est de permettre la reconnaissance automatique des gestes à partir de la silhouette de la main, sans utiliser de modèle pré-entraîné ni de réseau de neurones.

## 2. Technologies utilisées

- Python
- OpenCV
- NumPy
- Scikit-image
- Scikit-learn
- Matplotlib
- Joblib

## 3. Installation

### 3.1. Cloner le projet

```bash
git clone https://github.com/alaebouchikhi/HandGestureRecognition.git
cd HandGestureRecognition
```

### 3.2. Créer un environnement virtuel

```bash
python -m venv venv
```

### 3.3. Activer l'environnement sous Windows

```powershell
.\venv\Scripts\Activate.ps1
```

### 3.4. Installer les dépendances

```bash
pip install -r requirements.txt
```

## 4. Structure du projet

```text
HandGestureRecognition/
│
├── dataset/
│   ├── participant_01/
│   ├── participant_02/
│   ├── participant_03/
│   ├── participant_04/
│   └── participant_05/
│
├── models/
├── results/
├── screenshots/
│
├── preprocessing.py
├── collect_data.py
├── features.py
├── train.py
├── evaluate.py
├── app.py
├── requirements.txt
└── README.md
```

## 5. Prétraitement et segmentation

Le système effectue les opérations suivantes :

1. Acquisition de l'image depuis la webcam.
2. Définition d'une région d'intérêt (ROI).
3. Conversion de l'image en niveaux de gris.
4. Application d'un flou gaussien.
5. Soustraction de l'arrière-plan.
6. Seuillage binaire.
7. Application des opérations morphologiques.
8. Extraction du contour principal de la main.
9. Normalisation de la silhouette en 64 × 64 pixels.

L'arrière-plan est calibré à l'aide de la touche `B`.

## 6. Collecte des images

Pour lancer la collecte des images :

```bash
python collect_data.py
```

Le dataset contient cinq participants. Chaque participant fournit au moins 50 images pour chacun des cinq gestes.

Les images sont organisées par participant et par catégorie de geste.

**Touches utilisées :**

- `B` : calibrer l'arrière-plan.
- `Espace` : enregistrer une image.
- `N` : passer au geste suivant.
- `Q` : quitter.

Des variations de position, d'orientation et de distance de la main sont utilisées afin d'obtenir un dataset diversifié.

## 7. Extraction des caractéristiques

Deux méthodes d'extraction des caractéristiques sont utilisées.

### 7.1. Pixels bruts

L'image normalisée de 64 × 64 pixels est transformée en un vecteur de 4096 caractéristiques.

### 7.2. HOG (Histogram of Oriented Gradients)

La méthode HOG permet d'extraire les informations relatives aux contours et aux orientations des gradients de l'image.

Elle produit un vecteur de 1764 caractéristiques.

## 8. Entraînement des modèles

Pour lancer l'entraînement :

```bash
python train.py
```

Quatre combinaisons sont entraînées et comparées :

- Pixels + k-NN
- Pixels + SVM
- HOG + k-NN
- HOG + SVM

### Séparation des données

Les données sont réparties en deux groupes :

- Participants 01, 02, 03 et 04 : entraînement.
- Participant 05 : test final.

Le participant 05 n'est pas utilisé pendant l'entraînement afin d'évaluer la capacité de généralisation du modèle à un participant non vu.

## 9. Évaluation des modèles

Les modèles sont évalués à l'aide des métriques suivantes :

- Accuracy
- Precision
- Recall
- F1-score
- Matrice de confusion
- Temps moyen d'inférence par image.

Les matrices de confusion sont enregistrées dans le dossier `results/`.

### Résultats obtenus

| Modèle | Accuracy | Precision | Recall | F1-score | Temps moyen (ms/image) |
|---|---:|---:|---:|---:|---:|
| Pixels + KNN | 72,70 % | 78,93 % | 74,74 % | 70,21 % | 0,43 |
| Pixels + SVM | 81,90 % | 86,51 % | 83,33 % | 81,80 % | 3,99 |
| HOG + KNN | 94,54 % | 94,81 % | 94,62 % | 94,58 % | 0,11 |
| HOG + SVM | 94,83 % | 94,77 % | 94,81 % | 94,71 % | 1,58 |

Le modèle HOG + SVM obtient la meilleure accuracy avec 94,83 %.

Il est donc sélectionné comme modèle final pour la reconnaissance en temps réel.

## 10. Reconnaissance en temps réel

Après l'entraînement et la sauvegarde du modèle final, lancer :

```bash
python app.py
```

L'application utilise la webcam pour détecter et reconnaître les gestes de la main.

Les prédictions sont stabilisées à partir des cinq dernières prédictions afin de réduire les variations de reconnaissance.

Lorsqu'aucune main n'est détectée, l'application affiche le message `Aucune main`.

Le modèle utilisé est HOG + SVM.

**Touches utilisées :**

- `B` : calibrer l'arrière-plan.
- `Q` : quitter l'application.

## 11. Captures d'écran

Les captures d'écran du projet sont disponibles dans le dossier `screenshots/`.

Elles présentent :

- Les différentes étapes du prétraitement et de la segmentation.
- La reconnaissance du geste `fist`.
- La reconnaissance du geste `one_finger`.
- La reconnaissance du geste `two_fingers`.
- La reconnaissance du geste `open_hand`.
- La reconnaissance du geste `thumbs_up`.
- Le cas où aucune main n'est détectée.

Les matrices de confusion des quatre modèles sont disponibles dans le dossier `results/`.

## 12. Organisation des données

Les données sont réparties en deux groupes :

- Participants 01, 02, 03 et 04 : entraînement.
- Participant 05 : test final.

Cette séparation permet d'évaluer la capacité du modèle à reconnaître les gestes d'un participant qui n'a pas participé à son entraînement.

## 13. Auteurs

- Alae BOUCHIKHI
- Maryame DANI
- Imane SALHI
- Achraf HABSI