# CNN Image Classifier — Analyseur par Vision Artificielle

> **Projet Portfolio #2 — Intelligence Artificielle | Étudiant Ingénieur 4A**
> Spécialisation : Systèmes & Sécurité

---

## Description du Projet

Ce projet démontre l'application du **Deep Learning** pour la reconnaissance d'images en contexte de sécurité (panneaux de signalisation, véhicules). J'ai choisi d'utiliser le **Transfer Learning**, une technique industrielle qui permet de bénéficier de modèles déjà entraînés sur des millions d'images pour les spécialiser sur un besoin précis.

Le projet illustre la passerelle entre mes compétences en **Java/C** (rigueur de structure, POO) et ma spécialisation en **IA appliquée**. Maîtriser PyTorch est essentiel pour la conception de modèles de production aujourd'hui.

---

## Points Techniques Clés

| Aspect | Détail |
|---|---|
| **Backbone** | ResNet18 pré-entraîné sur ImageNet (11M paramètres) |
| **Strategy** | Transfer Learning — gel des couches convolutives |
| **Optimiseur** | Adam + ReduceLROnPlateau scheduler |
| **Régularisation** | Data Augmentation + Dropout(0.4) |
| **Analyse** | Courbes Loss/Accuracy + Matrice de confusion |
| **Framework** | PyTorch 2.x, torchvision, scikit-learn |

---

## Architecture du Modèle

```
Input Image (224×224×3)
        │
        ▼
┌─────────────────────────────────────────────────────┐
│          ResNet18 Backbone (GELÉ)                   │
│                                                     │
│  Conv1 → BN → ReLU → MaxPool                       │
│  ├─ Layer1 : 2× BasicBlock (64 filtres)            │
│  ├─ Layer2 : 2× BasicBlock (128 filtres)           │
│  ├─ Layer3 : 2× BasicBlock (256 filtres)           │
│  └─ Layer4 : 2× BasicBlock (512 filtres)           │
│                                                     │
│  Global Average Pooling → Vecteur 512-dim           │
│                                                     │
│  ⚙  Paramètres : ~11M    requires_grad = False ❄  │
└─────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────┐
│          Classifier Personnalisé (ENTRAÎNÉ)         │
│                                                     │
│  Flatten                                           │
│  Linear(512 → 256) + ReLU                         │
│  Dropout(p=0.4)   ← régularisation anti-overfitting│
│  Linear(256 → N_classes)                           │
│                                                     │
│  ⚙  Paramètres : ~132K   requires_grad = True  🔥 │
└─────────────────────────────────────────────────────┘
        │
        ▼
Logits → Softmax → [P(classe_1), ..., P(classe_N)]
```

### Pourquoi geler le Backbone ?

Les premières couches de ResNet18 ont appris à détecter des **features universelles** lors de l'entraînement sur ImageNet (1.2M images) :
- Couches basses → détection de **contours, textures, couleurs**
- Couches moyennes → formes géométriques, motifs
- Couches hautes → patterns sémantiques complexes

Geler ces couches (`requires_grad=False`) permet :
1. **Éviter le "catastrophic forgetting"** : on préserve les features précieuses acquises sur des millions d'images
2. **Réduire l'overfitting** : moins de paramètres entraînables = moins de risque de sur-apprentissage sur un petit dataset
3. **Accélérer l'entraînement** : pas de rétropropagation sur 11M de paramètres

### Optimisation

```
Loss    : CrossEntropyLoss (inclut LogSoftmax → pas de double application)
Optimiseur : Adam(lr=1e-3, weight_decay=1e-4)
Scheduler  : ReduceLROnPlateau(factor=0.5, patience=3)
              → divise le LR par 2 si val_loss stagne 3 époques
```

---

## Structure du Projet

```
CNN-Image-Classifier-App/
├── train_cnn.py          # Script d'entraînement principal (classes POO)
├── predict.py            # Inférence sur une image locale
├── requirements.txt      # Dépendances Python
├── README.md             # Ce fichier
│
├── data/                 # Dataset (généré automatiquement en mode démo)
│   ├── stop/
│   ├── priorite/
│   └── ...
│
├── best_model.pth        # Poids du meilleur modèle (généré après entraînement)
├── class_names.json      # Noms des classes (généré après entraînement)
├── training_curves.png   # Courbes Loss/Accuracy (généré après entraînement)
└── confusion_matrix.png  # Matrice de confusion (généré après entraînement)
```

---

## Installation

### Prérequis

- Python 3.10+
- pip ou conda
- GPU NVIDIA optionnel (CUDA 11.8+ recommandé pour l'accélération)

### 1. Cloner le dépôt

```bash
git clone https://github.com/<votre-username>/CNN-Image-Classifier-App.git
cd CNN-Image-Classifier-App
```

### 2. Créer un environnement virtuel

```bash
# Avec venv
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\activate           # Windows

# Ou avec conda
conda create -n cnn-classifier python=3.11
conda activate cnn-classifier
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

Pour GPU (CUDA 12.1) :
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

---

## Utilisation

### Entraînement

```bash
# Mode démo (dataset synthétique généré automatiquement)
python train_cnn.py

# Avec votre propre dataset (organisez vos images en sous-dossiers)
# data/
# ├── classe_A/  (ex: stop/)
# ├── classe_B/  (ex: danger/)
# └── ...
python train_cnn.py
```

**Sorties générées :**
- `best_model.pth` — poids du meilleur modèle (critère : val_accuracy)
- `class_names.json` — noms des classes pour l'inférence
- `training_curves.png` — courbes Loss et Accuracy
- `confusion_matrix.png` — matrice de confusion sur la validation

### Inférence / Prédiction

```bash
# Classifier une image réelle
python predict.py --image chemin/vers/image.jpg

# Top-5 prédictions
python predict.py --image image.png --top_k 5

# Sauvegarder le résultat visuel
python predict.py --image image.jpg --save resultat.png

# Mode démo (sans image réelle)
python predict.py --demo
```

### Personnaliser l'architecture

Pour adapter le modèle (paramètres dans `train_cnn.py`, section `CONFIG`) :

```python
CONFIG = {
    "num_epochs"    : 25,         # Plus d'époques pour un vrai dataset
    "batch_size"    : 64,         # Adapter selon la VRAM GPU
    "learning_rate" : 5e-4,       # LR plus faible pour le fine-tuning complet
    "val_split"     : 0.2,        # 80/20 train/val
    "freeze_backbone": False,     # False = fine-tuning complet (plus lent, potentiellement meilleur)
}
```

---

## Utiliser un Vrai Dataset

### Option 1 — Dataset CIFAR-10 (benchmark standard)

```python
# Modifier data_dir dans CONFIG et utiliser :
from torchvision.datasets import CIFAR10
# Ou télécharger depuis : https://www.cs.toronto.edu/~kriz/cifar.html
```

### Option 2 — German Traffic Sign Recognition Benchmark (GTSRB)

Idéal pour ce projet orienté sécurité routière :
```bash
# Téléchargement via torchvision
from torchvision.datasets import GTSRB
dataset = GTSRB(root="data", split="train", download=True)
```

### Option 3 — Dataset personnalisé

Organisez vos images dans des sous-dossiers :
```
data/
├── voiture/
│   ├── img001.jpg
│   └── ...
├── moto/
│   └── ...
└── camion/
    └── ...
```

---

## Analyse des Résultats

### Interpréter les Courbes d'Entraînement

```
Loss décroissante + Accuracy croissante = Entraînement correct ✓

Signaux d'overfitting à surveiller :
  • val_loss remonte alors que train_loss continue de baisser
  • Écart croissant entre train_acc et val_acc (> 10%)

Solutions : augmenter la Data Augmentation, ajouter du Dropout,
            réduire le nombre d'époques, utiliser weight_decay plus fort.
```

### Matrice de Confusion

La matrice de confusion révèle les biais du modèle :
- **Diagonale forte** → le modèle distingue bien les classes
- **Hors-diagonale élevé** → classes difficiles à séparer (visuellement similaires)

---

## Technologies Utilisées

| Technologie | Rôle |
|---|---|
| **PyTorch 2.x** | Framework Deep Learning, gestion GPU/CPU |
| **torchvision** | Modèles pré-entraînés, transforms d'images |
| **scikit-learn** | Matrice de confusion, métriques |
| **matplotlib** | Visualisation des courbes et résultats |
| **Pillow (PIL)** | Chargement et manipulation d'images |
| **NumPy** | Calculs numériques |

---

## Auteur

Étudiant Ingénieur 4A — Spécialisation Systèmes & Sécurité
Projet réalisé dans le cadre d'un portfolio IA/ML.

> *"Ce projet fait le lien entre mes compétences en Java/C (rigueur de structure)
> et ma spécialisation en IA. Maîtriser PyTorch est essentiel pour la conception
> de modèles de production aujourd'hui."*
