"""
train_cnn.py — Entraînement d'un classifieur d'images par Transfer Learning
Auteur  : Étudiant Ingénieur 4A — Projet Portfolio IA
Framework : PyTorch
Backbone  : ResNet18 pré-entraîné sur ImageNet

Description :
    Ce script entraîne un modèle de classification d'images en exploitant
    le Transfer Learning à partir de ResNet18. Les premières couches du réseau
    sont "gelées" (frozen) pour préserver les représentations visuelles génériques
    apprises sur ImageNet. Seules les couches finales sont ré-entraînées sur le
    dataset cible, ce qui réduit drastiquement le temps d'entraînement et le
    risque d'overfitting sur un petit dataset.
"""

import os
import copy
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ─────────────────────────────────────────────────────────────
# Configuration globale
# ─────────────────────────────────────────────────────────────
CONFIG = {
    "data_dir"      : "data",           # Dossier racine du dataset (sous-dossiers = classes)
    "num_epochs"    : 15,               # Nombre de passes complètes sur le dataset
    "batch_size"    : 32,               # Taille des mini-batches
    "learning_rate" : 1e-3,             # Taux d'apprentissage initial pour Adam
    "val_split"     : 0.2,              # 20% des données pour la validation
    "num_workers"   : 2,                # Threads de chargement des données
    "model_save_path": "best_model.pth",# Chemin de sauvegarde du meilleur modèle
    "freeze_backbone": True,            # Geler ou non les couches du backbone
    "img_size"      : 224,              # Taille d'entrée standard pour ResNet
    "seed"          : 42,
}

# Fixer la graine pour la reproductibilité
torch.manual_seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])


# ─────────────────────────────────────────────────────────────
# 1. Pipeline de transformation des images (Data Augmentation)
# ─────────────────────────────────────────────────────────────
class DataTransforms:
    """
    Encapsule les pipelines de transformation pour l'entraînement et la validation.

    La Data Augmentation (train_transforms) est une technique de régularisation :
    en appliquant des transformations aléatoires (rotation, flip, crop), on expose
    le modèle à des variantes artificielles de chaque image. Cela améliore la
    généralisation et réduit l'overfitting sans collecter plus de données réelles.

    Les transforms de validation (val_transforms) sont volontairement simples :
    on n'augmente pas les données de validation pour mesurer la vraie performance.
    """

    def __init__(self, img_size: int = 224):
        # Valeurs de normalisation d'ImageNet (moyenne et écart-type par canal RGB)
        # Ces valeurs DOIVENT être identiques à celles utilisées lors du pré-entraînement
        # de ResNet18 pour que les features extraites restent cohérentes.
        imagenet_mean = [0.485, 0.456, 0.406]
        imagenet_std  = [0.229, 0.224, 0.225]

        self.train_transforms = transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),  # Marge pour le random crop
            transforms.RandomCrop(img_size),                    # Crop aléatoire → invariance à la position
            transforms.RandomHorizontalFlip(p=0.5),             # Flip horizontal → symétrie
            transforms.RandomRotation(degrees=15),              # Rotation ±15° → robustesse à l'orientation
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),  # Variation colorimétrique
            transforms.ToTensor(),                              # [0,255] → [0.0,1.0] + HWC→CHW
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])

        self.val_transforms = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])


# ─────────────────────────────────────────────────────────────
# 2. Chargement et partitionnement du dataset
# ─────────────────────────────────────────────────────────────
class ImageDatasetLoader:
    """
    Charge un dataset organisé en sous-dossiers (un dossier par classe),
    applique les transformations et crée les DataLoaders pour l'entraînement
    et la validation.

    Structure du dossier attendue :
        data/
        ├── classe_A/
        │   ├── img001.jpg
        │   └── ...
        ├── classe_B/
        │   └── ...
        └── ...
    """

    def __init__(self, config: dict):
        self.config   = config
        transforms_   = DataTransforms(img_size=config["img_size"])
        self.train_tf = transforms_.train_transforms
        self.val_tf   = transforms_.val_transforms

    def load(self):
        """
        Charge le dataset complet, le divise en train/val, et retourne
        les DataLoaders ainsi que les informations sur les classes.
        """
        # Chargement initial avec les transforms d'entraînement pour obtenir les classes
        full_dataset = datasets.ImageFolder(
            root=self.config["data_dir"],
            transform=self.train_tf
        )

        self.class_names = full_dataset.classes
        self.num_classes = len(self.class_names)
        n_total          = len(full_dataset)
        n_val            = int(n_total * self.config["val_split"])
        n_train          = n_total - n_val

        print(f"[INFO] Classes détectées : {self.class_names}")
        print(f"[INFO] Images totales    : {n_total}  (train={n_train}, val={n_val})")

        # Partitionnement aléatoire reproductible
        generator = torch.Generator().manual_seed(self.config["seed"])
        train_subset, val_subset = random_split(full_dataset, [n_train, n_val], generator=generator)

        # Appliquer les transforms de validation sur le sous-ensemble de validation
        val_subset.dataset = copy.deepcopy(full_dataset)
        val_subset.dataset.transform = self.val_tf

        train_loader = DataLoader(
            train_subset,
            batch_size=self.config["batch_size"],
            shuffle=True,
            num_workers=self.config["num_workers"],
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_subset,
            batch_size=self.config["batch_size"],
            shuffle=False,
            num_workers=self.config["num_workers"],
            pin_memory=True,
        )

        return train_loader, val_loader


# ─────────────────────────────────────────────────────────────
# 3. Construction du modèle (Transfer Learning)
# ─────────────────────────────────────────────────────────────
class TransferLearningModel(nn.Module):
    """
    Modèle de classification basé sur ResNet18 avec modification de la
    couche de sortie (fully connected layer) pour s'adapter au nombre
    de classes du dataset cible.

    Architecture :
        ┌─────────────────────────────────────────┐
        │  ResNet18 Backbone (14 blocs convolutifs)│  ← Gelé si freeze_backbone=True
        │  Feature Extractor : 512 feature maps   │
        ├─────────────────────────────────────────┤
        │  Global Average Pooling                 │
        ├─────────────────────────────────────────┤
        │  FC : 512 → 256, ReLU, Dropout(0.4)    │  ← Ré-entraîné
        │  FC : 256 → num_classes                 │  ← Ré-entraîné
        └─────────────────────────────────────────┘

    Pourquoi "geler" les premières couches (freeze) ?
    ─────────────────────────────────────────────────
    ResNet18 a été pré-entraîné sur ImageNet (1.2 million d'images, 1000 classes).
    Ses premières couches ont appris à détecter des features universelles :
    contours, textures, formes géométriques — des représentations utiles pour
    N'IMPORTE quelle tâche de vision. En gelant ces paramètres (requires_grad=False),
    on empêche leur modification pendant l'entraînement, ce qui :
      1. Évite de "désapprendre" des features précieuses avec un petit dataset.
      2. Réduit le nombre de paramètres entraînables → moins d'overfitting.
      3. Accélère l'entraînement (pas de backward sur les couches gelées).
    Seules les nouvelles couches FC sont initialisées aléatoirement et ré-entraînées
    pour spécialiser le réseau sur notre problème précis.
    """

    def __init__(self, num_classes: int, freeze_backbone: bool = True):
        super(TransferLearningModel, self).__init__()

        # Chargement du backbone ResNet18 pré-entraîné sur ImageNet
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        # ── Gel des couches convolutives du backbone ────────────────────────────
        # requires_grad=False : les gradients ne seront PAS calculés pour ces
        # paramètres lors du backward pass → ils ne seront PAS mis à jour par
        # l'optimiseur. C'est l'essence même du Transfer Learning "Feature Extraction".
        if freeze_backbone:
            for param in backbone.parameters():
                param.requires_grad = False
            print("[INFO] Backbone ResNet18 gelé — seul le classifier sera entraîné.")
        else:
            print("[INFO] Backbone ResNet18 dégelé — fine-tuning complet activé.")

        # Extraire toutes les couches sauf la FC originale (fc : 512 → 1000)
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])

        # ── Nouveau classifier adapté au nombre de classes cible ───────────────
        # La couche FC originale (512→1000) est REMPLACÉE par notre architecture
        # personnalisée. C'est ici que le modèle apprend à distinguer NOS classes.
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),          # Dropout : régularisation contre l'overfitting
            nn.Linear(256, num_classes)
            # Pas de Softmax ici : CrossEntropyLoss inclut LogSoftmax en interne
        )

        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(x)   # (B, 512, 1, 1)
        logits   = self.classifier(features)    # (B, num_classes)
        return logits


# ─────────────────────────────────────────────────────────────
# 4. Boucle d'entraînement
# ─────────────────────────────────────────────────────────────
class Trainer:
    """
    Orchestre l'entraînement et la validation du modèle.
    Implémente :
      - L'optimiseur Adam avec weight decay (L2 régularisation)
      - Un scheduler ReduceLROnPlateau (réduit le LR si la val_loss stagne)
      - La sauvegarde du meilleur modèle (early stopping implicite)
      - Le suivi des métriques pour visualisation
    """

    def __init__(self, model: nn.Module, config: dict, device: torch.device):
        self.model   = model.to(device)
        self.config  = config
        self.device  = device

        # Critère de perte : adapté à la classification multi-classes
        self.criterion = nn.CrossEntropyLoss()

        # Adam : combine les avantages de RMSProp et SGD with momentum.
        # weight_decay = régularisation L2 pour pénaliser les grands poids.
        # On passe uniquement les paramètres avec requires_grad=True à l'optimiseur !
        self.optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config["learning_rate"],
            weight_decay=1e-4
        )

        # ReduceLROnPlateau : si la val_loss ne s'améliore pas pendant `patience`
        # époques, le LR est multiplié par `factor`. Cela permet d'affiner
        # la convergence quand on est proche d'un minimum.
        self.scheduler = lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=3,
            verbose=True
        )

        # Historique des métriques
        self.history = {
            "train_loss": [], "val_loss": [],
            "train_acc" : [], "val_acc" : []
        }

        self.best_val_acc  = 0.0
        self.best_model_wts = copy.deepcopy(model.state_dict())

    def _run_epoch(self, loader: DataLoader, phase: str):
        """Effectue une époque d'entraînement ou de validation."""
        is_training = (phase == "train")
        self.model.train() if is_training else self.model.eval()

        running_loss    = 0.0
        running_correct = 0
        total_samples   = 0

        for images, labels in loader:
            images, labels = images.to(self.device), labels.to(self.device)

            # Calcul du gradient uniquement en mode entraînement
            with torch.set_grad_enabled(is_training):
                outputs = self.model(images)
                loss    = self.criterion(outputs, labels)

                if is_training:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

            _, preds       = torch.max(outputs, dim=1)
            running_loss   += loss.item() * images.size(0)
            running_correct+= (preds == labels).sum().item()
            total_samples  += images.size(0)

        epoch_loss = running_loss    / total_samples
        epoch_acc  = running_correct / total_samples
        return epoch_loss, epoch_acc

    def train(self, train_loader: DataLoader, val_loader: DataLoader):
        """Lance la boucle d'entraînement complète."""
        print(f"\n{'─'*60}")
        print(f"  Démarrage de l'entraînement sur : {self.device}")
        print(f"  Epochs : {self.config['num_epochs']}  |  "
              f"Batch size : {self.config['batch_size']}  |  "
              f"LR initial : {self.config['learning_rate']}")
        print(f"{'─'*60}\n")

        for epoch in range(1, self.config["num_epochs"] + 1):
            t0 = time.time()

            train_loss, train_acc = self._run_epoch(train_loader, phase="train")
            val_loss,   val_acc   = self._run_epoch(val_loader,   phase="val")

            # Le scheduler observe la val_loss pour adapter le LR
            self.scheduler.step(val_loss)

            # Sauvegarde du meilleur modèle (critère : meilleure précision de validation)
            if val_acc > self.best_val_acc:
                self.best_val_acc   = val_acc
                self.best_model_wts = copy.deepcopy(self.model.state_dict())
                torch.save(self.best_model_wts, self.config["model_save_path"])
                saved_tag = " ← sauvegardé"
            else:
                saved_tag = ""

            # Enregistrement de l'historique
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_acc"].append(val_acc)

            elapsed = time.time() - t0
            print(
                f"Époque [{epoch:02d}/{self.config['num_epochs']:02d}] "
                f"| Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f} "
                f"| Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f} "
                f"| {elapsed:.1f}s{saved_tag}"
            )

        print(f"\n[INFO] Meilleure précision de validation : {self.best_val_acc:.4f}")
        print(f"[INFO] Modèle sauvegardé dans : {self.config['model_save_path']}")

        # Restauration des poids du meilleur modèle
        self.model.load_state_dict(self.best_model_wts)
        return self.model, self.history


# ─────────────────────────────────────────────────────────────
# 5. Visualisation des résultats
# ─────────────────────────────────────────────────────────────
class ResultVisualizer:
    """
    Génère les graphiques de suivi de l'entraînement :
      - Courbe de Loss (train vs val) pour détecter l'overfitting
      - Courbe d'Accuracy (train vs val)
      - Matrice de confusion pour identifier les classes difficiles
    """

    @staticmethod
    def plot_training_curves(history: dict, save_path: str = "training_curves.png"):
        """
        Affiche et sauvegarde les courbes Loss et Accuracy.

        L'écart entre les courbes train et val indique le niveau d'overfitting :
          - Courbes proches → bonne généralisation
          - Val_loss croissante + train_loss décroissante → sur-apprentissage
        """
        epochs = range(1, len(history["train_loss"]) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("Suivi de l'Entraînement — Transfer Learning ResNet18", fontsize=14, y=1.02)

        # ── Courbe de perte ─────────────────────────────────────────────────────
        axes[0].plot(epochs, history["train_loss"], "b-o", label="Train Loss", markersize=4)
        axes[0].plot(epochs, history["val_loss"],   "r-o", label="Val Loss",   markersize=4)
        axes[0].set_title("Fonction de Perte (Cross-Entropy Loss)")
        axes[0].set_xlabel("Époque")
        axes[0].set_ylabel("Loss")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        # ── Courbe de précision ─────────────────────────────────────────────────
        axes[1].plot(epochs, [a * 100 for a in history["train_acc"]], "b-o", label="Train Acc", markersize=4)
        axes[1].plot(epochs, [a * 100 for a in history["val_acc"]],   "r-o", label="Val Acc",   markersize=4)
        axes[1].set_title("Précision (Accuracy)")
        axes[1].set_xlabel("Époque")
        axes[1].set_ylabel("Accuracy (%)")
        axes[1].set_ylim(0, 105)
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"[INFO] Courbes sauvegardées dans : {save_path}")

    @staticmethod
    def plot_confusion_matrix(model: nn.Module, loader: DataLoader,
                               class_names: list, device: torch.device,
                               save_path: str = "confusion_matrix.png"):
        """
        Calcule et affiche la matrice de confusion sur le jeu de validation.

        La matrice de confusion permet d'identifier les biais du modèle :
        quelles classes sont confondues entre elles ? Cela guide les améliorations
        (plus de données, augmentation spécifique, réglage fin, etc.).
        """
        model.eval()
        all_preds  = []
        all_labels = []

        with torch.no_grad():
            for images, labels in loader:
                images = images.to(device)
                outputs = model(images)
                _, preds = torch.max(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())

        cm = confusion_matrix(all_labels, all_preds)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

        fig, ax = plt.subplots(figsize=(max(8, len(class_names)), max(6, len(class_names))))
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title("Matrice de Confusion — Jeu de Validation")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"[INFO] Matrice de confusion sauvegardée dans : {save_path}")


# ─────────────────────────────────────────────────────────────
# 6. Script de génération d'un dataset synthétique (démo)
# ─────────────────────────────────────────────────────────────
def create_demo_dataset(data_dir: str, classes: list, n_per_class: int = 60):
    """
    Crée un dataset synthétique minimaliste pour tester le pipeline sans
    télécharger un vrai dataset. Chaque image est un carré coloré bruité.

    À REMPLACER par un vrai dataset (ex: CIFAR-10, German Traffic Sign, etc.)
    pour des résultats significatifs.
    """
    from PIL import Image

    print(f"[DEMO] Création du dataset synthétique dans '{data_dir}'…")
    colors = [(220, 60, 60), (60, 160, 220), (60, 200, 100),
              (200, 200, 60), (180, 80, 200), (220, 130, 50)]

    for i, cls in enumerate(classes):
        cls_dir = os.path.join(data_dir, cls)
        os.makedirs(cls_dir, exist_ok=True)
        for j in range(n_per_class):
            r, g, b = colors[i % len(colors)]
            noise   = np.random.randint(-40, 40, (224, 224, 3), dtype=np.int16)
            arr     = np.clip(np.array([r, g, b]) + noise, 0, 255).astype(np.uint8)
            img     = Image.fromarray(arr)
            img.save(os.path.join(cls_dir, f"{cls}_{j:04d}.png"))

    print(f"[DEMO] {len(classes)} classes × {n_per_class} images créées.\n")


# ─────────────────────────────────────────────────────────────
# 7. Point d'entrée principal
# ─────────────────────────────────────────────────────────────
def main():
    # ── Détection automatique du device (GPU si disponible) ────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device sélectionné : {device}")
    if device.type == "cuda":
        print(f"[INFO] GPU : {torch.cuda.get_device_name(0)}")

    # ── Vérification / création du dataset ─────────────────────────────────────
    if not os.path.isdir(CONFIG["data_dir"]) or not os.listdir(CONFIG["data_dir"]):
        # Dataset synthétique de démonstration (panneaux de signalisation simulés)
        demo_classes = ["stop", "priorite", "cedez_passage", "interdiction", "danger", "sens_interdit"]
        create_demo_dataset(CONFIG["data_dir"], demo_classes, n_per_class=80)

    # ── Chargement des données ──────────────────────────────────────────────────
    data_loader          = ImageDatasetLoader(CONFIG)
    train_loader, val_loader = data_loader.load()
    class_names          = data_loader.class_names
    num_classes          = data_loader.num_classes

    # Sauvegarde des noms de classes pour predict.py
    import json
    with open("class_names.json", "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"[INFO] Noms de classes sauvegardés dans class_names.json")

    # ── Instanciation du modèle ─────────────────────────────────────────────────
    model = TransferLearningModel(
        num_classes=num_classes,
        freeze_backbone=CONFIG["freeze_backbone"]
    )

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Paramètres totaux     : {total_params:,}")
    print(f"[INFO] Paramètres entraînables : {trainable_params:,}  "
          f"({100 * trainable_params / total_params:.1f}%)")

    # ── Entraînement ───────────────────────────────────────────────────────────
    trainer            = Trainer(model, CONFIG, device)
    best_model, history = trainer.train(train_loader, val_loader)

    # ── Visualisation ──────────────────────────────────────────────────────────
    visualizer = ResultVisualizer()
    visualizer.plot_training_curves(history)
    visualizer.plot_confusion_matrix(best_model, val_loader, class_names, device)

    print("\n[✓] Entraînement terminé. Utilisez predict.py pour tester le modèle.")


if __name__ == "__main__":
    main()
