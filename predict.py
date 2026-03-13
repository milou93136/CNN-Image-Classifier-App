"""
predict.py — Inférence sur une image locale avec le modèle entraîné
Auteur  : Étudiant Ingénieur 4A — Projet Portfolio IA
Framework : PyTorch

Usage :
    python predict.py --image chemin/vers/image.jpg
    python predict.py --image chemin/vers/image.jpg --model best_model.pth --top_k 3
    python predict.py --demo   (génère et classifie une image synthétique de test)
"""

import os
import json
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches


# ─────────────────────────────────────────────────────────────
# Reconstruction de l'architecture du modèle
# ─────────────────────────────────────────────────────────────
class TransferLearningModel(nn.Module):
    """
    Reconstruction fidèle du modèle pour le chargement des poids sauvegardés.
    L'architecture DOIT être identique à celle utilisée pendant l'entraînement.
    """

    def __init__(self, num_classes: int):
        super(TransferLearningModel, self).__init__()
        backbone = models.resnet18(weights=None)  # Poids chargés depuis le fichier .pth

        # Même architecture que dans train_cnn.py
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(x)
        logits   = self.classifier(features)
        return logits


# ─────────────────────────────────────────────────────────────
# Classe principale de prédiction
# ─────────────────────────────────────────────────────────────
class ImagePredictor:
    """
    Charge un modèle entraîné et effectue l'inférence sur une image PIL ou
    un chemin de fichier. Retourne les top-K classes avec leur probabilité.

    Workflow de l'inférence :
        Image PIL → Preprocessing → Tensor → Modèle → Softmax → Top-K résultats
    """

    # Pipeline de preprocessing IDENTIQUE aux val_transforms de train_cnn.py
    # La normalisation ImageNet est obligatoire : le modèle a appris avec ces
    # valeurs, utiliser d'autres valeurs fausserait complètement les features.
    INFERENCE_TRANSFORMS = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225]
        )
    ])

    def __init__(self, model_path: str, class_names_path: str = "class_names.json"):
        # ── Chargement des noms de classes ────────────────────────────────────
        if not os.path.isfile(class_names_path):
            raise FileNotFoundError(
                f"Fichier '{class_names_path}' introuvable. "
                "Lancez d'abord train_cnn.py pour générer ce fichier."
            )
        with open(class_names_path, "r") as f:
            self.class_names = json.load(f)

        self.num_classes = len(self.class_names)
        self.device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ── Chargement du modèle ──────────────────────────────────────────────
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Modèle '{model_path}' introuvable. "
                "Lancez d'abord train_cnn.py pour entraîner et sauvegarder le modèle."
            )

        self.model = TransferLearningModel(num_classes=self.num_classes)
        # map_location assure la compatibilité CPU/GPU
        state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()  # Mode évaluation : désactive Dropout et BatchNorm en mode train

        print(f"[INFO] Modèle chargé depuis : {model_path}")
        print(f"[INFO] Classes : {self.class_names}")
        print(f"[INFO] Device  : {self.device}")

    def predict(self, image_input, top_k: int = 3) -> list[dict]:
        """
        Prédit la classe d'une image.

        Args:
            image_input : chemin (str) ou objet PIL.Image
            top_k       : nombre de prédictions à retourner

        Returns:
            Liste de dicts [{"class": str, "probability": float, "rank": int}, ...]
            triée par probabilité décroissante.
        """
        # Chargement de l'image
        if isinstance(image_input, str):
            if not os.path.isfile(image_input):
                raise FileNotFoundError(f"Image introuvable : {image_input}")
            image = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, Image.Image):
            image = image_input.convert("RGB")
        else:
            raise TypeError("image_input doit être un chemin (str) ou un objet PIL.Image")

        # Preprocessing : image → tensor normalisé
        tensor = self.INFERENCE_TRANSFORMS(image)     # (C, H, W)
        tensor = tensor.unsqueeze(0).to(self.device)  # (1, C, H, W) — ajout de la dimension batch

        # Inférence sans calcul de gradient (économie mémoire/calcul)
        with torch.no_grad():
            logits      = self.model(tensor)           # (1, num_classes)
            probabilities = F.softmax(logits, dim=1)   # Conversion en probabilités [0, 1]

        probs_np = probabilities.squeeze(0).cpu().numpy()
        top_k    = min(top_k, self.num_classes)

        # Tri décroissant des indices par probabilité
        top_indices = np.argsort(probs_np)[::-1][:top_k]

        results = [
            {
                "rank"       : rank + 1,
                "class"      : self.class_names[idx],
                "probability": float(probs_np[idx]),
                "confidence" : f"{probs_np[idx] * 100:.2f}%"
            }
            for rank, idx in enumerate(top_indices)
        ]

        return results, image

    def predict_and_display(self, image_input, top_k: int = 3,
                             save_path: str = None):
        """Prédit et affiche un résumé visuel avec l'image et les probabilités."""
        results, image = self.predict(image_input, top_k=top_k)

        # ── Affichage console ─────────────────────────────────────────────────
        print("\n" + "─" * 50)
        print("  RÉSULTATS DE CLASSIFICATION")
        print("─" * 50)
        for r in results:
            bar_len = int(r["probability"] * 30)
            bar     = "█" * bar_len + "░" * (30 - bar_len)
            marker  = " ←  MEILLEURE PRÉDICTION" if r["rank"] == 1 else ""
            print(f"  #{r['rank']}  {r['class']:<20} {bar}  {r['confidence']}{marker}")
        print("─" * 50 + "\n")

        # ── Visualisation matplotlib ──────────────────────────────────────────
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("Résultat de Classification — ResNet18 Transfer Learning", fontsize=13)

        # Image originale
        axes[0].imshow(image)
        axes[0].set_title(f"Image analysée\nPrédiction : {results[0]['class'].upper()}", fontsize=11)
        axes[0].axis("off")

        # Ajout d'un cadre coloré selon la confiance
        confidence = results[0]["probability"]
        edge_color = "green" if confidence > 0.7 else "orange" if confidence > 0.4 else "red"
        rect = patches.Rectangle(
            (0, 0), image.width - 1, image.height - 1,
            linewidth=4, edgecolor=edge_color, facecolor="none"
        )
        axes[0].add_patch(rect)

        # Histogramme des probabilités top-K
        classes = [r["class"] for r in results]
        probs   = [r["probability"] * 100 for r in results]
        colors  = ["#2ecc71" if i == 0 else "#3498db" for i in range(len(results))]

        bars = axes[1].barh(classes[::-1], probs[::-1], color=colors[::-1], edgecolor="white")
        axes[1].set_xlabel("Probabilité (%)")
        axes[1].set_title(f"Top-{top_k} prédictions")
        axes[1].set_xlim(0, 110)
        axes[1].grid(axis="x", alpha=0.3)

        # Étiquettes de valeur sur les barres
        for bar, prob in zip(bars, probs[::-1]):
            axes[1].text(
                bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{prob:.1f}%", va="center", fontsize=10, fontweight="bold"
            )

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[INFO] Résultat sauvegardé dans : {save_path}")

        plt.show()
        return results


# ─────────────────────────────────────────────────────────────
# Génération d'image synthétique de test
# ─────────────────────────────────────────────────────────────
def generate_demo_image(class_names: list, save_path: str = "demo_test_image.png"):
    """
    Crée une image synthétique correspondant à la première classe du modèle
    pour démontrer le pipeline de prédiction sans image réelle.
    """
    colors = {
        "stop"           : (220,  60,  60),
        "priorite"       : ( 60, 160, 220),
        "cedez_passage"  : ( 60, 200, 100),
        "interdiction"   : (200, 200,  60),
        "danger"         : (180,  80, 200),
        "sens_interdit"  : (220, 130,  50),
    }
    target_class = class_names[0]
    r, g, b      = colors.get(target_class, (128, 128, 128))

    noise = np.random.randint(-30, 30, (224, 224, 3), dtype=np.int16)
    arr   = np.clip(np.array([r, g, b]) + noise, 0, 255).astype(np.uint8)
    img   = Image.fromarray(arr)
    img.save(save_path)

    print(f"[DEMO] Image de test générée pour la classe '{target_class}' → {save_path}")
    return save_path, target_class


# ─────────────────────────────────────────────────────────────
# Point d'entrée
# ─────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Classifieur d'images par Transfer Learning — Inférence",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples :
  python predict.py --image photo.jpg
  python predict.py --image panneau.png --top_k 5
  python predict.py --demo
        """
    )
    parser.add_argument(
        "--image", type=str, default=None,
        help="Chemin vers l'image à classifier (JPG, PNG, BMP…)"
    )
    parser.add_argument(
        "--model", type=str, default="best_model.pth",
        help="Chemin vers le fichier de poids du modèle (défaut: best_model.pth)"
    )
    parser.add_argument(
        "--classes", type=str, default="class_names.json",
        help="Chemin vers le fichier JSON des noms de classes (défaut: class_names.json)"
    )
    parser.add_argument(
        "--top_k", type=int, default=3,
        help="Nombre de prédictions à afficher (défaut: 3)"
    )
    parser.add_argument(
        "--save", type=str, default=None,
        help="Sauvegarder le graphe de résultats dans ce fichier"
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Mode démo : génère une image synthétique et teste le modèle"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Chargement du prédicteur
    predictor = ImagePredictor(
        model_path=args.model,
        class_names_path=args.classes
    )

    if args.demo:
        # Mode démo : génère une image test synthétique
        image_path, expected_class = generate_demo_image(
            predictor.class_names,
            save_path="demo_test_image.png"
        )
        print(f"[DEMO] Classe attendue : {expected_class}")
        predictor.predict_and_display(
            image_path,
            top_k=args.top_k,
            save_path=args.save or "demo_result.png"
        )

    elif args.image:
        # Mode normal : classification d'une vraie image
        predictor.predict_and_display(
            args.image,
            top_k=args.top_k,
            save_path=args.save
        )

    else:
        print("[ERREUR] Spécifiez une image avec --image <chemin> ou utilisez --demo")
        print("         Exemple : python predict.py --image mon_image.jpg")
        print("         Exemple : python predict.py --demo")


if __name__ == "__main__":
    main()
