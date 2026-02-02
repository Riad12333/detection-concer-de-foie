# Détection et Segmentation Cancer du Foie (LiTS)

## 📌 Présentation
Ce projet est un outil **éducatif et d'aide à la recherche** pour la détection et la segmentation automatique du foie et des tumeurs hépatiques à partir de scans CT 3D. Il utilise le dataset **LiTS (Liver Tumor Segmentation Challenge)** et des architectures Deep Learning de pointe (MONAI, UNet).

⚠️ **AVERTISSEMENT :** Ce logiciel est un outil de recherche uniquement. Il ne remplace **PAS** un diagnostic médical professionnel. Consultez un médecin pour tout avis médical.

## 🧠 Objectifs
- **Segmentation du Foie** : Dice score visé > 0.96 (SOTA).
- **Segmentation des Tumeurs** : Dice score visé ~0.71 (SOTA).
- **Visualisation** : Interface 3D interactive pour explorer les résultats.

## 🛠️ Architecture Technique
- **Frameworks** : PyTorch 2.1+, MONAI 1.3+
- **Données** : LiTS (201 CT Scans 3D)
- **Modèles** : 
  - `unet_liver` : Segmentation du volume hépatique global.
  - `unet_tumor` : Segmentation des lésions tumorales dans le ROI foie (approche en cascade).
- **Interface** : Gradio (visualisation 3D).

## 📂 Structure du Projet
```
.
├── data/               # Gestion des données et pré-traitement
│   └── dataset.py      # Loader et transformations MONAI
├── models/             # Architectures des réseaux de neurones
│   ├── unet_liver.py   # Modèle segmentation foie
│   └── unet_tumor.py   # Modèle segmentation tumeur
├── train.py            # Script d'entraînement
├── predict.py          # Inférence et génération de masques
├── eval.py             # Évaluation des métriques (Dice, Hausdorff)
├── app.py              # Application de démo Gradio
└── Liver_Tumor_Segmentation.ipynb # Notebook Colab complet
```

## 🚀 Démarrage Rapide (Colab)
1. Ouvrir le notebook `Liver_Tumor_Segmentation.ipynb` dans Google Colab.
2. Activer le GPU (Runtime > Change runtime type > T4 GPU).
3. Exécuter toutes les cellules pour télécharger les données, entraîner (ou charger les poids) et lancer l'interface de démo.

## 📦 Installation Locale
```bash
pip install -r requirements.txt
```

## 📊 Performances Attendues
| Tâche | Modèle | Dice Score (Est.) |
|-------|--------|-------------------|
| Segmentation Foie | UNet 3D | 0.96 - 0.98 |
| Segmentation Tumeur | UNet 3D (Cascade) | 0.70 - 0.75 |

## ⚖️ Limitations
- Sensible aux variations de contraste des scanners.
- Difficulté potentielle sur les très petites tumeurs (bruit).
- Requiert des ressources GPU importantes pour l'entraînement 3D complet.
