
import os
import glob
import torch
from monai.transforms import (
    Compose,
    LoadImaged,
    MapTransform,
    Orientationd,
    Spacingd,
    SpatialPadd,
    ScaleIntensityRanged,
    CropForegroundd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    RandScaleIntensityd,
    RandShiftIntensityd
)
from monai.data import CacheDataset, DataLoader, Dataset

class EnsureChanneld(MapTransform):
    """
    Custom implementation to avoid ImportError with different MONAI versions.
    Ensures that the data has a channel dimension (C, H, W, D).
    """
    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            if key in d:
                # Si 3D (H, W, D), on ajoute la dimension channel -> (1, H, W, D)
                if len(d[key].shape) == 3:
                     # Supporte Tensor et MetaTensor
                     d[key] = d[key][None, ...]
        return d

def get_transforms(mode="train", task="liver"):
    """
    Retourne les transformations MONAI.
    Pour la tâche 'liver', on fusionne labels 1 et 2 -> 1 (Foie global).
    Pour la tâche 'tumor', on garde 2 -> 1 (Tumeur seulement) ou multilabel.
    Ici correction simple : on mappe tout ce qui est > 0 à 1 pour binaire.
    """
    
    # Transform spécifique pour corriger les labels (0=fond, 1=foie, 2=tumeur)
    # Si task='liver', on veut 1+2 -> 1
    # Si task='tumor', on voudrait peut-être juste 2->1 (et ignorer foie sain)
    # Pour l'instant on fixe le crash CUDA 'index out of bounds' en forçant le binaire 0/1.
    class MapToBinary(MapTransform):
        def __call__(self, data):
            d = dict(data)
            # Clip label to 0/1
            if "label" in d:
                if task == "liver":
                    d["label"] = (d["label"] > 0).float()
                elif task == "tumor":
                    # Pour tumeur, on veut que la tumeur (2) devienne 1, le reste 0
                    d["label"] = (d["label"] == 2).float()
            return d

    train_transforms = [
        LoadImaged(keys=["image", "label"]),
        EnsureChanneld(keys=["image", "label"]),
        MapToBinary(keys=["label"]), # <--- AJOUT CRUCIAL
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=(1.5, 1.5, 2.0), mode=("bilinear", "nearest")),
        ScaleIntensityRanged(
            keys=["image"], a_min=-175, a_max=250,
            b_min=0.0, b_max=1.0, clip=True,
        ),
        CropForegroundd(keys=["image", "label"], source_key="image"),
        # On s'assure que l'image fait au moins 96x96x96 avant de cropper
        SpatialPadd(keys=["image", "label"], spatial_size=(96, 96, 96)), 
        # Augmentation pour le training
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=(96, 96, 96),
            pos=1,
            neg=1,
            num_samples=4,
            image_key="image",
            image_threshold=0,
        ),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),
        RandScaleIntensityd(keys="image", factors=0.1, prob=0.5),
        RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
    ]

    val_transforms = [
        LoadImaged(keys=["image", "label"]),
        EnsureChanneld(keys=["image", "label"]),
        MapToBinary(keys=["label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=(1.5, 1.5, 2.0), mode=("bilinear", "nearest")),
        ScaleIntensityRanged(
            keys=["image"], a_min=-175, a_max=250,
            b_min=0.0, b_max=1.0, clip=True,
        ),
        CropForegroundd(keys=["image", "label"], source_key="image"),
    ]

    if mode == "train":
        return Compose(train_transforms)
    else:
        return Compose(val_transforms)

def get_loader(data_dir, batch_size=2, train_split=0.8, task="liver"):
    """
    Prépare et retourne les DataLoaders pour l'entraînement et la validation.
    Suppute une structure data_dir/volume-*.nii et data_dir/segmentation-*.nii
    Ou une structure organisée. Ici on assume une liste de fichiers correspondants.
    """
    images = sorted(glob.glob(os.path.join(data_dir, "volume-*.nii*")))
    labels = sorted(glob.glob(os.path.join(data_dir, "segmentation-*.nii*")))
    
    data_dicts = [
        {"image": image_name, "label": label_name}
        for image_name, label_name in zip(images, labels)
    ]
    
    # Simple split
    train_size = int(len(data_dicts) * train_split)
    train_files, val_files = data_dicts[:train_size], data_dicts[train_size:]
    
    # Utilisation de Dataset standard au lieu de CacheDataset pour éviter la saturation RAM (OOM)
    # C'est un peu plus lent à chaque epoch mais ça ne crashera pas sur Colab gratuit.
    train_ds = Dataset(
        data=train_files, 
        transform=get_transforms("train", task=task),
    )
    # num_workers=0 : le chargement se fait dans le processus principal. 
    # C'est moins rapide mais ça économise ENORMEMENT de RAM et évite le Kill.
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    
    val_ds = Dataset(
        data=val_files, 
        transform=get_transforms("val", task=task), 
    )
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=0)
    
    return train_loader, val_loader
