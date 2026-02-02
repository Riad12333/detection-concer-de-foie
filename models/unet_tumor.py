
from monai.networks.nets import UNet

def get_tumor_model():
    """
    Retourne le modèle pour la segmentation des tumeurs.
    Utilise une architecture UNet 3D plus profonde ou résiduelle pour capturer les petits détails.
    """
    model = UNet(
        spatial_dims=3,
        in_channels=1, 
        out_channels=2, # Background, Tumor
        channels=(32, 64, 128, 256, 512), # Capacité accrue
        strides=(2, 2, 2, 2),
        num_res_units=4, # Plus de blocs résiduels
        norm="instance", # Instance norm souvent meilleure pour les petits batchs
        dropout=0.2
    )
    return model
