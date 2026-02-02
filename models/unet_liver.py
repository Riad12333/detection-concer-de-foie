
from monai.networks.nets import UNet, BasicUNet

def get_liver_model():
    """
    Retourne le modèle pour la segmentation du foie.
    Utilise une architecture UNet 3D standard performante.
    """
    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2, # Background, Liver (binaire)
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
        norm="batch",
    )
    return model
