
import gradio as gr
import nibabel as nib
import numpy as np
import torch
import monai.transforms as T
from monai.inferers import sliding_window_inference
from models.unet_liver import get_liver_model
from skimage import measure
import plotly.graph_objects as go

# --- Setup Model ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = get_liver_model().to(device)
# model.load_state_dict(torch.load("path/to/model.pth")) # Uncomment when trained
model.eval()

def visu_3d(mask):
    """
    Génère une figure Plotly 3D (Isosurface) à partir du masque binaire.
    """
    try:
        verts, faces, _, _ = measure.marching_cubes(mask, 0.5)
        fig = go.Figure(data=[go.Mesh3d(
            x=verts[:, 0],
            y=verts[:, 1],
            z=verts[:, 2],
            i=faces[:, 0],
            j=faces[:, 1],
            k=faces[:, 2],
            opacity=0.5,
            color='red'
        )])
        fig.update_layout(title="Visualisation 3D Tumeur/Foie")
        return fig
    except Exception as e:
        print(f"Erreur visu 3D: {e}")
        return None

def predict(file_obj):
    # Load NIfTI
    nifti_img = nib.load(file_obj.name)
    data = nifti_img.get_fdata()
    
    # Preprocess
    # Pour la démo, on fait simple sans tout le pipeline Transforms complexe sur fichier
    # On assume que l'input est déjà +/- correct ou on applique le minimum
    tensor_img = torch.Tensor(data).unsqueeze(0).unsqueeze(0) # (1, 1, H, W, D)
    
    # Inference
    with torch.no_grad():
        # Resize pour vitesse démo si trop gros
        if tensor_img.shape[2] > 128:
            resizer = T.Resize((128, 128, 128))
            tensor_img = resizer(tensor_img)
            
        tensor_img = tensor_img.to(device)
        output = model(tensor_img)
        pred_mask = (output.sigmoid() > 0.5).float().cpu().numpy()[0, 1] # Canal 1 = Liver/Tumor
        
    return visu_3d(pred_mask)

app = gr.Interface(
    fn=predict,
    inputs="file",
    outputs=gr.Plot(label="3D Visualization"),
    title="Détection Cancer Foie (LiTS Demo)",
    description="Uploader un fichier NIfTI (.nii) pour visualiser la segmentation.",
    allow_flagging="never"
)

if __name__ == "__main__":
    app.launch()
