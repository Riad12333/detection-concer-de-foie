
import torch
import monai.transforms as T
from monai.inferers import sliding_window_inference
from monai.data import decollate_batch
from models.unet_liver import get_liver_model
from models.unet_tumor import get_tumor_model

class Predictor:
    def __init__(self, model_path, task="liver", device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.task = task
        
        if task == "liver":
            self.model = get_liver_model().to(self.device)
        elif task == "tumor":
            self.model = get_tumor_model().to(self.device)
        
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        
        self.transforms = T.Compose([
            T.LoadImaged(keys=["image"]),
            T.EnsureChanneld(keys=["image"]),
            T.Orientationd(keys=["image"], axcodes="RAS"),
            T.Spacingd(keys=["image"], pixdim=(1.5, 1.5, 2.0), mode=("bilinear")),
            T.ScaleIntensityRanged(keys=["image"], a_min=-175, a_max=250, b_min=0.0, b_max=1.0, clip=True),
        ])
        
        self.post_trans = T.Compose([
            T.Activations(sigmoid=True),
            T.AsDiscrete(threshold=0.5)
        ])

    def predict(self, image_path):
        data = {"image": image_path}
        data = self.transforms(data)
        inputs = data["image"].unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = sliding_window_inference(
                inputs, roi_size=(96, 96, 96), sw_batch_size=4, predictor=self.model, overlap=0.25
            )
            
        outputs = [self.post_trans(i) for i in decollate_batch(outputs)]
        return outputs[0]

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--task", type=str, default="liver")
    args = parser.parse_args()
    
    predictor = Predictor(args.model, args.task)
    mask = predictor.predict(args.image)
    print(f"Prediction shape: {mask.shape}")
