
import torch
from monai.metrics import DiceMetric, HausdorffDistanceMetric
from monai.utils import set_determinism
from monai.inferers import sliding_window_inference
from data.dataset import get_loader
from models.unet_liver import get_liver_model
from tqdm import tqdm
import argparse
import os

def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val_loader = get_loader(args.data_dir, batch_size=1, train_split=0.9)
    
    if args.task == "liver":
        model = get_liver_model().to(device)
    else:
        # Placeholder for tumor model loading
        from models.unet_tumor import get_tumor_model
        model = get_tumor_model().to(device)

    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    
    dice_metric = DiceMetric(include_background=False, reduction="mean")
    hd95_metric = HausdorffDistanceMetric(include_background=False, percentile=95, reduction="mean")
    
    with torch.no_grad():
        for val_data in tqdm(val_loader):
            val_inputs, val_labels = val_data["image"].to(device), val_data["label"].to(device)
            val_outputs = sliding_window_inference(val_inputs, (96, 96, 96), 4, model)
            val_outputs = (val_outputs.sigmoid() > 0.5).float()
            
            dice_metric(y_pred=val_outputs, y=val_labels)
            hd95_metric(y_pred=val_outputs, y=val_labels)
            
        print(f"Mean Dice: {dice_metric.aggregate().item():.4f}")
        print(f"Mean HD95: {hd95_metric.aggregate().item():.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--task", type=str, default="liver")
    args = parser.parse_args()
    evaluate(args)
