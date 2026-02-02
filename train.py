
import os
import torch
import torch.nn.parallel
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from monai.losses import DiceCELoss, FocalLoss
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference
from monai.utils import set_determinism
from tqdm import tqdm
import argparse

from data.dataset import get_loader
from models.unet_liver import get_liver_model
from models.unet_tumor import get_tumor_model

def train(args):
    set_determinism(seed=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data Loader
    train_loader, val_loader = get_loader(args.data_dir, batch_size=args.batch_size, task=args.task)

    # Model
    if args.task == "liver":
        model = get_liver_model().to(device)
    elif args.task == "tumor":
        model = get_tumor_model().to(device)
    else:
        raise ValueError("Task must be 'liver' or 'tumor'")

    # Loss and Optimizer
    loss_function = DiceCELoss(to_onehot_y=True, softmax=True)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler()

    # Metric
    dice_metric = DiceMetric(include_background=False, reduction="mean")

    best_metric = -1
    best_metric_epoch = -1
    
    # Checkpoints
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(args.epochs):
        print(f"-" * 10)
        print(f"Epoch {epoch + 1}/{args.epochs}")
        model.train()
        epoch_loss = 0
        step = 0
        
        for batch_data in tqdm(train_loader):
            step += 1
            inputs, labels = batch_data["image"].to(device), batch_data["label"].to(device)
            
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                loss = loss_function(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            epoch_loss += loss.item()
        
        scheduler.step()
        epoch_loss /= step
        print(f"Epoch {epoch + 1} average loss: {epoch_loss:.4f}")

        # Validation
        if (epoch + 1) % args.val_interval == 0:
            model.eval()
            with torch.no_grad():
                for val_data in val_loader:
                    val_inputs, val_labels = val_data["image"].to(device), val_data["label"].to(device)
                    roi_size = (96, 96, 96)
                    sw_batch_size = 4
                    val_outputs = sliding_window_inference(
                        val_inputs, roi_size, sw_batch_size, model
                    )
                    dice_metric(y_pred=val_outputs, y=val_labels)
                
                metric = dice_metric.aggregate().item()
                dice_metric.reset()

                if metric > best_metric:
                    best_metric = metric
                    best_metric_epoch = epoch + 1
                    torch.save(model.state_dict(), os.path.join(args.save_dir, f"best_metric_model_{args.task}.pth"))
                    print(f"Saved new best metric model: {metric:.4f}")
                
                print(f"Current epoch: {epoch + 1} current mean dice: {metric:.4f}")
                print(f"Best mean dice: {best_metric:.4f} at epoch: {best_metric_epoch}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LiTS Segmentation Training")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to data directory")
    parser.add_argument("--task", type=str, choices=["liver", "tumor"], default="liver", help="Task to train")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val_interval", type=int, default=1)
    parser.add_argument("--save_dir", type=str, default="./results")
    
    args = parser.parse_args()
    train(args)
