
import torch
import argparse
from models.unet_liver import get_liver_model
from models.unet_tumor import get_tumor_model

def export_onnx(args):
    device = torch.device("cpu") # ONNX often exported on CPU
    if args.task == "liver":
        model = get_liver_model()
    else:
        model = get_tumor_model()
        
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    
    dummy_input = torch.randn(1, 1, 96, 96, 96)
    
    torch.onnx.export(
        model,
        dummy_input,
        args.output_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}}
    )
    print(f"Model exported to {args.output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, default="model.onnx")
    parser.add_argument("--task", type=str, default="liver")
    args = parser.parse_args()
    export_onnx(args)
