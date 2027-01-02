"""Train the cleaned ResNet18 and save the checkpoint that the API needs.

Collects the final training cells of notebook 7 in one place: same data split,
preprocessing, layers, optimizer settings, epochs and checkpoint rule. The
original run had no random seed, so a new run will not match it exactly.

This script was added for publication. It did not produce the reported results.

    python scripts/train_clean_model.py
"""
import argparse
import copy
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[1]

preprocess = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


class XRayDataset(Dataset):
    def __init__(self, root, samples):
        self.root, self.samples = Path(root), samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(self.root / path) as image:
            return preprocess(image.convert("RGB")), label


def run_epoch(model, loader, criterion, optimizer=None):
    # eval() keeps BatchNorm averages fixed. Only fc is switched to train mode.
    model.eval()
    if optimizer:
        model.fc.train()

    loss_sum = correct = count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels in loader:
            labels = labels.float().unsqueeze(1)
            logits = model(images)
            loss = criterion(logits, labels)
            if optimizer:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            correct += ((logits >= 0).float() == labels).sum().item()
            loss_sum += loss.item() * len(images)
            count += len(images)
    return loss_sum / count, correct / count


def fit(model, optimizer, loaders, epochs, title):
    criterion = nn.BCEWithLogitsLoss()
    best_loss, best_state = float("inf"), None
    for epoch in range(1, epochs + 1):
        train = run_epoch(model, loaders["train"], criterion, optimizer)
        val = run_epoch(model, loaders["val"], criterion)
        print(f"{title} {epoch}/{epochs}: train loss {train[0]:.4f} acc {train[1]:.4f}"
              f" | val loss {val[0]:.4f} acc {val[1]:.4f}", flush=True)
        if val[0] < best_loss:
            best_loss, best_state = val[0], copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", default=os.environ.get("LUNGSCAN_DATA_DIR"),
                        help="folder containing train/ and test/ (default: kagglehub)")
    parser.add_argument("--splits", default=ROOT / "results" / "clean_dataset_splits.json")
    parser.add_argument("--output",
                        default=ROOT / "notebooks" / "clean_finetuned_resnet18.pth")
    parser.add_argument("--epochs", type=int, default=5, help="epochs per stage")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true",
                        help="random weights, only for testing that the code runs")
    args = parser.parse_args()

    if Path(args.output).exists():
        raise SystemExit(f"{args.output} already exists. Choose another --output.")

    data_dir = args.data_dir
    if not data_dir:
        import kagglehub
        data_dir = Path(kagglehub.dataset_download(
            "paultimothymooney/chest-xray-pneumonia")) / "chest_xray"

    torch.manual_seed(args.seed)
    splits = json.loads(Path(args.splits).read_text())
    loaders = {
        name: DataLoader(XRayDataset(data_dir, splits[name]), batch_size=32,
                         shuffle=(name == "train"))
        for name in ("train", "val")
    }

    # Stage 1: train only the new final layer.
    model = resnet18(weights=None if args.no_pretrained else ResNet18_Weights.DEFAULT)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(512, 1)
    fit(model, torch.optim.Adam(model.fc.parameters(), lr=1e-3),
        loaders, args.epochs, "Frozen")

    # Stage 2: also fine-tune the last residual block.
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    fit(model, torch.optim.Adam([
        {"params": model.layer4.parameters(), "lr": 1e-5},
        {"params": model.fc.parameters(), "lr": 1e-4}
    ]), loaders, args.epochs, "Fine-tuned")

    torch.save(model.state_dict(), args.output)
    print("Saved", args.output)


if __name__ == "__main__":
    main()
