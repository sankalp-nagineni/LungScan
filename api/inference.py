"""Standalone inference for the cleaned, fine-tuned LungScan ResNet18.

Educational research only. Not for diagnosis or any clinical use.

The model, preprocessing and 0.5 threshold match the original version used in
notebook 7. Added for publication: a configurable checkpoint path, loading the
model on first use, and a clear error when the checkpoint is missing.
"""
import os
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet18

THRESHOLD = 0.5

# Notebook 7 and scripts/train_clean_model.py both save the checkpoint here.
DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[1] / "notebooks" / "clean_finetuned_resnet18.pth"
)

preprocess = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def checkpoint_path():
    return Path(os.environ.get("LUNGSCAN_CHECKPOINT", DEFAULT_CHECKPOINT)).expanduser()


@lru_cache(maxsize=1)
def load_model():
    path = checkpoint_path()

    if not path.is_file():
        raise FileNotFoundError(
            "Model checkpoint not found. Create it with scripts/train_clean_model.py "
            "or notebook 7, or set LUNGSCAN_CHECKPOINT to its location."
        )

    model = resnet18(weights=None)
    model.fc = nn.Linear(512, 1)
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)
    )
    model.eval()
    return model


def predict_image(image):
    """Return (model score, predicted class) for one PIL image."""
    image_tensor = preprocess(image).unsqueeze(0)

    with torch.no_grad():
        logit = load_model()(image_tensor)
        score = torch.sigmoid(logit).item()

    return score, int(score >= THRESHOLD)
