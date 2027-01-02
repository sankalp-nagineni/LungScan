"""Local LungScan demo API. Educational research only, not for diagnosis.

It scores only the predefined dataset samples listed in demo_samples.json.
There is deliberately no image upload.
"""
import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from PIL import Image

from inference import THRESHOLD, predict_image

app = FastAPI(title="LungScan educational research API")

with open(Path(__file__).parent / "demo_samples.json") as file:
    demo_samples = json.load(file)


def dataset_root():
    """Folder that contains train/ and test/."""
    configured = os.environ.get("LUNGSCAN_DATA_DIR")

    if configured:
        return Path(configured).expanduser()

    import kagglehub

    return Path(
        kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
    ) / "chest_xray"


@app.get("/")
def home():
    return {
        "message": "LungScan educational research API",
        "status": "running"
    }


# Recorded once for the original checkpoint in notebook 7. These numbers are not
# measured by the API and may not describe a checkpoint you train yourself.
HISTORICAL_RESULTS = {
    "note": (
        "Historical results of the original LungScan checkpoint from notebook 7. "
        "They are not measured from the loaded checkpoint, and a newly trained "
        "checkpoint may perform differently."
    ),
    "validation_accuracy": 0.9871,
    "test_accuracy": 0.8029,
    "test_specificity": 0.4744,
    "test_roc_auc": 0.9601
}


@app.get("/model-info")
def model_info():
    return {
        "architecture": "ResNet18",
        "threshold": THRESHOLD,
        "historical_results": HISTORICAL_RESULTS,
        "calibration_assessed": False,
        "intended_use": "Educational research only",
        "clinically_validated": False
    }


@app.get("/demo/{sample_id}")
def demo_prediction(sample_id: int):

    if not 0 <= sample_id < len(demo_samples):
        raise HTTPException(
            status_code=404,
            detail="Sample not found"
        )

    sample = demo_samples[sample_id]
    image_path = dataset_root() / sample["path"]

    if not image_path.is_file():
        raise HTTPException(
            status_code=503,
            detail="Dataset image not found. See the README for setup."
        )

    try:
        with Image.open(image_path) as image:
            score, prediction = predict_image(image)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error))

    return {
        "sample_id": sample_id,
        "actual_label": sample["label"],
        "model_score": score,
        "predicted_class": prediction,
        "intended_use": "Educational demonstration only"
    }
