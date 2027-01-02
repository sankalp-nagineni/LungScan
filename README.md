# LungScan

**A chest X-ray classifier that scored 98.71% in validation and 80.29% on the test set, and what I learned from the gap.**

I built LungScan to learn deep learning from the ground up, from a single neuron in NumPy to a fine-tuned ResNet18. It labels pediatric chest X-rays as normal or pneumonia. Along the way it became a project about whether a good score can be trusted.

> **Educational research only.** LungScan has not been clinically validated and must not be used for diagnosis.

## Main result

I chose the final model by its validation loss, then scored it once on 624 held-out test images at a fixed threshold of 0.5.

| Metric | Test result |
|---|---:|
| Accuracy | 80.29% |
| Recall (pneumonia found) | 100% |
| Specificity (normal images cleared) | 47.44% |
| Precision | 76.02% |
| F1 score | 86.38% |
| Balanced accuracy | 73.72% |
| ROC-AUC | 0.9601 |

![Test confusion matrix](results/test_confusion_matrix.png)

The model found all 390 pneumonia images but also flagged 123 of the 234 normal ones. Test accuracy was about 18.4 percentage points below validation accuracy.

The high ROC-AUC shows that pneumonia images usually scored higher than normal ones. At 0.5, though, more than half of the normal images landed on the wrong side of the line. So the ranking mostly held up on the test set, and the threshold didn't.

I don't know why. Possible reasons include differences between the dataset's training and test folders, shortcuts in the images, and a threshold that doesn't carry over. The [report](docs/REPORT.md#6-final-test-evaluation) covers each one.

## Validation results

![Validation accuracy by model](results/validation_accuracy.png)

| Model | Split | Trainable parameters | Validation accuracy |
|---|---|---:|---:|
| Custom CNN | Original | 31,745 | 90.34% |
| Frozen ResNet18 | Original | 513 | 95.55% |
| Fully connected baseline | Original | 6,422,785 | 95.87% |
| Fine-tuned ResNet18, initial run | Original | 8,394,241 | 97.72% |
| Fine-tuned ResNet18, checkpointed run | Original | 8,394,241 | 98.05% |
| Frozen ResNet18 | Cleaned | 513 | 96.78% |
| **Fine-tuned ResNet18 (final model)** | Cleaned | 8,394,241 | **98.71%** |

These aren't controlled comparisons. The two splits contain different images, and the models differ in size, training length and settings. Each model was trained once per setup.

## Checking for data leakage

My first split grouped images by an ID taken from the filename. Later I noticed that `IM-0115` and `NORMAL2-IM-0115` counted as different groups, even though they might be the same person. A stricter rule that treats them as one group found overlaps:

| Comparison | Suspected shared groups |
|---|---:|
| Training and validation | 75 |
| Training and test | 77 |
| Validation and test | 17 |

I kept the test set unchanged, removed 94 images whose groups also appeared in it, and made a new stratified group split.

| Split | Original | Cleaned |
|---|---:|---:|
| Training | 3,838 | 3,732 |
| Validation | 921 | 933 |
| Test | 624 | 624 |

No group from the stricter rule is now shared between splits. **This doesn't prove that leakage happened, or that it's gone.** The groups are guesses from filenames, and I couldn't verify patient identities.

## What's in the repository

| Path | Contents |
|---|---|
| [`notebooks/`](notebooks) | Seven notebooks with the original code and outputs |
| [`docs/REPORT.md`](docs/REPORT.md) | Full methods, experiments and findings |
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | Intended use, performance and limits |
| [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | What can and can't be reproduced |
| [`results/`](results) | Splits, training history, test results and figures |
| [`scripts/`](scripts) | Rebuild the split, train the final model, redraw figures |
| [`api/`](api) | Standalone inference and a local FastAPI demo |
| [`tests/`](tests) | Checks for the split, inference code and API |

## Set up

Use Python 3.11 or newer. X-rays and model weights aren't stored here.

```bash
git clone https://github.com/sankalp-nagineni/LungScan.git
cd LungScan
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Recreate the model checkpoint

```bash
python scripts/train_clean_model.py
```

This downloads the dataset with `kagglehub`, trains the final model with notebook 7's settings, and saves `notebooks/clean_finetuned_resnet18.pth`. It runs on the CPU and can take a while. The original run had no random seed, so your scores will differ from mine.

### Run the local demo API

The API has its own dependencies, so use a separate environment.

```bash
python -m venv .venv-api && source .venv-api/bin/activate
pip install -r api/requirements.txt
cd api && uvicorn app:app
```

Then open <http://127.0.0.1:8000/docs>.

| Route | Returns |
|---|---|
| `GET /` | Status |
| `GET /model-info` | Model details and the historical results of my original checkpoint |
| `GET /demo/{sample_id}` | The score for one of five dataset images, numbered 0 to 4 |

The five samples are all normal images from the cleaned validation set. They show that the API works, not how accurate it is. There is no image upload, and it runs only on your own computer.

The accuracy figures in `/model-info` are fixed numbers recorded for my original checkpoint. The API doesn't measure them, and a checkpoint you train yourself may perform differently.

If your files are somewhere else, set `LUNGSCAN_CHECKPOINT` to the checkpoint file or `LUNGSCAN_DATA_DIR` to the folder containing `train/` and `test/`.

### Run the tests

```bash
pip install pytest httpx fastapi scikit-learn
pytest
```

The tests use random weights and made-up images. They check the code, not the model's accuracy.

## Limitations

- Patient identities were not verified.
- The images come from one hospital and from children aged one to five.
- There was no external or clinical validation.
- Specificity was low on the test set.
- Score calibration has not been assessed, so a score isn't a probability of pneumonia.
- The model may rely on features other than the lungs.
- Each setup was run once, and most runs had no random seed.

## What I'd study next

I'd like to look at how to choose a threshold and calibrate the scores. That has to use development data, not this test set. I've already seen the test results, so any improved model would need new, independent data for a fair evaluation.

## Data credit

Chest X-ray images: Kermany, Zhang and Goldbaum (2018), [Mendeley Data](https://data.mendeley.com/datasets/rscbjbr9sj/2), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I used the [Kaggle copy](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia). Some notebook figures show dataset images that were resized, masked or overlaid with heatmaps.

---

Developed as a self-directed deep learning project with AI-assisted learning, implementation, debugging, verification and repository documentation.
