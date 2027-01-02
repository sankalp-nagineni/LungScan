# Reproducibility

Updated January 2, 2027.

## What can be reproduced

| Item | Status |
|---|---|
| Group overlap counts and cleaned split | **Reproduced** from `results/dataset_splits.json` with `scripts/make_clean_split.py`. Counts and sizes match the notebook |
| Test metrics | **Recalculated** from the saved confusion matrix. ROC-AUC needs the individual scores, so it is quoted from the notebook |
| Training accuracy and loss | **Not reproduced.** Most runs had no random seed, so a new run will give different numbers |
| Inference parity (0.00024121900787577033) | **Recorded in notebook 7.** Not rerun for this release, because the checkpoint isn't published |
| API and inference code | **Tested with random weights and made-up images** |
| `scripts/train_clean_model.py` | **Runs from start to finish on 56 made-up images.** It has not been run on the real dataset |

## Running notebook 7

The notebook is a record of experiments, so it won't run cleanly from top to bottom:

- Some cells were edited or rerun in a different order.
- The checks for 21 errors belong to the initial fine-tuned run. They would fail for the checkpointed model that comes earlier in the file.
- The fine-tuning cell includes a learning rate scheduler and a patience of 4. Its saved output is from an earlier version with a patience of 2 and no scheduler.
- The output of the initial 97.72% run was later overwritten. It's in the [previous version of the notebook](https://github.com/sankalp-nagineni/LungScan/blob/ebf0759/notebooks/07_transfer_learning.ipynb) and in `results/validation_history.csv`.

To get a working checkpoint, use `scripts/train_clean_model.py`. It contains only the final training steps.

## Settings of the final model

| Setting | Frozen stage | Fine-tuning stage |
|---|---|---|
| Trained layers | `fc` | `layer4` and `fc` |
| Optimizer | Adam | Adam |
| Learning rate | 0.001 | 1e-5 for `layer4`, 1e-4 for `fc` |
| Epochs | 5 | 5 |
| Best epoch | 5 | 4 |

Both used a batch size of 32 and `BCEWithLogitsLoss`, and kept the epoch with the lowest validation loss.

## Cells and files added for publication

The original code wasn't changed, except that the local home folder in outputs was replaced with `~`. Cells added later are labeled in the notebooks.

| Where | Added | Why |
|---|---|---|
| Notebooks 6 and 7 | Setup cells and seeds | Needed to run, but missing from the saved files |
| Notebook 7 | Notes about cells that were rerun | To match code with the right output |
| Notebook 7 | Path to `api/` | `inference.py` moved there |
| Notebook 7 | Removed figures that only displayed plain X-rays | The repository doesn't redistribute dataset images. Grad-CAM and masking figures were kept |
| `api/` | Configurable paths, clearer errors, model loaded on first use | The original had paths that worked only on my computer |
| `scripts/`, `tests/` | New files | To rebuild the split, checkpoint and figures, and check the code |

The CNN history starts at epoch 6 because the output of epochs 1 to 5 wasn't saved.

## Environments

- `requirements.txt` is for notebooks, training and scripts.
- `api/requirements.txt` is for the API only.

The notebooks were run on macOS. The checks above were run on Linux with PyTorch 2.15.0, so small numerical differences are possible.
