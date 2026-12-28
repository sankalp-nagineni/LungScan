# Publication readiness report

Reviewed December 28, 2026. The notebooks were read and checked, but not rerun.

**Verdict:** ready to publish as work in progress once the AI assistance statement is written. Not ready to present as a reproducible or final result.

## Verified

| Check | Result |
|---|---|
| Reported accuracies | All four match the saved notebook outputs |
| Split sizes and labels | Match the notebooks. Every label matches its folder |
| Shared group IDs between splits | 0 for every pair |
| Fine-tuning | Comparing the two saved models, only `layer4` and `fc` changed. BatchNorm averages did not |
| Trainable parameters | 8,394,241 when fine-tuning, as printed |
| Test set | Loaded, but never scored |
| Credentials | None found |

## Must fix before publishing

1. Complete the AI assistance section in the README.

## Must fix before calling it reproducible

1. **Notebook 6** uses `train_losses`, `val_losses`, `train_accuracies` and `val_accuracies` before creating them. The output shows epochs 6–10 only, so the first five can't be checked.
2. **Notebook 7** uses `finetune_optimizer`, `finetune_epochs` and `before_training` without creating them. The fine-tuning learning rate is therefore not recorded.
3. The CNN and ResNet18 runs don't set a random seed.

## Explained

**"Classification head changed: False" in notebook 7.** The saved weights show that the head did train. A new head's weights start between -0.044 and 0.044, but 54% of the saved weights are outside that range and the largest is 0.200. The optimizer also recorded 600 steps, which is 5 epochs of 120 batches. The likely cause is that `before_training` was saved after training had finished.

## Open questions

- **Hidden patient overlap.** Files named `IM-0115` and `NORMAL2-IM-0115` are treated as different groups. If the number identifies the same patient in both, 75 numbers are shared by training and validation, and 77 by training and test. The dataset doesn't say.
- **Pneumonia IDs.** `person9_bacteria` and `person9_virus` are treated as one group. This is the safer choice.
- **Baseline against CNN.** Train both for the same number of epochs, with several seeds, before drawing a conclusion.

## Changes made for publication

- Replaced the local home folder path in notebook outputs with `~`. No code was changed.
- Saved the split with relative paths in `results/dataset_splits.json`. Notebook 6 creates a local version that notebook 7 reads.
- Left out the X-ray dataset and both model files (45 MB each).
