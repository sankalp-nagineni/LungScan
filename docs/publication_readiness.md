> **Superseded on January 2, 2027.** This report describes the project on December 28, before the leakage investigation, retraining and test evaluation. See [REPORT.md](REPORT.md) and [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the current state.

# Publication readiness report

Updated December 28, 2026.

**Verdict:** ready to publish as work in progress. The recorded results can't be reproduced exactly, and the README says so.

| Issue | Priority | Status |
|---|---|---|
| Missing CNN setup cell | High | Restored |
| Missing fine-tuning setup | High | Restored. Learning rates come from session notes |
| Possible patient overlap | High | Documented, not resolved |
| Random seeds | Medium | Added for future runs only |
| Sensitivity, specificity and confusion matrix | Medium | Planned in Unit 7 |
| AI assistance statement | High | Added to the README |
| Final test score | Later | Not run, on purpose |

## Recorded results

| Model | Best validation accuracy | Seed set? | Every epoch saved? |
|---|---|---|---|
| Fully connected baseline | 95.87% | Yes, before the model was created | Yes |
| Custom CNN | 90.34% | No | No, only epochs 6–10 |
| Frozen ResNet18 | 95.55% | No | Yes |
| Fine-tuned ResNet18 | 97.72% | No | Yes |

All four match the saved notebook outputs. They come from the original runs. Results from any later run should be listed separately, with the date, seed and learning rate.

## Cells added on December 28, 2026

Each one is labeled in the notebook and has no saved output. No original code or output was changed.

| Notebook | Added | Based on |
|---|---|---|
| 6 | Empty history lists | The training loop uses them |
| 6 and 7 | `torch.manual_seed(42)` | The seed already used in notebook 5 |
| 7 | `before_training` snapshot | The check after training uses it |
| 7 | `finetune_epochs = 5` | The saved output shows 5 epochs |
| 7 | `finetune_optimizer` | Session notes, see below |

**Code test:** both notebooks were run from top to bottom on a small set of random images, with an untrained ResNet18 and the learning rates listed below. This only shows that the code runs. It says nothing about accuracy, and the real dataset was not used.

## Fine-tuning settings

| Setting | Value | Source |
|---|---|---|
| Epochs | 5 | Saved notebook output |
| Batch size | 32 | Notebook code |
| Loss | `BCEWithLogitsLoss` | Notebook code |
| Trained layers | `layer4` and `fc` | Notebook check and saved weights |
| BatchNorm averages | Kept fixed | Notebook code and saved weights |
| Optimizer | Adam | Session notes |
| `layer4` learning rate | 1e-5 | Session notes |
| `fc` learning rate | 1e-4 | Session notes |

The session notes are the author's record of earlier LungScan development sessions. They have not been checked against Jupyter history.

**Consistency check:** `layer4` weights moved by a median of about 0.0002 and `fc` weights by about 0.001. Over 600 steps, Adam at these rates would move a weight by at most roughly 0.006 and 0.06. The largest changes were 0.002 and 0.011, so the settings fit. Other settings could fit too.

## Patient separation: not confirmed

**What was checked:** no group ID or identical file appears in more than one split.

**What that doesn't show:** that the patients are different. Group IDs are guesses based on filenames.

- `IM-0115` and `NORMAL2-IM-0115` are treated as different groups. If the number identifies a patient in both, 75 numbers are shared by training and validation, 77 by training and test, and 17 by validation and test.
- `person9_bacteria` and `person9_virus` are treated as one group, which is the safer choice.

**Next step:** group files by the `IM` number alone, make a new split, retrain and compare. Keep the current split file so the recorded results stay traceable. Do this before scoring the test set.

## The "Classification head changed: False" message

The saved weights show that the head did train. A new head's weights start between -0.044 and 0.044, but 54% of the saved weights are outside that range. The optimizer also recorded 600 steps, which is 5 epochs of 120 batches.

The original snapshot was probably saved after training. With the snapshot in the right place, the same check printed `True` in the code test.

## Other checks

- Every label matches its folder, and the split sizes match the notebooks.
- Comparing the two saved models, only `layer4` and `fc` changed during fine-tuning.
- No credentials were found.
- The X-ray dataset and both model files (45 MB each) are left out.
- The local home folder path was replaced with `~` in notebook outputs.
- The split is saved with relative paths in `results/dataset_splits.json`. Notebook 6 creates a local version that notebook 7 reads.
