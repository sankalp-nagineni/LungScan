# Model card: LungScan ResNet18

| | |
|---|---|
| **Model** | ResNet18, pretrained on ImageNet, with one output |
| **Trained layers** | `layer4` and the final layer, 8,394,241 parameters |
| **Input** | Chest X-ray, as three grayscale channels at 224 × 224 |
| **Output** | A score from 0 to 1. At 0.5 or above, the class is pneumonia |
| **Training data** | 3,732 images from the cleaned split |
| **Selection** | Lowest validation loss, 0.0345903 at epoch 4 |
| **Weights** | Not published. Recreate them with `scripts/train_clean_model.py` |

## Intended use

Learning and discussing how image classifiers are built and evaluated.

**Do not use it for** diagnosis, triage, treatment, screening or any decision about a person's health. It has not been clinically validated.

## Performance

| Metric | Validation (933) | Test (624) |
|---|---:|---:|
| Accuracy | 98.71% | 80.29% |
| Precision | Not recorded | 76.02% |
| Recall | Not recorded | 100% |
| Specificity | Not recorded | 47.44% |
| ROC-AUC | Not recorded | 0.9601 |

On the test set the model called 123 of 234 normal images pneumonia.

These are historical results for the original checkpoint. A newly trained checkpoint may perform differently.

## Known problems

- **Many false positives** at the 0.5 threshold on the test set.
- **Calibration has not been assessed.** A score of 0.9 should not be read as a 90% chance of pneumonia.
- **Possible shortcuts.** The model may respond to image features unrelated to the lungs.
- **Narrow data.** The images are from one hospital and from children aged one to five. Performance on adults, other hospitals or other equipment is unknown.
- **Unverified patients.** Splits rely on groups guessed from filenames.
- **No subgroup results.** The dataset used here doesn't include details such as sex or exact age.

## Data

Kermany, Zhang and Goldbaum (2018), [Mendeley Data](https://data.mendeley.com/datasets/rscbjbr9sj/2), CC BY 4.0. The images are not included in this repository.
