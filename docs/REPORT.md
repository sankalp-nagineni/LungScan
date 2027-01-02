# LungScan experimental report

## Summary

LungScan classifies pediatric chest X-rays as normal or pneumonia. The final model, a ResNet18 with its last residual block fine-tuned, reached 98.71% validation accuracy. On 624 held-out test images it reached 80.29% accuracy, with 100% recall, 47.44% specificity and a ROC-AUC of 0.9601. The gap is the main finding. This report describes how I got there and what the evidence does and doesn't show.

All numbers come from saved notebook outputs unless marked as derived.

## 1. Foundations

Notebooks 1 to 3 cover the basics: a neuron, loss and gradient descent in NumPy, the same steps with PyTorch autograd, turning an X-ray into a tensor, and layers, activations and parameter counts.

## 2. Data

The dataset has 5,856 images in the `train`, `val` and `test` folders. I used the supplied test folder of 624 images and made my own validation set, because the supplied one has only 16 images. For the original split I had already removed images whose first-rule group also appeared in the test set, which left 4,759 images for training and validation.

| Split | Normal | Pneumonia | Pneumonia share |
|---|---:|---:|---:|
| Original training | 1,062 | 2,776 | 72.33% |
| Original validation | 279 | 642 | 69.71% |
| Cleaned training | 997 | 2,735 | 73.29% |
| Cleaned validation | 250 | 683 | 73.20% |
| Test | 234 | 390 | 62.50% |

For ResNet18, images were converted to three identical grayscale channels, resized to 224 × 224 and normalized with ImageNet statistics.

## 3. Models on the original split

| Model | Epochs | Trainable parameters | Validation accuracy |
|---|---:|---:|---:|
| Fully connected baseline | 5 | 6,422,785 | 95.87% |
| Custom CNN, three blocks | 10 | 31,745 | 90.34% |
| ResNet18, final layer only | 5 | 513 | 95.55% |
| ResNet18, `layer4` and final layer, initial run | 5 | 8,394,241 | 97.72% |
| The same, checkpointed run | 5 | 8,394,241 | 98.05% |

**Feature extraction** kept the pretrained ResNet18 frozen and trained a new final layer with Adam at a learning rate of 0.001.

**Fine-tuning** also trained the last residual block, `layer4`, at 1e-5, with the final layer at 1e-4. BatchNorm averages stayed fixed.

The baseline beat my CNN. They differ in size, design and training length, so I can't say why.

### Metrics and errors

On the original validation set of 279 normal and 642 pneumonia images:

| Run | TN | FP | FN | TP | Recall | Specificity | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial fine-tuned | 261 | 18 | 3 | 639 | 99.53% | 93.55% | 0.9986 |
| Checkpointed fine-tuned | 266 | 13 | 5 | 637 | 99.22% | 95.34% | Not recorded |

The initial run made more false positives than false negatives, and some were confident, with scores up to 0.99. I compared average image brightness across outcomes. False positives averaged 0.504 and true negatives 0.475, but with 18 images and wide overlap that isn't a conclusion.

### Regularization and training controls

| Technique | What I did |
|---|---|
| Checkpointing | Used in the checkpointed run and both cleaned-split runs, keeping the epoch with the lowest validation loss |
| Early stopping | Implemented with a patience limit. It was never triggered: the recorded run finished all five epochs |
| Brightness augmentation | Trained a full run with `ColorJitter(brightness=0.1)`. Best validation loss was 0.0496 and best accuracy 98.05% |
| Learning rate scheduling | Tested `ReduceLROnPlateau` on made-up losses. The notebook also has training code that uses it, but the saved output is from an earlier version without it, so **there is no recorded result with a scheduler** |
| Weight decay and dropout | Studied and listed in an example configuration. Not used in any reported model |

The augmented run's best loss (0.0496) was close to the checkpointed run's (0.0480). One run of each isn't enough to say whether augmentation helped.

## 4. Interpretability

These experiments used the checkpointed model from the original split, **not the final model**.

**Grad-CAM.** I made heatmaps from the last `layer4` block for up to three examples each of true positives, true negatives, false positives and false negatives. They show which areas contributed to a score. They don't show that the model used valid medical reasoning.

**Occlusion.** I covered parts of every validation image with gray and measured the change. "Boundaries" is the outer 10% on the left and right. "Upper" is the top 30% of the height, across the middle 60% of the width.

| Metric | Original | Masked boundaries | Masked upper region |
|---|---:|---:|---:|
| Accuracy | 98.05% | 96.20% | 95.01% |
| Recall | 99.22% | 99.84% | 99.53% |
| Specificity | 95.34% | 87.81% | 84.59% |

Masking mainly turned normal images into false positives, so the model is sensitive to these regions. That doesn't establish shortcut learning. Gray patches are also unlike anything the model saw in training, and that alone could change its output.

## 5. Leakage investigation

The original split grouped images by a filename ID. It treated `IM-0115` and `NORMAL2-IM-0115` as different groups. The stricter rule uses the number alone for normal images and the `person` number for pneumonia images.

| Comparison | Shared suspected groups | Images affected |
|---|---:|---|
| Training and validation | 75 | 90 training, 96 validation |
| Training and test | 77 | 77 training, 79 test |
| Validation and test | 17 | 17 validation, 17 test |

To build the cleaned split I:

1. kept the 624 test images unchanged;
2. combined training and validation, 4,759 images;
3. removed 94 images whose group also appears in the test set, leaving 4,665;
4. split them with `StratifiedGroupKFold` (five folds, seed 42, first fold), giving 3,732 training and 933 validation images.

No group is shared between the new splits. This removes every overlap the rule can find. It doesn't show that the original overlaps were the same patients, or that no patient appears twice now.

### Retraining

| Model | Best epoch | Validation loss | Validation accuracy |
|---|---:|---:|---:|
| Frozen ResNet18 | 5 | 0.0952974 | 96.78% |
| Fine-tuned ResNet18 | 4 | 0.0345903 | 98.71% |

![Loss curves on the cleaned split](../results/training_curves.png)

Accuracy was not lower than on the original split. But the validation images changed too, so the difference can't be read as the effect of cleaning.

## 6. Final test evaluation

I picked the fine-tuned model at epoch 4 by its validation loss, then scored the test set at 0.5.

| | Predicted normal | Predicted pneumonia |
|---|---:|---:|
| **Actually normal** | 111 | 123 |
| **Actually pneumonia** | 0 | 390 |

| Metric | Result |
|---|---:|
| Accuracy | 80.29% |
| Precision | 76.02% |
| Recall | 100% |
| Specificity | 47.44% |
| F1 score | 86.38% |
| Balanced accuracy | 73.72% |
| ROC-AUC | 0.9601 |

For context, always answering "pneumonia" would score 62.50% on this test set (derived from the class counts).

### The gap

Accuracy fell from 98.71% to 80.29%, about 18.4 points. Every test error was a normal image called pneumonia.

The cleaned validation confusion matrix wasn't saved. But 98.71% of 933 images means 12 errors, so at most 12 of its 250 normal images were wrong, and specificity there was at least 95.2% (derived). On the test set it was 47.44%.

### Possible explanations

None of these has been tested.

- **Distribution shift.** My validation images came from the dataset's training folder and the test images from a separate folder. They may differ in equipment, processing or patients. The class balance also differs, but balance alone wouldn't lower specificity.
- **Shortcut learning.** The model may use something other than lung findings that separates the classes in the training folder but not in the test folder. The occlusion results are compatible with this but don't prove it.
- **Threshold transferability.** If test images of both classes get higher scores, 0.5 is no longer a good cutoff even when the ranking is still good.
- **Remaining validation problems.** Related images that the filename rule can't detect could make validation scores too high.

### Why ROC-AUC can be high while specificity is low

ROC-AUC measures ranking. It's the chance that a random pneumonia image scores above a random normal image, and it doesn't depend on a threshold. Specificity depends on one threshold.

Suppose normal images score around 0.6 and pneumonia images around 0.99. The ranking is nearly perfect, so ROC-AUC is high. At 0.5, every one of those normal images is still called pneumonia. Something like this may have happened here.

A higher threshold would probably raise specificity on this test set. I didn't tune one, because choosing it from test results would make the test score unfair.

## 7. Inference and local serving

`api/inference.py` rebuilds ResNet18, loads the checkpoint, prepares one image and returns a score and class. In notebook 7 it gave exactly the same score as the notebook's model on one validation image: 0.00024121900787577033.

`api/app.py` serves five fixed dataset samples with FastAPI on the local computer. It isn't a public deployment, and it has no image upload on purpose.

## 8. Limitations

- Patient identities are unverified.
- The images come from one hospital and from children aged one to five.
- There was no external or clinical validation.
- Test specificity was low, and the cause is unknown.
- Score calibration has not been assessed.
- Each setup was run once, mostly without a seed, so small differences mean little.
- Grad-CAM and occlusion were not repeated on the final model.
- The test set has now been used.

## 9. Future work

The direction I'd most like to study is threshold selection and calibration, because ranking was strong but the 0.5 cutoff failed. Calibration asks whether a score of 0.9 really means about a 90% chance. Both must be done on development data. Testing any change needs a new, independent dataset.

## References

- Kermany, Zhang and Goldbaum (2018). *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification.* [Mendeley Data, v2](https://data.mendeley.com/datasets/rscbjbr9sj/2). CC BY 4.0.
- He, Zhang, Ren and Sun (2016). *Deep Residual Learning for Image Recognition.*
- Selvaraju and others (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.*
