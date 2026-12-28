# LungScan

**Can a neural network tell a pneumonia X-ray from a normal one, and how do I know the score is real?**

![Best validation accuracy for four models](results/validation_accuracy.png)

I'm building this project to learn deep learning from the ground up, starting with a single neuron in NumPy and working up to a fine-tuned ResNet18.

**Status:** in progress. Units 1–6 are complete and Unit 7 is underway. The test set has not been scored.

> **This is a learning project, not a medical tool.** It has not been clinically validated and must not be used for diagnosis.

## Results so far

These are **validation results on 921 images, not final test results**. They come from the original runs, made before the setup cells and random seeds below were added. Any later run will be reported separately.

| Model | Trainable parameters | Best validation accuracy | Images wrong |
|---|---|---|---|
| Always guess "pneumonia" | 0 | 69.71% | 279 |
| Custom CNN | 31,745 | 90.34% | 89 |
| Frozen ResNet18 | 513 | 95.55% | 41 |
| Fully connected baseline | 6,422,785 | 95.87% | 38 |
| Fine-tuned ResNet18 | 8,394,241 | **97.72%** | 21 |

Each score is the best epoch on the same images used to compare the models, so the numbers are probably a little high.

**The simple baseline beat my CNN.** The CNN is about 200 times smaller, averages each feature map down to one number, and was still improving slowly when training stopped. I haven't tested which of these explains the gap.

## Reducing data leakage

The [dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) contains several X-rays with the same patient label. A random split could put one patient in both training and validation, and the model could score well by recognizing the patient.

1. I took a patient or image-group ID from each filename.
2. I split by group instead of by image.
3. I compared the groups with the test set and found overlaps: 131 with training and 39 with validation.
4. I removed those groups from training and validation, and checked for duplicate files.

| Split | Images | Normal | Pneumonia |
|---|---|---|---|
| Training | 3,838 | 1,062 | 2,776 |
| Validation | 921 | 279 | 642 |
| Test (not scored yet) | 624 | 234 | 390 |

No group ID appears in more than one split. **That doesn't prove the patients are separate**, because the IDs come from filenames and the dataset doesn't confirm what they mean. For example, `IM-0115` and `NORMAL2-IM-0115` count as different groups here but could be the same person. If matching numbers do mean the same patient, 75 numbers appear in both training and validation, and the scores could be too high.

The dataset's own validation folder has only 16 images, so I made a new one.

## Notebooks

| Notebook | What it covers |
|---|---|
| `01_image_to_tensor` | Neurons, loss and gradient descent in NumPy, then autograd |
| `02_image_exploration` | Turning an X-ray into a normalized tensor |
| `03_pytorch_basics` | Layers, activations and parameter counts |
| `04_dataset_preparation` | Group split, leak checks and data loaders |
| `05_baseline_model` | Fully connected network |
| `06_convolutional_neural_networks` | Convolution by hand, then a three-block CNN |
| `07_transfer_learning` | ResNet18 with a new final layer, then fine-tuning its last block |

## Choices I made

- **Freeze first, then fine-tune gently.** With ResNet18 frozen, only 513 parameters are trained. Unfreezing its last block, with a learning rate ten times lower than the final layer's, cut the errors from 41 to 21.
- **Keep BatchNorm fixed.** Its running averages stay at their pretrained values during fine-tuning.
- **Check each stage.** The notebooks test output shapes, gradients and parameter counts, and confirm that validation doesn't change the model.

## Limitations

- **Accuracy hides the type of mistake.** I still need sensitivity, specificity and a confusion matrix.
- **One split, one run per model.** Small gaps, such as 95.55% against 95.87%, don't mean much.
- **Unequal training.** The CNN ran for 10 epochs and the other models for 5 per stage.
- **Patient separation isn't confirmed.** See "Reducing data leakage" above.
- **One hospital, young children.** Results may not hold for adults or other hospitals.
- **Possible shortcuts.** The model may be using markers or image quality instead of the lungs.

## Run it

```bash
git clone https://github.com/sankalp-nagineni/LungScan.git
cd LungScan
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd notebooks && jupyter lab
```

`kagglehub` downloads the dataset the first time. X-rays and model weights aren't stored here. Run notebook 6 before notebook 7, because it saves the split file that notebook 7 needs.

**Before rerunning:** some setup cells in notebooks 6 and 7 were lost during experiments. I restored them and marked each one as added later.

- The fine-tuning learning rates (1e-5 for `layer4`, 1e-4 for the final layer) come from my earlier session notes, not from the saved notebook.
- The recorded CNN and ResNet18 runs had no random seed. The seeds I added help future runs but can't recreate the old numbers.

The [readiness report](docs/publication_readiness.md) has the details.

## Next

1. Rerun the CNN and ResNet18 with seeds and report those results separately
2. Group matching `IM` numbers together, split again and see if the scores change
3. Add sensitivity, specificity and a confusion matrix
4. Check what the model looks at with Grad-CAM
5. Choose the final model, then score the test set once

## Data credit

Chest X-ray images: Kermany, Zhang and Goldbaum (2018), [Mendeley Data](https://data.mendeley.com/datasets/rscbjbr9sj/2), licensed under CC BY 4.0. Notebook 2 shows one image, at its original size and resized.

---

Developed as a self-directed deep learning project with AI-assisted learning, implementation, debugging, verification and repository documentation.
