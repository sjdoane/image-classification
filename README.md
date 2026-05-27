# Fungi Image Classification via Transfer Learning

A comparative study of five pre-trained convolutional neural network architectures applied to a 5-class fungi classification problem on microscopic images. The ImageNet-pretrained backbones are frozen and a custom classification head is trained on top, with augmentation, balanced class weighting, mixed-precision training, and early stopping.

## Dataset

5 classes (C1-C5) totaling 9,114 microscopic images, stratified-split 75/15/10 into training, validation, and test sets.

| Class | Images |
|-------|--------|
| C1    | 4,404  |
| C2    | 2,334  |
| C3    | 819    |
| C4    | 818    |
| C5    | 739    |

The dataset is imbalanced (the largest class has roughly 6x more images than the smallest), addressed via sklearn-computed balanced class weights during training.

## Methodology

- **Preprocessing**: images loaded at 240x240, augmented, then cropped to 224x224 to match ImageNet input dimensions
- **Augmentation**: RandomCrop, RandomFlip, RandomRotation, RandomZoom, RandomTranslation, RandomContrast
- **Architecture**: frozen pre-trained backbone -> GlobalAveragePooling2D -> Dense(256, L2) -> BatchNorm -> ReLU -> Dropout(0.2) -> Dense(5, softmax, L2)
- **Optimization**: Adam, categorical cross-entropy loss, mixed-precision (float16) compute with a float32 final layer for numerical stability
- **Callbacks**: EarlyStopping (patience=10, restore best weights), ReduceLROnPlateau (factor=0.5, patience=5)
- **Class imbalance**: per-class weights computed via `sklearn.utils.class_weight.compute_class_weight`

## Results

Test-set performance, macro-averaged across the 5 classes:

| Model           | Precision | Recall | F1     | AUC    |
|-----------------|-----------|--------|--------|--------|
| ResNet50        | 0.8941    | 0.8940 | 0.8921 | 0.9755 |
| ResNet101       | 0.8865    | 0.8951 | 0.8905 | 0.9712 |
| EfficientNetB0  | 0.8856    | 0.8737 | 0.8791 | 0.9663 |
| DenseNet201     | 0.8776    | 0.8763 | 0.8768 | 0.9687 |
| VGG16           | 0.8471    | 0.8658 | 0.8543 | 0.9642 |

ResNet50 achieves the best overall test-set performance, leading on precision, F1, and AUC. ResNet101 is effectively tied with it (winning recall by 0.001). The gap between the top three (ResNet50, ResNet101, DenseNet201) is small enough to plausibly be noise from random initialization. VGG16 trails by 3-4 percentage points, attributable to its older architecture and lack of skip connections.

## Repository Structure

```
.
├── data/                                  9,114 microscopic images in 5 class folders
│   ├── C1/   ├── C2/   ├── C3/
│   ├── C4/   └── C5/
├── notebook/
│   └── final-project-sjdoane.ipynb        full pipeline: load -> preprocess -> train -> evaluate
├── .gitignore
└── README.md
```

## Reproducing

Requirements (Python 3.12+):

```
keras >= 3
torch + CUDA
scikit-learn
opencv-python
matplotlib
pandas
pillow
```

The notebook expects `KERAS_BACKEND=torch` to be set in the environment before launch. Training takes several hours per model on a single GPU; trained models persist as `.keras` files in the notebook directory and the loop skips any model that already has a saved file on subsequent runs.

## Hardware

Models were trained on an NVIDIA RTX 5070 Laptop GPU (8 GB VRAM). Mixed-precision (fp16) training was used to fit within the memory budget and accelerate compute on the tensor cores.
