# Bird Audio Classification

A convolutional neural network (CNN) project for classifying bird species from short audio recordings using mel-spectrograms. Built as part of DATA5322 at Seattle University.

## Overview

The project trains CNN models to identify 12 bird species from 3-second audio clips. It covers two tasks:

- **Binary classification** — distinguishing Song Sparrow (*sonspa*) from White-crowned Sparrow (*whcspa*)
- **Multiclass classification** — identifying all 12 species from a single model

## Bird Species

| Code | Common Name |
|------|-------------|
| amecro | American Crow |
| amerob | American Robin |
| bewwre | Bewick's Wren |
| bkcchi | Black-capped Chickadee |
| daejun | Dark-eyed Junco |
| houfin | House Finch |
| houspa | House Sparrow |
| norfli | Northern Flicker |
| rewbla | Red-winged Blackbird |
| sonspa | Song Sparrow |
| spotow | Spotted Towhee |
| whcspa | White-crowned Sparrow |

## Project Structure

```
bird_classification/
├── data/
│   ├── test1_cut_resampled.mp3   # Test audio clips for inference
│   ├── test2_cut_resampled.mp3
│   └── test3_cut_resampled.mp3
├── models/
│   ├── binary_classifier_cnn.keras
│   ├── multiclass_3_layers_balanced.keras
│   ├── multiclass_4_layers_balanced.keras
│   ├── multiclass_4_layers_balanced_v2.keras  # Best model
│   └── multiclass_5_layers_balanced.keras
└── notebooks/
    ├── eda.ipynb
    ├── binary_classification_sonspa_whcspa.ipynb
    ├── multiclass_classification.ipynb
    └── test_prediction.ipynb
```

## Dataset

Training data is stored in `bird_spectrograms.hdf5` (not included in this repo). Spectrograms were pre-computed with the following parameters:

- Sample rate: 22,050 Hz
- Mel bins: 128
- Clip length: 3 seconds → spectrogram shape `(128, 517)`
- Normalization: `(X + 80.0) / 80.0` → range `[0, 1]`

**Class imbalance:** The dataset is heavily imbalanced (26–441 samples per class). For multiclass training, each class is resampled to 220 samples. For binary classification, the minority class is oversampled.

## Notebooks

Run the notebooks in order:

| Notebook | Description |
|----------|-------------|
| `eda.ipynb` | Exploratory data analysis — class distribution, sample spectrograms |
| `binary_classification_sonspa_whcspa.ipynb` | Binary CNN classifier (sonspa vs. whcspa) |
| `multiclass_classification.ipynb` | Multiclass CNN classifiers for all 12 species |
| `test_prediction.ipynb` | Inference on raw MP3 files using the best saved model |

## Models & Results

| Model | Architecture | Task | Test Accuracy |
|-------|-------------|------|---------------|
| `binary_classifier_cnn.keras` | 2-layer CNN | Binary | ~79.6% |
| `multiclass_3_layers_balanced.keras` | 3-layer CNN (16→32→64) | Multiclass | ~3.3% |
| `multiclass_4_layers_balanced.keras` | 4-layer CNN (16→32→64→128) | Multiclass | ~46.3% |
| `multiclass_4_layers_balanced_v2.keras` | 4-layer CNN (32→64→128→256) | Multiclass | ~49.3% |
| `multiclass_5_layers_balanced.keras` | 5-layer CNN (32→64→128→256→256) | Multiclass | ~47.0% |

The best multiclass model (`multiclass_4_layers_balanced_v2.keras`) uses the architecture:

```
Conv2D(32) → MaxPool → Dropout(0.2)
Conv2D(64) → MaxPool → Dropout(0.3)
Conv2D(128) → MaxPool → Dropout(0.4)
Conv2D(256) → MaxPool → Dropout(0.5)
GlobalAveragePooling2D → Dense(256, relu) → Dropout(0.5) → Dense(12, softmax)
```

## Setup

Install dependencies:

```bash
pip install tensorflow librosa h5py scikit-learn numpy matplotlib seaborn
```

## Usage

### Training

The training notebooks (`binary_classification_sonspa_whcspa.ipynb` and `multiclass_classification.ipynb`) require the `bird_spectrograms.hdf5` file. Update the path in the data-loading cell to point to your local copy, then run all cells.

### Inference

`test_prediction.ipynb` loads MP3 files from `data/`, converts them to mel-spectrograms via librosa, and runs inference with the saved best model. No HDF5 file is needed for inference.
