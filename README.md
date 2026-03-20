# Circular RNA Classification

A deep learning-based pipeline for classifying circular RNA (circRNA) sequences against long non-coding RNA (lncRNA) sequences, implemented as a Python reimagination of the CircDeep architecture. Built as the final project for **CSE443 - Bioinformatics I** at BRAC University.

---

## Course Information

| Field       | Details              |
|-------------|----------------------|
| Course Code | CSE443               |
| Course Name | Bioinformatics I     |
| University  | BRAC University      |

---

## Overview

Circular RNAs are a class of non-coding RNA molecules that form closed continuous loops, unlike linear RNA. They have gained significant research interest due to their roles in gene regulation and their potential as disease biomarkers. Distinguishing circRNAs from lncRNAs computationally is a meaningful and actively studied problem in bioinformatics.

This project approaches circRNA classification as an introductory exercise in applying deep learning to genomic sequence data. It takes genomic coordinates from a BED file, generates or processes nucleotide sequences, extracts both embedding-based and handcrafted features, and trains a hybrid CNN-LSTM model to classify sequences as either circRNA or lncRNA.

This was the course final project for CSE443 - Bioinformatics I, an introductory course to the field of bioinformatics at BRAC University. The project served as a hands-on entry point into computational biology, sequence analysis, and machine learning applied to biological data.

---

## Model Architecture

The classifier, `KaggleCircDeepClassifier`, implements a dual-input deep learning model inspired by the CircDeep framework.

**Sequence branch** takes encoded and padded nucleotide sequences and passes them through:
- An embedding layer (vocabulary size: 5, embedding dim: 128)
- Three stacked Conv1D layers (128, 256, and 128 filters)
- Two LSTM layers (128 and 64 units) with dropout

**Feature branch** takes handcrafted numerical features and passes them through two dense layers (64 and 32 units).

Both branches are concatenated and passed through three fully connected dense layers with dropout before producing a final binary classification output (sigmoid activation).

---

## Features Extracted

For each sequence, the following numerical features are computed and fed into the feature branch:

- GC content
- Sequence length
- Per-nucleotide composition (A, T, G, C frequencies)
- Purine content (A + G)
- Pyrimidine content (T + C)

---

## Dataset

The project uses a BED format file (`cir_RNA.bed`) containing genomic coordinates of circular RNA entries. The expected columns are chromosome, start position, end position, strand, and circRNA ID.

When no real sequence data is available, the pipeline generates synthetic sequences that statistically approximate the length and GC content distribution found in the BED file, with circular junction signatures embedded in positive (circRNA) samples.

The dataset is loaded from the Kaggle input path `/kaggle/input/cir-rna`, making this project designed to be run in a Kaggle notebook environment.

---

## Evaluation

After training, the model is evaluated using:

- Accuracy
- AUC-ROC score
- Full classification report (precision, recall, F1-score)
- Confusion matrix heatmap
- ROC curve plot
- Prediction probability distribution for each class

---

## Tech Stack

| Category          | Library / Tool                        |
|-------------------|---------------------------------------|
| Deep Learning     | TensorFlow, Keras                     |
| Data Processing   | NumPy, pandas                         |
| Bioinformatics    | BioPython (Bio.Seq)                   |
| Machine Learning  | scikit-learn                          |
| Visualization     | Matplotlib, Seaborn                   |
| Environment       | Python 3, Kaggle Notebooks            |

---

## Project Structure

```
Circular-RNA-Classification/
├── CricDeep.py       # Full pipeline: data loading, model, training, evaluation
└── cir_RNA.bed       # Input dataset in BED format
```

---

## Getting Started

### Prerequisites

- Python 3.8 or higher
- The following Python packages:

```
tensorflow
numpy
pandas
scikit-learn
biopython
matplotlib
seaborn
```

Install all dependencies with:

```bash
pip install tensorflow numpy pandas scikit-learn biopython matplotlib seaborn
```

### Running the Script

If running locally, update the dataset path inside `main()` from `/kaggle/input/cir-rna` to the local path where `cir_RNA.bed` is stored:

```python
datasets = classifier.load_dataset_files("./")
```

Then run:

```bash
python CricDeep.py
```

### Running on Kaggle

1. Upload the repository files to a Kaggle notebook.
2. Attach the `cir-rna` dataset to the notebook.
3. Run `CricDeep.py` as a notebook cell or script.

---

## Notes

This project was built as an introduction to bioinformatics and machine learning for genomic data. The implementation is intended as a learning exercise and does not claim research-grade accuracy. The synthetic sequence generation mode is provided as a fallback when real sequence data is unavailable, and results under that mode should be interpreted accordingly.

---

## License

This project is for academic and educational purposes.
