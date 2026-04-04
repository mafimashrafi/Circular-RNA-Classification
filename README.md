# 🧬 Circular RNA Classification — Reimplementing circDeep

A deep learning project that **reimplements and experiments with the circDeep architecture** — a hybrid multimodal model designed to classify circular RNA (circRNA) from other long non-coding RNA (lncRNA). Based on the research paper published in *Oxford Bioinformatics (2020)*.

---

## 📄 Based On

> **circDeep: deep learning approach for circular RNA classification from other long non-coding RNA**
> Chaabane M., Williams R.M., Stephens A.T., Park J.W.
> *Bioinformatics*, Volume 36, Issue 1, January 2020, Pages 73–80
> 🔗 https://academic.oup.com/bioinformatics/article/36/1/73/5527751

---

## 🧠 What is Circular RNA?

Circular RNA (circRNA) is a special type of non-coding RNA that forms a covalently closed loop — unlike the typical linear RNA. It plays a key role in gene expression regulation and has been linked to various diseases including cancer. Accurately identifying circRNA from other long non-coding RNA (lncRNA) based on sequence data is a core challenge in computational biology.

---

## 🏗️ Model Architecture

circDeep is a **hybrid multimodal deep learning framework** that fuses three types of neural networks to handle different feature representations simultaneously:

```
Input Sequence
      │
      ├──────────────────────────────────┐
      │                                  │
      ▼                                  ▼
 RCM Features                    Sequence Features
(Reverse Complement              (Conservation Info)
   Matching)
      │                                  │
      ▼                                  ▼
  ACNN Layer                       BiLSTM Layer
(Local patterns)              (Long-range dependencies)
      │                                  │
      └──────────────┬───────────────────┘
                     │
                     ▼
               DNN Fusion Layer
          (Feature integration at
           shared abstraction level)
                     │
                     ▼
            Binary Classification
          (circRNA vs. other lncRNA)
```

**Key components:**
- **ACNN** (Asymmetric Convolutional Neural Network) — captures local sequence motifs
- **BiLSTM** (Bidirectional Long Short-Term Memory) — learns long-range dependencies across the sequence
- **DNN** — fuses representations from both modalities at an abstraction level
- **RCM Descriptor** — encodes the likelihood of circularization from flanking sequences

---

## 📦 Dataset

- **Source:** Kaggle (based on the Chen et al., 2015 benchmark dataset)
- **Task:** Binary classification — circRNA vs. other long non-coding RNA
- **Features used:**
  - Raw RNA sequences
  - Reverse complement matching (RCM) features from flanking introns
  - Sequence conservation descriptors

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Deep Learning | TensorFlow / Keras |
| Data Handling | Pandas, NumPy |
| Sequence Processing | BioPython / custom encoders |
| Visualization | Matplotlib, Seaborn |
| Environment | Python 3.x, Jupyter Notebook |

---

## 📁 Project Structure

```
├── notebooks/
│   └── circRNA_classification.ipynb   # Full pipeline: EDA → training → evaluation
├── data/
│   └── dataset.csv                    # Kaggle circRNA dataset
├── models/
│   └── circdeep_model.h5              # Saved trained model
├── src/
│   ├── preprocessing.py               # Sequence encoding, RCM feature extraction
│   ├── model.py                       # circDeep architecture definition
│   └── evaluate.py                    # Evaluation metrics
├── requirements.txt
└── README.md
```

> ⚠️ Folder names may vary slightly from the actual repo structure.

---

## ⚙️ Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/mafimashrafi/Circular-RNA-Classification.git
cd Circular-RNA-Classification
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebook
Open `notebooks/circRNA_classification.ipynb` in Jupyter or Google Colab and run all cells.

---

## 🔬 Pipeline Overview

1. **Data Loading** — Load circRNA and lncRNA sequences from the Kaggle dataset
2. **Preprocessing** — One-hot encode sequences, extract RCM features from flanking regions
3. **Model Construction** — Build the hybrid ACNN + BiLSTM + DNN architecture
4. **Training** — Train on the processed multimodal feature inputs
5. **Evaluation** — Measure accuracy, sensitivity, specificity, MCC, and F1-score
6. **Analysis** — Compare performance against baseline models (PredcircRNA, H-ELM)

---

## 📊 Why This Problem is Hard

Distinguishing circRNA from linear lncRNA purely from sequence is difficult because:

- The **circularization signal** comes from the *flanking genomic context*, not the transcript sequence itself
- circRNAs and lncRNAs can share very similar base sequences
- Standard feature extraction methods fail to capture the structural cues around back-splicing junctions

The hybrid multimodal approach in circDeep addresses this by combining local (CNN) and global (BiLSTM) feature extraction with reverse complement information from flanking introns.

---

## 📚 Key Takeaways

- Hands-on implementation of a published bioinformatics deep learning paper
- Learned how to handle biological sequence data for ML pipelines
- Explored multimodal feature fusion in neural network architectures
- Understood the role of structural genomic features (RCM) alongside raw sequence features

---

## 📖 References

- Chaabane M. et al. (2020). *circDeep: deep learning approach for circular RNA classification from other long non-coding RNA.* Bioinformatics, 36(1), 73–80. https://doi.org/10.1093/bioinformatics/btz537
- Pan X., Xiong K. (2015). *PredcircRNA: computational classification of circular RNA from other long non-coding RNA using hybrid features.* Molecular BioSystems.
- Chen L. et al. (2018). *Discriminating circRNAs from other lncRNAs using a hierarchical extreme learning machine (H-ELM) algorithm.* Molecular Genetics and Genomics.

---

## 👥 Authors

| Name | LinkedIn |
|---|---|
| **Mashrafi Rahman** | [linkedin.com/in/mashrafi-rahman-mafi](https://www.linkedin.com/in/mashrafi-rahman-mafi) |
| **Faiza Anzum Shormi** | [linkedin.com/in/faiza-anzum-shormi](https://www.linkedin.com/in/faiza-anzum-shormi/) |
| **Fawzia Hasan** | [linkedin.com/in/fawzia-hasan-b78544331](https://www.linkedin.com/in/fawzia-hasan-b78544331/) |
| **Arjun Shaha** | [linkedin.com/in/arjun-s-245605101](https://www.linkedin.com/in/arjun-s-245605101/) |
