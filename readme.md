# Zero-Shot Fault Detection Across Unseen Industrial Domains

This repository is dedicated to addressing the challenge of **Zero-Shot Anomaly Detection** in industrial machinery. While traditional anomaly detection systems train a specific model for each individual machine type (e.g., an autoencoder solely for a pump), this project aims to train a generalized model that can identify anomalous sounds on an **entirely unseen machine type** without any prior labeled or unlabeled training data from that specific domain.

## Methodology

We achieve domain-agnostic representation learning by implementing a **Domain Adversarial Neural Network (DANN)** using PyTorch. 

The architecture consists of three core components:
1. **Feature Extractor**: A CNN that maps audio Log-Mel Spectrograms to a generalized latent space.
2. **Fault Classifier**: Identifies whether the machine sound is Normal or an Anomaly.
3. **Domain Discriminator with Gradient Reversal Layer (GRL)**: Forces the feature extractor to unlearn the specific acoustic signatures of the source machines, ensuring the extracted features are purely "fault-based" rather than "machine-based."

### Datasets
The project utilizes data from:
* **[MIMII Dataset](https://zenodo.org/record/3384388)**: Sound dataset for malfunctioning industrial machine investigation (valves, pumps, fans, and slide rails).
* **[ToyADMOS](https://zenodo.org/record/3351307)**: Anomaly detection in machine operating sounds.

---

## Setup & Dependencies

We strongly recommend using a Python virtual environment to run this project. The project currently runs on modern Python versions (e.g., Python 3.13) and relies on both PyTorch (for the DANN implementation) and TensorFlow (for legacy baseline scripts).

```bash
# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install core data processing and legacy baseline dependencies
pip install -r requirements.txt

# Install PyTorch for the Zero-Shot DANN Architecture
pip install torch torchaudio torchvision
```

---

## Usage

### 1. Unified Dataset & DANN Architecture (Zero-Shot Approach)
The modern PyTorch implementation is located in `zero_shot_dann.py`. This script includes the core Domain Adversarial architecture and the unified dataset loader.
```bash
python zero_shot_dann.py
```
*(Note: Full training loop and evaluation routines are currently under active development in this script.)*

### 2. Traditional Baseline (Domain-Specific Autoencoder)
To run the legacy, domain-specific Keras autoencoder on a single machine type (e.g., Valve), you can execute the `baseline.py` script. The results will be stored in `result/result.yaml`.
```bash
python baseline.py
```
Parameters for the traditional baseline (such as `epochs` and `batch_size`) can be adjusted in `baseline.yaml`.

---

## Authors & Acknowledgements
Based on the foundational work by Harsh Purohit, Ryo Tanabe, Kenji Ichige, Takashi Endo, Yuki Nikaido, Kaori Suefusa, and Yohei Kawaguchi regarding the MIMII Dataset baseline.
