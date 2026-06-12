# Zero-Shot Fault Detection Across Unseen Industrial Domains: Project Workflow

To accomplish this zero-shot anomaly detection task, we need to shift from our current *domain-specific unsupervised approach* (training one Autoencoder per machine) to a *domain-agnostic supervised/semi-supervised approach*. Since we have labeled normal and anomalous data for the source domains, we can learn a generalized "fault feature" that transfers to unseen machine types.

Here is the complete step-by-step workflow to tackle this problem:

## Phase 1: Data Aggregation & Preprocessing
To train a domain-agnostic model, we need to combine data from multiple machine types into a unified pipeline.
* **1.1. Dataset Consolidation**: Download all 4 MIMII machine types (Pumps, Fans, Valves, Sliders) and optionally ToyADMOS.
* **1.2. Train/Test Split (Leave-One-Domain-Out)**: Select 4 machine types as the **Source Domains** for training, and hold out 1 machine type completely as the **Target Unseen Domain** for testing. 
* **1.3. Unified Feature Engineering**: 
  * Convert all audio clips into Log-Mel Spectrograms.
  * Construct a unified data loader that outputs batches containing: `(Feature, Anomaly_Label, Domain_Label)`.

## Phase 2: Domain-Agnostic Representation Learning (Architecture)
A standard classifier will easily overfit to the acoustic signatures of the specific training machines (e.g., learning what a pump sounds like instead of what a *fault* sounds like). We will implement a **Domain Adversarial Neural Network (DANN)**.

* **2.1. Feature Extractor**: A CNN that takes the Log-Mel Spectrogram and outputs a dense embedding vector.
* **2.2. Fault Classifier**: A fully-connected head that takes the embedding and predicts `Normal (0)` vs `Anomaly (1)`.
* **2.3. Domain Discriminator**: A secondary head that tries to predict which of the 4 source machines the audio belongs to. 
* **2.4. Gradient Reversal Layer (GRL)**: Placed between the Feature Extractor and Domain Discriminator. During backpropagation, it multiplies the gradient by a negative constant. This forces the Feature Extractor to learn representations that *confuse* the Domain Discriminator, stripping away machine-specific priors.

## Phase 3: Anomaly Scoring & Evaluation
* **3.1. Zero-Shot Testing**: At test time, pass the unseen 5th machine type through the Feature Extractor and Fault Classifier. The model has never heard this machine, but because the features are domain-agnostic, it should identify the anomalous patterns.
* **3.2. Evaluation Metric**: Calculate the Area Under the ROC Curve (AUC) for the unseen domain.

## Phase 4: Ablation Study & Degradation Analysis
To satisfy the requirements of the task:
* **4.1. Baseline Comparison**: Train a standard unified classifier (without the Domain Discriminator) and compare its zero-shot performance to our DANN model to prove the effectiveness of domain-agnostic learning.
* **4.2. Metric Learning Alternative**: Experiment with Contrastive Learning (e.g., Supervised Contrastive Loss) as an alternative to DANN, pushing normal samples together and pushing anomalous samples away regardless of machine type.
* **4.3. Degradation Analysis**: Analyze performance degradation by measuring the "Domain Gap" (e.g., Maximum Mean Discrepancy - MMD) between the source domains and the target domain. Show how AUC drops as the domain gap increases.

## Next Steps to Get Started:
1. **Migrate to PyTorch or Modern Keras/TensorFlow**: The current baseline is written in older Keras paradigms. We should set up a modern PyTorch or Keras 3 environment for easier implementation of custom training loops (like Gradient Reversal Layers).
2. **Download the full dataset**: We currently only have `valve`. We need to download `pump`, `fan`, `slider`, etc.
3. **Write the unified DataLoader**: Create a script that reads all machine types and serves them together.

Which step would you like to tackle first? We can start by writing the Dataset loaders or setting up the PyTorch/Keras 3 model architecture!
