import os
import glob
import torch
import torch.nn as nn
import numpy as np
import librosa
from torch.autograd import Function
from torch.utils.data import Dataset

# ---------------------------------------------------------------------------
# 1. Gradient Reversal Layer (GRL)
# ---------------------------------------------------------------------------
class GradientReversalLayer(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None

class GRL(nn.Module):
    def __init__(self, alpha=1.0):
        super(GRL, self).__init__()
        self.alpha = alpha

    def forward(self, x):
        return GradientReversalLayer.apply(x, self.alpha)

# ---------------------------------------------------------------------------
# 2. Domain Adversarial Neural Network (DANN)
# ---------------------------------------------------------------------------
class DANN(nn.Module):
    def __init__(self, input_dim=320, num_domains=4):
        super(DANN, self).__init__()
        
        # Feature Extractor: Maps input log-mel spectrograms to a latent space
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        
        # Fault Classifier: Predicts Normal (0) vs Anomaly (1)
        self.fault_classifier = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
        
        # Domain Discriminator: Predicts the source machine domain
        self.domain_discriminator = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, num_domains)
        )

    def forward(self, x, alpha=1.0):
        # Extract features
        features = self.feature_extractor(x)
        
        # Classification branch
        fault_pred = self.fault_classifier(features)
        
        # Domain branch (with Gradient Reversal)
        reversed_features = GradientReversalLayer.apply(features, alpha)
        domain_pred = self.domain_discriminator(reversed_features)
        
        return fault_pred, domain_pred

# ---------------------------------------------------------------------------
# 3. Unified PyTorch Dataset
# ---------------------------------------------------------------------------
class UnifiedMachineDataset(Dataset):
    """
    A unified dataset that loads data from multiple machine types.
    Yields: (feature_vector, fault_label, domain_label)
    """
    def __init__(self, base_dir, domains_list, frames=5, n_mels=64, n_fft=1024, hop_length=512):
        self.base_dir = base_dir
        self.domains_list = domains_list
        self.frames = frames
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        
        self.samples = []
        
        # Build dataset mapping
        for domain_idx, domain_name in enumerate(domains_list):
            domain_dir = os.path.join(base_dir, domain_name)
            
            # Find normal and abnormal files
            # Since path structures differ, we look for 'normal' and 'abnormal' folders recursively
            normal_files = sorted(glob.glob(f"{domain_dir}/**/normal/*.wav", recursive=True))
            abnormal_files = sorted(glob.glob(f"{domain_dir}/**/abnormal/*.wav", recursive=True))
            
            for f in normal_files:
                self.samples.append({"file": f, "fault_label": 0.0, "domain_label": domain_idx})
                
            for f in abnormal_files:
                self.samples.append({"file": f, "fault_label": 1.0, "domain_label": domain_idx})
                
        print(f"Initialized Unified Dataset with {len(self.samples)} total clips across {len(domains_list)} domains.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        file_path = sample["file"]
        
        # Load and process audio into log-mel spectrogram features
        y, sr = librosa.load(file_path, sr=None, mono=True)
        mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=self.n_fft, hop_length=self.hop_length, n_mels=self.n_mels, power=2.0)
        log_mel_spectrogram = 20.0 / 2.0 * np.log10(mel_spectrogram + np.finfo(float).eps)
        
        # Take a random slice of 'frames' length to create a fixed-size vector
        max_start = max(1, log_mel_spectrogram.shape[1] - self.frames)
        start_frame = np.random.randint(0, max_start)
        slice_features = log_mel_spectrogram[:, start_frame:start_frame+self.frames]
        
        # Pad if the audio is too short
        if slice_features.shape[1] < self.frames:
            pad_width = self.frames - slice_features.shape[1]
            slice_features = np.pad(slice_features, ((0, 0), (0, pad_width)), mode='constant')
            
        vector = slice_features.flatten()
        
        return torch.tensor(vector, dtype=torch.float32), torch.tensor([sample["fault_label"]], dtype=torch.float32), torch.tensor(sample["domain_label"], dtype=torch.long)

if __name__ == "__main__":
    # Quick test of the architecture
    model = DANN(input_dim=320, num_domains=4)
    dummy_input = torch.randn(16, 320)  # Batch of 16 features
    fault_pred, domain_pred = model(dummy_input, alpha=1.0)
    print("Fault Prediction Shape:", fault_pred.shape)  # Should be (16, 1)
    print("Domain Prediction Shape:", domain_pred.shape)  # Should be (16, 4)
    print("DANN Model architecture compiled successfully!")
