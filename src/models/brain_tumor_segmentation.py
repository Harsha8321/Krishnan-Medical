import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class BrainTumorSegmentationModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Simple 3D U-Net-like structure
        self.enc1 = nn.Conv3d(1, 8, 3, padding=1)
        self.enc2 = nn.Conv3d(8, 16, 3, padding=1)
        self.pool = nn.MaxPool3d(2)
        self.dec1 = nn.Conv3d(16, 8, 3, padding=1)
        self.dec2 = nn.Conv3d(8, 1, 1)

    def forward(self, x):
        x1 = F.relu(self.enc1(x))
        x2 = F.relu(self.enc2(self.pool(x1)))
        x3 = F.relu(self.dec1(F.interpolate(x2, scale_factor=2)))
        out = torch.sigmoid(self.dec2(x3))
        return out

    def predict_proba(self, image):
        # image: numpy array, shape (H, W, D)
        self.eval()
        with torch.no_grad():
            x = torch.from_numpy(image).float().unsqueeze(0).unsqueeze(0)  # (1, 1, H, W, D)
            mask = self.forward(x)
            mask_np = mask.squeeze().cpu().numpy()
            return mask_np

    def predict(self, image):
        # image: numpy array, shape (H, W, D)
        probs = self.predict_proba(image)
        return (probs > 0.5).astype(np.uint8)
