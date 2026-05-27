import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image


class FeatureExtractor:
    def __init__(self, device):
        self.device = device
        try:
            weights = models.ResNet18_Weights.DEFAULT
            model = models.resnet18(weights=weights)
        except AttributeError:
            model = models.resnet18(pretrained=True)

        model.fc = nn.Identity()
        self.model = model.eval().to(self.device)
        self.transform = transforms.Compose(
            [
                transforms.Resize((128, 256)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def extract(self, crop):
        if crop is None or crop.size == 0:
            return None

        try:
            image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            tensor = self.transform(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                feature = self.model(tensor).cpu().numpy().flatten()
            norm = np.linalg.norm(feature)
            if norm == 0:
                return None
            return feature / norm
        except Exception as exc:
            print(f"[WARN] ReID feature extraction failed: {exc}")
            return None
