import torch
import torch.nn as nn
from torchvision import models

class CNNSteelDefect(nn.Module):
    """Simple CNN architecture for steel surface defect classification."""
    def __init__(self, num_classes=6):
        super(CNNSteelDefect, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * (224 // 16) * (224 // 16), 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def get_transfer_model(model_name='resnet18', num_classes=6, pretrained=True):
    """Return a transfer learning model finetuned for steel defect classes."""
    if model_name.lower() == 'resnet18':
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        # Freeze all layers except the final fully connected
        for param in model.parameters():
            param.requires_grad = False
        # Replace the last fully connected layer
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_classes)
        # Unfreeze last layer(s) for finetuning
        for param in model.fc.parameters():
            param.requires_grad = True
        return model
    elif model_name.lower() == 'resnet50':
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        for param in model.parameters():
            param.requires_grad = False
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_classes)
        for param in model.fc.parameters():
            param.requires_grad = True
        return model
    else:
        raise ValueError(f"Unsupported model: {model_name}")