import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class ResNetForGrayscale(nn.Module):
    def __init__(self, num_classes=26):
        super(ResNetForGrayscale, self).__init__()

        # Load pretrained ResNet18
        self.model = resnet18(weights=None)
        self.state_dict = torch.load("checkpoints/resnet18-f37072fd.pth")
        self.model.load_state_dict(self.state_dict)
        # Change input conv layer to accept 1-channel (grayscale)
        self.model.conv1 = nn.Conv2d(1, 64, kernel_size=5, stride=2, padding=3, bias=False)

        # Replace final FC layer
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)
