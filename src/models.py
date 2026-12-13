import torch
import torch.nn as nn
from torchvision import models

class CIFAKE_CNN(nn.Module):

    def __init__(self, num_classes=2):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
    

# ResNet-18 Transfer Learning
class CIFAKE_ResNet18(nn.Module):
    def __init__(self, num_classes=2, fine_tune=False, pretrained=True):
        super().__init__()
        self.fine_tune = fine_tune
        weights = (models.ResNet18_Weights.DEFAULT if pretrained else None)
        self.model = models.resnet18(weights=weights)
        
        for param in self.model.parameters():
            param.requires_grad = False
            
        if self.fine_tune:
            for param in self.model.layer4.parameters():
                param.requires_grad = True
        
        in_features = self.model.fc.in_features

        self.model.fc = nn.Linear( in_features,num_classes)
        self.train(self.training)
        
    def forward(self, x):
        return self.model(x)
    
    def train(self, mode=True):
        super().train(mode)
        self.model.eval() # Keep frozen backbone in evaluation mode
        
        if self.fine_tune:
            self.model.layer4.train(mode)
            
        self.model.fc.train(mode)
        
        return self
        