import torch
import torch.nn as nn
from torchvision import models
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

class FaceLandmarkModel(nn.Module):
    def __init__(self):
        super(FaceLandmarkModel, self).__init__()
        # Загружаем предобученный MobileNetV2
        self.model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        
        # У MobileNetV2 последний слой находится в self.model.classifier[1]
        # Извлекаем количество входных признаков (там 1280)
        in_features = self.model.classifier[1].in_features
        
        # Заменяем на новый слой: 136 выходных нейронов
        self.model.classifier[1] = nn.Linear(in_features, 136)

    def forward(self, x):
        return self.model(x)


class ResNetFaceLandmark(nn.Module):
    def __init__(self):
        super(ResNetFaceLandmark, self).__init__()
        # Загружаем предобученный ResNet-18
        self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        
        # У ResNet последний слой называется 'fc'
        in_features = self.model.fc.in_features
        
        # Меняем его на 136 выходов
        self.model.fc = nn.Linear(in_features, 136)

    def forward(self, x):
        return self.model(x)
    

class MultiHeadResNet(nn.Module):
    def __init__(self):
        super(MultiHeadResNet, self).__init__()
        # 1. Общий ствол (Backbone)
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        in_features = self.backbone.fc.in_features
        
        # Удаляем стандартный слой
        self.backbone.fc = nn.Identity() 
        
        # 2. Пять независимых голов (Каждая учит СВОИ признаки)
        # Умножаем на 2, так как каждая точка это (X, Y)
        self.head_jaw = nn.Linear(in_features, 17 * 2)      # Челюсть
        self.head_eyebrows = nn.Linear(in_features, 10 * 2) # Брови
        self.head_nose = nn.Linear(in_features, 9 * 2)      # Нос
        self.head_eyes = nn.Linear(in_features, 12 * 2)     # Глаза
        self.head_lips = nn.Linear(in_features, 20 * 2)     # Губы

    def forward(self, x):
        # Получаем общие признаки лица
        features = self.backbone(x)
        
        # Каждая голова делает свое предсказание
        jaw = self.head_jaw(features)
        eyebrows = self.head_eyebrows(features)
        nose = self.head_nose(features)
        eyes = self.head_eyes(features)
        lips = self.head_lips(features)
        
        # Склеиваем их в строгом порядке IBUG-68!
        # На выходе получается тот самый тензор [Batch, 136]
        return torch.cat([jaw, eyebrows, nose, eyes, lips], dim=1)

class EfficientNetB2FaceLandmark(nn.Module):
    def __init__(self):
        super(EfficientNetB2FaceLandmark, self).__init__()
        # Загружаем предобученный EfficientNet-B2
        self.model = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT)
        
        # Извлекаем количество входных признаков (у B2 это 1408)
        in_features = self.model.classifier[1].in_features
        
        # Заменяем стандартный классификатор на один слой регрессии 136 точек
        # Можно добавить Dropout для лучшей генерализации
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(in_features, 136)
        )

    def forward(self, x):
        return self.model(x)

# Вес модели: ~36.5 MB
# Проверка:
# model = FaceLandmarkModel()
# print(f"Вес модели: {sum(p.numel() for p in model.parameters()) * 4 / (1024**2):.2f} MB")

# model = ResNetFaceLandmark()
# print(f"Вес модели: {sum(p.numel() for p in model.parameters()) * 4 / (1024**2):.2f} MB")
# Должно быть ~9-14 MB