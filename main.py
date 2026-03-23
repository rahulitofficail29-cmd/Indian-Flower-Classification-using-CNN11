#!/usr/bin/env python3
"""
Standalone script for flower classification training
This script runs the complete pipeline from data loading to evaluation
Run with: python main.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as transforms
import torchvision.models as models
from torchvision.datasets import ImageFolder

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from pathlib import Path
from tqdm import tqdm
import json
import warnings

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Dataset paths
DATA_DIR = Path('data')
TRAIN_DIR = DATA_DIR / 'train'
TEST_DIR = DATA_DIR / 'test'

# Hyperparameters
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.2

# Classes
CLASS_NAMES = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']
NUM_CLASSES = len(CLASS_NAMES)

# Results directory
RESULTS_DIR = Path('results')
RESULTS_DIR.mkdir(exist_ok=True)

print(f"\n{'='*80}")
print(f"FLOWER CLASSIFICATION - STANDALONE TRAINING")
print(f"{'='*80}")
print(f"Dataset: {TRAIN_DIR}")
print(f"Classes: {', '.join(CLASS_NAMES)}")
print(f"Device: {device}")
print(f"Batch Size: {BATCH_SIZE}, Epochs: {EPOCHS}")

# ============================================================================
# DATA LOADING
# ============================================================================

print(f"\n{'='*80}")
print("LOADING DATA")
print(f"{'='*80}")

# Transforms
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

val_test_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

# Load dataset
try:
    full_dataset = ImageFolder(root=str(TRAIN_DIR), transform=train_transforms)
    print(f"✓ Dataset loaded: {len(full_dataset)} images")
except Exception as e:
    print(f"✗ Error loading dataset: {e}")
    exit(1)

# Train/val split
train_size = int(len(full_dataset) * TRAIN_SPLIT)
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

# Apply transforms to val dataset
class TransformDataset:
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        if self.transform:
            if isinstance(img, torch.Tensor):
                img = transforms.ToPILImage()(img)
            img = self.transform(img)
        return img, label

train_dataset_final = TransformDataset(train_dataset, train_transforms)
val_dataset_final = TransformDataset(val_dataset, val_test_transforms)

# DataLoaders
train_loader = DataLoader(train_dataset_final, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset_final, batch_size=BATCH_SIZE, shuffle=False)

print(f"✓ Train: {len(train_dataset_final)}, Val: {len(val_dataset_final)}")

# ============================================================================
# CUSTOM CNN MODEL
# ============================================================================

class CustomCNN(nn.Module):
    def __init__(self, num_classes=5):
        super(CustomCNN, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(512)
        self.pool4 = nn.MaxPool2d(2, 2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.fc1 = nn.Linear(512, 256)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 128)
        self.dropout2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(128, num_classes)
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        x = self.relu(self.bn4(self.conv4(x)))
        x = self.pool4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.relu(self.fc1(x))
        x = self.dropout1(x)
        x = self.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return x

# ============================================================================
# MODEL TRAINING CLASS
# ============================================================================

class ModelTrainer:
    def __init__(self, model, train_loader, val_loader, device):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        self.history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for images, labels in tqdm(self.train_loader, desc='Train', leave=False):
            images, labels = images.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
        
        return total_loss / len(self.train_loader), 100 * correct / total
    
    def validate(self):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc='Val', leave=False):
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        return total_loss / len(self.val_loader), 100 * correct / total, np.array(all_labels), np.array(all_preds)
    
    def train(self, epochs):
        for epoch in range(epochs):
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc, _, _ = self.validate()
            
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        return self.history

# ============================================================================
# TRAINING
# ============================================================================

print(f"\n{'='*80}")
print("TRAINING MODELS")
print(f"{'='*80}")

# Train all models
models_dict = {
    'custom': CustomCNN(NUM_CLASSES).to(device),
    'resnet18': models.resnet18(pretrained=True).to(device),
    'mobilenetv2': models.mobilenet_v2(pretrained=True).to(device),
    'efficientnet': models.efficientnet_b0(pretrained=True).to(device)
}

# Adjust final layers
models_dict['resnet18'].fc = nn.Linear(models_dict['resnet18'].fc.in_features, NUM_CLASSES)
models_dict['mobilenetv2'].classifier[1] = nn.Linear(models_dict['mobilenetv2'].classifier[1].in_features, NUM_CLASSES)
models_dict['efficientnet'].classifier[1] = nn.Linear(models_dict['efficientnet'].classifier[1].in_features, NUM_CLASSES)

# Move to device
for model in models_dict.values():
    model = model.to(device)

# Train each model
training_histories = {}
predictions_dict = {}

for model_name, model in models_dict.items():
    print(f"\n{model_name.upper()}")
    print("-" * 80)
    
    model = model.to(device)
    trainer = ModelTrainer(model, train_loader, val_loader, device)
    history = trainer.train(EPOCHS)
    training_histories[model_name] = history
    
    # Get predictions
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc='Evaluation', leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    predictions_dict[model_name] = {'labels': np.array(all_labels), 'predictions': np.array(all_preds)}
    
    # Save model
    torch.save(model.state_dict(), RESULTS_DIR / f'{model_name}_model.pth')
    print(f"✓ Model saved")

# ============================================================================
# EVALUATION
# ============================================================================

print(f"\n{'='*80}")
print("EVALUATION METRICS")
print(f"{'='*80}")

results = {}
for model_name, pred_data in predictions_dict.items():
    y_true = pred_data['labels']
    y_pred = pred_data['predictions']
    
    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    
    results[model_name] = {
        'accuracy': accuracy,
        'precision': report['weighted avg']['precision'],
        'recall': report['weighted avg']['recall'],
        'f1-score': report['weighted avg']['f1-score']
    }
    
    print(f"\n{model_name.upper()}")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Precision: {results[model_name]['precision']:.4f}")
    print(f"  Recall: {results[model_name]['recall']:.4f}")
    print(f"  F1-Score: {results[model_name]['f1-score']:.4f}")

# Save results
results_df = pd.DataFrame(results).T
results_df.to_csv(RESULTS_DIR / 'results.csv')

print(f"\n{'='*80}")
print("✓ TRAINING COMPLETE")
print(f"{'='*80}")
print(f"Results saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    pass
