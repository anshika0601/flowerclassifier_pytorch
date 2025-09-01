
import os
import torch
import torchvision
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, Subset
import numpy as np
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.optim as optim
from torchvision import models

# Define paths and parameters
data_dir = 'flowers'
IMG_HEIGHT = 180
IMG_WIDTH = 180
BATCH_SIZE = 32

# Data transformations
transform = transforms.Compose([
    transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Load the full dataset
full_dataset = datasets.ImageFolder(data_dir, transform=transform)

# Get class names
class_names = full_dataset.classes
print(f"Class names: {class_names}")

# Create a dictionary to store indices for each class
class_indices = {class_name: [] for class_name in class_names}
for idx, (_, label) in enumerate(full_dataset):
    class_indices[class_names[label]].append(idx)

# Select a subset of 100 images from each class
subset_indices = []
for class_name in class_names:
    indices = class_indices[class_name]
    # Ensure we don't try to select more images than available
    num_samples = min(100, len(indices))
    subset_indices.extend(np.random.choice(indices, num_samples, replace=False))

# Create the subset dataset
subset_dataset = Subset(full_dataset, subset_indices)

# Split the subset dataset into training and validation sets
train_size = int(0.8 * len(subset_dataset))
val_size = len(subset_dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(subset_dataset, [train_size, val_size])

# Create DataLoaders
train_ds = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_ds = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Model definition
def create_model(num_classes):
    model = models.mobilenet_v2(pretrained=True)
    for param in model.parameters():
        param.requires_grad = False
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model

num_classes = len(class_names)
model = create_model(num_classes)

# Loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=0.001)

# Check for GPU availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Training loop
num_epochs = 5

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for inputs, labels in train_ds:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {running_loss/len(train_ds)}")

    # Validation loop
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in val_ds:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f"Validation Accuracy: {100 * correct / total}%")

import matplotlib.pyplot as plt
import numpy as np
def imshow(inp, title=None):
    inp = inp.numpy().transpose((1, 2, 0))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    inp = std * inp + mean  # unnormalize
    inp = np.clip(inp, 0, 1)
    plt.imshow(inp)
    if title:
        plt.title(title)
    plt.axis("off")

# Show some predictions
inputs, labels = next(iter(val_ds))
inputs, labels = inputs.to(device), labels.to(device)
outputs = model(inputs)
_, preds = torch.max(outputs, 1)

plt.figure(figsize=(12, 8))
for i in range(6):
    ax = plt.subplot(2, 3, i+1)
    imshow(inputs[i].cpu(), title=f"Pred: {class_names[preds[i]]}\nTrue: {class_names[labels[i]]}")
plt.show()
