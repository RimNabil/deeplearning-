"""
Part I - MLP et ingénierie PyTorch
Classification supervisée sur données tabulaires avec perceptron multi-couche (MLP)
Dataset: Breast Cancer Wisconsin
"""
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Check device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Create reports directory
os.makedirs('reports', exist_ok=True)

print("=" * 60)
print("PART I: MLP et ingénierie PyTorch")
print("=" * 60)

# Load Breast Cancer dataset
breast_cancer = load_breast_cancer()
X = breast_cancer.data
y = breast_cancer.target
feature_names = breast_cancer.feature_names
target_names = breast_cancer.target_names

print(f"\nDataset shape: {X.shape}")
print(f"Number of features: {len(feature_names)}")
print(f"Classes: {target_names}")
print(f"Class distribution: {np.bincount(y)}")

# Split data into train/validation/test (70%/15%/15%)
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp)

print(f"\nTraining set: {X_train.shape}")
print(f"Validation set: {X_val.shape}")
print(f"Test set: {X_test.shape}")

# Normalize the data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Convert to PyTorch tensors
X_train_tensor = torch.FloatTensor(X_train_scaled).to(device)
y_train_tensor = torch.LongTensor(y_train).to(device)
X_val_tensor = torch.FloatTensor(X_val_scaled).to(device)
y_val_tensor = torch.LongTensor(y_val).to(device)
X_test_tensor = torch.FloatTensor(X_test_scaled).to(device)
y_test_tensor = torch.LongTensor(y_test).to(device)

print(f"\nTraining tensor shape: {X_train_tensor.shape}")
print(f"Data type: {X_train_tensor.dtype}")

# MLP using custom class
class MLPCustom(nn.Module):
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size, dropout_rate=0.2):
        super(MLPCustom, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size1)
        self.fc2 = nn.Linear(hidden_size1, hidden_size2)
        self.fc3 = nn.Linear(hidden_size2, output_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc3(x)
        return x

# Initialize model
input_size = X_train.shape[1]
hidden_size1 = 64
hidden_size2 = 32
output_size = len(target_names)

model = MLPCustom(input_size, hidden_size1, hidden_size2, output_size).to(device)
print(f"\nModel architecture:\n{model}")

# Inspect parameters
print("\nModel parameters (named_parameters):")
for name, param in model.named_parameters():
    print(f"  {name}: shape {param.shape}, requires_grad {param.requires_grad}")

# Function to apply different initialization strategies
def initialize_weights(model, strategy='default'):
    if strategy == 'gaussian':
        for name, param in model.named_parameters():
            if 'weight' in name:
                nn.init.normal_(param, mean=0.0, std=0.01)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
    elif strategy == 'constant':
        for name, param in model.named_parameters():
            if 'weight' in name:
                nn.init.constant_(param, 0.01)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
    elif strategy == 'xavier':
        for name, param in model.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)

# Initialize with Xavier
initialize_weights(model, 'xavier')
print("\nModel initialized with Xavier initialization")

# Training function
def train_model(model, X_train, y_train, X_val, y_val, num_epochs=100, batch_size=32, learning_rate=0.001):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        correct = 0
        total = 0
        
        # Mini-batch training
        for i in range(0, len(X_train), batch_size):
            batch_X = X_train[i:i+batch_size]
            batch_y = y_train[i:i+batch_size]
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val)
            val_loss = criterion(val_outputs, y_val)
            _, val_predicted = torch.max(val_outputs.data, 1)
            val_accuracy = (val_predicted == y_val).float().mean().item()
        
        train_loss = epoch_loss / (len(X_train) / batch_size)
        train_accuracy = correct / total
        
        train_losses.append(train_loss)
        val_losses.append(val_loss.item())
        train_accuracies.append(train_accuracy)
        val_accuracies.append(val_accuracy)
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss.item():.4f}, Train Acc: {train_accuracy:.4f}, Val Acc: {val_accuracy:.4f}')
    
    return model, train_losses, val_losses, train_accuracies, val_accuracies

# Train the model
print("\nTraining model...")
model, train_losses, val_losses, train_accuracies, val_accuracies = train_model(
    model, X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor,
    num_epochs=100, batch_size=32, learning_rate=0.001
)

# Save the model
torch.save(model.state_dict(), 'part1_mlp/best_model.pth')
print("\nModel saved to part1_mlp/best_model.pth")

# Plot training curves
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(train_losses, label='Train Loss')
axes[0].plot(val_losses, label='Validation Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('Training and Validation Loss')
axes[0].legend()
axes[0].grid(True)

axes[1].plot(train_accuracies, label='Train Accuracy')
axes[1].plot(val_accuracies, label='Validation Accuracy')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
axes[1].set_title('Training and Validation Accuracy')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig('reports/part1_training_curves.png', dpi=300, bbox_inches='tight')
print("Training curves saved to reports/part1_training_curves.png")
plt.close()

# Evaluate on test set
model.eval()
with torch.no_grad():
    test_outputs = model(X_test_tensor)
    _, test_predicted = torch.max(test_outputs.data, 1)
    test_predicted = test_predicted.cpu().numpy()
    y_test_np = y_test_tensor.cpu().numpy()

# Calculate metrics
accuracy = accuracy_score(y_test_np, test_predicted)
precision = precision_score(y_test_np, test_predicted)
recall = recall_score(y_test_np, test_predicted)
f1 = f1_score(y_test_np, test_predicted)
conf_matrix = confusion_matrix(y_test_np, test_predicted)

print(f"\n{'='*60}")
print("TEST RESULTS")
print(f"{'='*60}")
print(f"Test Accuracy: {accuracy:.4f}")
print(f"Test Precision: {precision:.4f}")
print(f"Test Recall: {recall:.4f}")
print(f"Test F1-score: {f1:.4f}")

# Plot confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_names, yticklabels=target_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - Test Set')
plt.savefig('reports/part1_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("Confusion matrix saved to reports/part1_confusion_matrix.png")
plt.close()

print("\nPart I completed successfully!")
