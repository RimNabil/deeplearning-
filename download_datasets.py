"""
Download and prepare datasets for the Deep Learning project
Compatible with torchtext 0.6.0
"""
import os
import numpy as np
from sklearn.datasets import load_breast_cancer
import torch
import torchvision
import torchvision.transforms as transforms
import pandas as pd

# Create directories
os.makedirs('data/part1_tabular', exist_ok=True)
os.makedirs('data/part2_images', exist_ok=True)
os.makedirs('data/part3_text', exist_ok=True)

print("=" * 60)
print("PART I: Downloading Breast Cancer Wisconsin Dataset")
print("=" * 60)

# Load Breast Cancer dataset from scikit-learn
breast_cancer = load_breast_cancer()
X = breast_cancer.data
y = breast_cancer.target
feature_names = breast_cancer.feature_names
target_names = breast_cancer.target_names

# Create DataFrame
df = pd.DataFrame(X, columns=feature_names)
df['target'] = y
df['target_name'] = df['target'].map({0: target_names[0], 1: target_names[1]})

# Save to CSV
df.to_csv('data/part1_tabular/breast_cancer.csv', index=False)
print(f"✓ Breast Cancer dataset saved to data/part1_tabular/breast_cancer.csv")
print(f"  Shape: {df.shape}")
print(f"  Features: {len(feature_names)}")
print(f"  Classes: {target_names}")
print()

print("=" * 60)
print("PART II: Downloading CIFAR-10 Dataset")
print("=" * 60)

# Define transforms
transform_train = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Download CIFAR-10
trainset = torchvision.datasets.CIFAR10(root='data/part2_images', train=True,
                                        download=True, transform=transform_train)
testset = torchvision.datasets.CIFAR10(root='data/part2_images', train=False,
                                       download=True, transform=transform_test)

print(f"✓ CIFAR-10 dataset saved to data/part2_images/")
print(f"  Training samples: {len(trainset)}")
print(f"  Test samples: {len(testset)}")
print(f"  Classes: {trainset.classes}")
print(f"  Image shape: {trainset[0][0].shape}")
print()

print("=" * 60)
print("PART III: Downloading IMDB Dataset")
print("=" * 60)

# Use tensorflow datasets for IMDB instead (more reliable)
try:
    import tensorflow as tf
    import tensorflow_datasets as tfds
    
    # Download IMDB dataset
    (train_data, test_data), info = tfds.load('imdb_reviews',
                                              split=['train', 'test'],
                                              with_info=True,
                                              as_supervised=True)
    
    # Convert to pandas for easier handling
    train_texts = []
    train_labels = []
    for text, label in tfds.as_numpy(train_data):
        train_texts.append(text.decode('utf-8'))
        train_labels.append(int(label))
    
    test_texts = []
    test_labels = []
    for text, label in tfds.as_numpy(test_data):
        test_texts.append(text.decode('utf-8'))
        test_labels.append(int(label))
    
    # Create DataFrames
    train_df = pd.DataFrame({'text': train_texts, 'label': train_labels})
    test_df = pd.DataFrame({'text': test_texts, 'label': test_labels})
    
    # Save to CSV
    train_df.to_csv('data/part3_text/imdb_train.csv', index=False)
    test_df.to_csv('data/part3_text/imdb_test.csv', index=False)
    
    print(f"✓ IMDB dataset saved to data/part3_text/")
    print(f"  Training samples: {len(train_df)}")
    print(f"  Test samples: {len(test_df)}")
    print(f"  Classes: {info.features['label'].names}")
    
except ImportError:
    print("⚠ TensorFlow not installed. Using alternative approach...")
    # Download IMDB from URL directly
    import urllib.request
    import zipfile
    
    # IMDB dataset URL (simplified version)
    url = "https://raw.githubusercontent.com/ai-society/imdb-dataset/master/IMDB%20Dataset.csv"
    
    try:
        urllib.request.urlretrieve(url, 'data/part3_text/imdb.csv')
        print(f"✓ IMDB dataset downloaded to data/part3_text/imdb.csv")
    except:
        print("⚠ Could not download IMDB dataset. Will use built-in torchtext in the notebook.")

print()
print("=" * 60)
print("Datasets downloaded successfully!")
print("=" * 60)
