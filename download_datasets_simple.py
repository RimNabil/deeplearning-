"""
Download datasets for Parts II and III using built-in PyTorch loaders
"""
import torch
import torchvision
import torchvision.transforms as transforms
from torchtext.datasets import IMDB
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator
import os

print("=" * 60)
print("Downloading CIFAR-10 for Part II")
print("=" * 60)

# Download CIFAR-10 using torchvision
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

try:
    trainset = torchvision.datasets.CIFAR10(root='data/part2_images', train=True,
                                            download=True, transform=transform)
    testset = torchvision.datasets.CIFAR10(root='data/part2_images', train=False,
                                           download=True, transform=transform)
    print(f"✓ CIFAR-10 downloaded successfully")
    print(f"  Training samples: {len(trainset)}")
    print(f"  Test samples: {len(testset)}")
    print(f"  Classes: {trainset.classes}")
except Exception as e:
    print(f"✗ CIFAR-10 download failed: {e}")

print()
print("=" * 60)
print("Downloading IMDB for Part III")
print("=" * 60)

# Download IMDB using torchtext
try:
    # Download IMDB dataset
    train_iter = IMDB(split='train')
    test_iter = IMDB(split='test')
    
    # Build vocabulary
    tokenizer = get_tokenizer('basic_english')
    
    def yield_tokens(data_iter):
        for _, text in data_iter:
            yield tokenizer(text)
    
    vocab = build_vocab_from_iterator(yield_tokens(train_iter), specials=['<unk>', '<pad>', '<bos>', '<eos>'])
    vocab.set_default_index(vocab['<unk>'])
    
    print(f"✓ IMDB downloaded successfully")
    print(f"  Vocabulary size: {len(vocab)}")
    print(f"  Training samples: {len(list(train_iter))}")
    print(f"  Test samples: {len(list(test_iter))}")
    
except Exception as e:
    print(f"✗ IMDB download failed: {e}")
    print("  Note: IMDB will be downloaded automatically when running the Part III script")

print()
print("=" * 60)
print("Dataset download process completed")
print("=" * 60)
