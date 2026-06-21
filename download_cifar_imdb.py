"""
Download CIFAR-10 and IMDB datasets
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

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

try:
    print("Downloading CIFAR-10 training set...")
    trainset = torchvision.datasets.CIFAR10(root='data/part2_images', train=True,
                                            download=True, transform=transform)
    print(f"✓ CIFAR-10 training set downloaded: {len(trainset)} samples")
    
    print("Downloading CIFAR-10 test set...")
    testset = torchvision.datasets.CIFAR10(root='data/part2_images', train=False,
                                           download=True, transform=transform)
    print(f"✓ CIFAR-10 test set downloaded: {len(testset)} samples")
    print(f"  Classes: {trainset.classes}")
except Exception as e:
    print(f"✗ CIFAR-10 download failed: {e}")

print()
print("=" * 60)
print("Downloading IMDB for Part III")
print("=" * 60)

try:
    print("Downloading IMDB training set...")
    train_iter = IMDB(split='train')
    train_list = list(train_iter)
    print(f"✓ IMDB training set downloaded: {len(train_list)} samples")
    
    print("Downloading IMDB test set...")
    test_iter = IMDB(split='test')
    test_list = list(test_iter)
    print(f"✓ IMDB test set downloaded: {len(test_list)} samples")
    
    # Build vocabulary
    tokenizer = get_tokenizer('basic_english')
    
    def yield_tokens(data_iter):
        for _, text in data_iter:
            yield tokenizer(text)
    
    vocab = build_vocab_from_iterator(yield_tokens(train_list), specials=['<unk>', '<pad>', '<bos>', '<eos>'])
    vocab.set_default_index(vocab['<unk>'])
    
    print(f"  Vocabulary size: {len(vocab)}")
    
except Exception as e:
    print(f"✗ IMDB download failed: {e}")
    print("  Note: IMDB will be downloaded automatically when running the Part III script")

print()
print("=" * 60)
print("Dataset download process completed")
print("=" * 60)
