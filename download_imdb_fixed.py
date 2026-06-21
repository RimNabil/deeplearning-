"""
Download IMDB dataset using the correct torchtext API
"""
import torch
from torchtext.datasets import IMDB
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator
import os

print("=" * 60)
print("Downloading IMDB for Part III")
print("=" * 60)

try:
    # Try the new torchtext API (version 0.12+)
    print("Attempting download with new torchtext API...")
    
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
    print(f"✗ IMDB download failed with new API: {e}")
    
    # Try the old torchtext API (version 0.9-0.11)
    try:
        print("\nAttempting download with old torchtext API...")
        from torchtext.legacy import datasets
        
        TEXT = datasets.IMDB(root='data/part3_text', split='train')
        print(f"✓ IMDB downloaded successfully with legacy API")
        print(f"  Training samples: {len(TEXT)}")
        
    except Exception as e2:
        print(f"✗ IMDB download failed with legacy API: {e2}")
        
        # Final fallback: use TensorFlow datasets
        try:
            print("\nAttempting download with TensorFlow datasets...")
            import tensorflow_datasets as tfds
            
            # Download IMDB dataset
            ds_train, ds_test = tfds.load('imdb_reviews', split=['train', 'test'], 
                                           data_dir='data/part3_text/tfds',
                                           as_supervised=True)
            
            print(f"✓ IMDB downloaded successfully via TensorFlow datasets")
            print(f"  Training samples: {len(list(ds_train))}")
            print(f"  Test samples: {len(list(ds_test))}")
            
        except Exception as e3:
            print(f"✗ IMDB download failed with TensorFlow: {e3}")
            print("\nNote: IMDB dataset could not be downloaded due to network/API issues.")
            print("The Part III script uses synthetic data which works without download.")

print()
print("=" * 60)
print("IMDB download process completed")
print("=" * 60)
