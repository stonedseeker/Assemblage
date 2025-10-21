"""
Test embedding generation to diagnose issues
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import config
from src.models.embedder import SemanticEmbedder

# Test with small batch
test_texts = [
    "This is a test review about delivery",
    "Another test about food quality",
    "Testing the app functionality"
]

print("🧪 Testing embedding generation...")
print(f"Batch size: {config.EMBEDDING_BATCH_SIZE}")

try:
    embedder = SemanticEmbedder(
        model_name=config.EMBEDDING_MODEL,
        batch_size=config.EMBEDDING_BATCH_SIZE,
        use_gpu=False
    )
    
    print("\nModel loaded successfully")
    print("Generating embeddings for 3 test texts...")
    
    embeddings = embedder.encode_batch(test_texts, show_progress=True)
    
    print(f"SUCCESS! Generated embeddings with shape: {embeddings.shape}")
    print(f"   Expected: (3, 384)")
    print(f"   Got: {embeddings.shape}")
    
    if embeddings.shape == (3, 384):
        print("\nEmbedding generation works! Your main pipeline should work now.")
    else:
        print(f"\nShape mismatch - expected (3, 384), got {embeddings.shape}")

except Exception as e:
    print(f"\nTEST FAILED!")
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
    
    print("\n💡 LIKELY ISSUES:")
    print("1. Out of memory - reduce batch size")
    print("2. NumPy/Torch incompatibility - reinstall versions")
    print("3. Corrupted model cache - delete .cache folder")