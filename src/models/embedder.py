"""
Semantic Embedding Generator with better error handling
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List
import torch
from tqdm import tqdm
import sys

class SemanticEmbedder:
    """Generate semantic embeddings for text"""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 batch_size: int = 512, use_gpu: bool = False):
        """
        Initialize embedding model
        
        Args:
            model_name: HuggingFace model identifier
            batch_size: Number of texts to process at once
            use_gpu: Use CUDA if available
        """
        self.model_name = model_name
        self.batch_size = batch_size
        
        # Set device
        if use_gpu and torch.cuda.is_available():
            self.device = "cuda"
            print(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            self.device = "cpu"
            print("💻 Using CPU for embeddings")
        
        # Load model
        print(f"📥 Loading embedding model: {model_name}...")
        try:
            self.model = SentenceTransformer(model_name, device=self.device)
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            sys.exit(1)
        
        # Get embedding dimension
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"✅ Model loaded | Embedding dim: {self.embedding_dim}")
    
    def encode_batch(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """
        Generate embeddings for batch of texts with error handling
        
        Args:
            texts: List of text strings
            show_progress: Show progress bar
            
        Returns:
            numpy array of shape (n_texts, embedding_dim)
        """
        if not texts:
            return np.array([])
        
        try:
            print(f"🔄 Encoding {len(texts)} texts in batches of {self.batch_size}...")
            
            # Encode with batching
            embeddings = self.model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
                normalize_embeddings=True  # L2 normalization for cosine similarity
            )
            
            return embeddings
            
        except MemoryError as e:
            print(f"\n❌ MEMORY ERROR: Out of RAM!")
            print(f"💡 Solution: Reduce batch size in config.py")
            print(f"   Current: EMBEDDING_BATCH_SIZE = {self.batch_size}")
            print(f"   Try: EMBEDDING_BATCH_SIZE = 128")
            sys.exit(1)
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"\n❌ OUT OF MEMORY ERROR!")
                print(f"💡 Solution: Reduce batch size in config.py")
                print(f"   Current: EMBEDDING_BATCH_SIZE = {self.batch_size}")
                print(f"   Try: EMBEDDING_BATCH_SIZE = 128")
                sys.exit(1)
            else:
                print(f"\n❌ RUNTIME ERROR: {e}")
                import traceback
                traceback.print_exc()
                sys.exit(1)
                
        except Exception as e:
            print(f"\n❌ UNEXPECTED ERROR during encoding: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
    
    def encode_single(self, text: str) -> np.ndarray:
        """Encode single text"""
        try:
            embedding = self.model.encode(
                [text],
                convert_to_numpy=True,
                normalize_embeddings=True
            )
            return embedding[0]
        except Exception as e:
            print(f"❌ Error encoding single text: {e}")
            return np.zeros(self.embedding_dim)
    
    def compute_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Compute cosine similarity between two embeddings"""
        # Since embeddings are L2 normalized, dot product = cosine similarity
        return float(np.dot(emb1, emb2))
    
    def compute_similarity_matrix(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Compute pairwise similarity matrix
        
        Args:
            embeddings: Array of shape (n, embedding_dim)
            
        Returns:
            Similarity matrix of shape (n, n)
        """
        # For normalized embeddings: similarity = embeddings @ embeddings.T
        return embeddings @ embeddings.T


# import numpy as np
# from sentence_transformers import SentenceTransformer
# from typing import List
# import torch
# from tqdm import tqdm

# class SemanticEmbedder:
#     """Generate semantic embeddings for text"""
    
#     def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
#                  batch_size: int = 512, use_gpu: bool = False):
#         """
#         Initialize embedding model
        
#         Args:
#             model_name: HuggingFace model identifier
#             batch_size: Number of texts to process at once
#             use_gpu: Use CUDA if available
#         """
#         self.model_name = model_name
#         self.batch_size = batch_size
        
#         # Set device
#         if use_gpu and torch.cuda.is_available():
#             self.device = "cuda"
#             print(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")
#         else:
#             self.device = "cpu"
#             print("💻 Using CPU for embeddings")
        
#         # Load model
#         print(f"📥 Loading embedding model: {model_name}...")
#         self.model = SentenceTransformer(model_name, device=self.device)
        
#         # Get embedding dimension
#         self.embedding_dim = self.model.get_sentence_embedding_dimension()
#         print(f"✅ Model loaded | Embedding dim: {self.embedding_dim}")
    
#     def encode_batch(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
#         """
#         Generate embeddings for batch of texts
        
#         Args:
#             texts: List of text strings
#             show_progress: Show progress bar
            
#         Returns:
#             numpy array of shape (n_texts, embedding_dim)
#         """
#         if not texts:
#             return np.array([])
        
#         # Encode with batching
#         embeddings = self.model.encode(
#             texts,
#             batch_size=self.batch_size,
#             show_progress_bar=show_progress,
#             convert_to_numpy=True,
#             normalize_embeddings=True  # L2 normalization for cosine similarity
#         )
        
#         return embeddings
    
#     def encode_single(self, text: str) -> np.ndarray:
#         """Encode single text"""
#         embedding = self.model.encode(
#             [text],
#             convert_to_numpy=True,
#             normalize_embeddings=True
#         )
#         return embedding[0]
    
#     def compute_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
#         """Compute cosine similarity between two embeddings"""
#         # Since embeddings are L2 normalized, dot product = cosine similarity
#         return float(np.dot(emb1, emb2))
    
#     def compute_similarity_matrix(self, embeddings: np.ndarray) -> np.ndarray:
#         """
#         Compute pairwise similarity matrix
        
#         Args:
#             embeddings: Array of shape (n, embedding_dim)
            
#         Returns:
#             Similarity matrix of shape (n, n)
#         """
#         # For normalized embeddings: similarity = embeddings @ embeddings.T
#         return embeddings @ embeddings.T