"""
Keyword Extraction Agent - Extracts representative keywords from topic clusters
Uses KeyBERT + c-TF-IDF for better keyword quality with timeout protection
"""
import numpy as np
from keybert import KeyBERT
from sklearn.feature_extraction.text import CountVectorizer
from typing import List, Dict
import pandas as pd
from functools import wraps
import signal
import threading

class TimeoutError(Exception):
    """Raised when operation times out"""
    pass

def timeout(seconds):
    """
    Decorator to add timeout to functions
    Uses threading for cross-platform compatibility (Windows safe)
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            result = [TimeoutError(f"Function call timed out after {seconds} seconds")]
            
            def target():
                try:
                    result[0] = func(*args, **kwargs)
                except Exception as e:
                    result[0] = e
            
            thread = threading.Thread(target=target)
            thread.daemon = True
            thread.start()
            thread.join(seconds)
            
            if thread.is_alive():
                # Thread is still running - timeout occurred
                raise TimeoutError(f"Function call timed out after {seconds} seconds")
            
            if isinstance(result[0], Exception):
                raise result[0]
            
            return result[0]
        
        return wrapper
    return decorator

class KeywordAgent:
    """
    Agent responsible for extracting meaningful keywords from topic clusters
    Combines KeyBERT (semantic) with c-TF-IDF (class-based)
    """
    
    def __init__(self, top_n: int = 5, ngram_range: tuple = (1, 3), 
                 timeout_seconds: int = 180):
        """
        Args:
            top_n: Number of keywords to extract per topic
            ngram_range: N-gram range for keyphrases
            timeout_seconds: Maximum time for KeyBERT per cluster (default: 180s = 3 min)
        """
        self.top_n = top_n
        self.ngram_range = ngram_range
        self.timeout_seconds = timeout_seconds
        self.keybert_model = None
        
        # Statistics
        self.keybert_success = 0
        self.keybert_failures = 0
        self.timeout_count = 0
    
    def initialize(self, embedding_model):
        """Initialize with the same embedding model for consistency"""
        self.keybert_model = KeyBERT(model=embedding_model)
    
    def extract_keywords_from_cluster(self, reviews: List[str], 
                                     cluster_embedding: np.ndarray) -> List[str]:
        """
        Extract representative keywords for a topic cluster with timeout protection
        
        Args:
            reviews: List of review texts in this cluster
            cluster_embedding: Centroid embedding of the cluster
            
        Returns:
            List of top keywords
        """
        if not reviews:
            return []
        
        cluster_size = len(reviews)
        
        # For very large clusters (>5000 reviews), skip KeyBERT and use c-TF-IDF directly
        if cluster_size > 5000:
            print(f"Large cluster ({cluster_size} reviews) - using c-TF-IDF directly")
            return self._fallback_ctfidf(reviews)
        
        # Try KeyBERT with timeout
        try:
            keywords = self._extract_with_timeout(reviews)
            self.keybert_success += 1
            return keywords
            
        except TimeoutError:
            self.timeout_count += 1
            print(f"KeyBERT timed out after {self.timeout_seconds}s for cluster with {cluster_size} reviews, falling back to c-TF-IDF")
            return self._fallback_ctfidf(reviews)
            
        except MemoryError as e:
            self.keybert_failures += 1
            print(f"KeyBERT memory error for cluster with {cluster_size} reviews: {e}, falling back to c-TF-IDF")
            return self._fallback_ctfidf(reviews)
            
        except Exception as e:
            self.keybert_failures += 1
            print(f"KeyBERT failed for cluster with {cluster_size} reviews: {e}, falling back to c-TF-IDF")
            return self._fallback_ctfidf(reviews)
    
    @timeout(180)  # 3 minutes timeout
    def _extract_with_timeout(self, reviews: List[str]) -> List[str]:
        """
        KeyBERT extraction with timeout protection
        This method will be wrapped with timeout decorator
        """
        # Combine all reviews in cluster
        cluster_text = " ".join(reviews)
        
        # For large text, sample reviews to reduce memory
        if len(reviews) > 2000:
            import random
            sampled_reviews = random.sample(reviews, 2000)
            cluster_text = " ".join(sampled_reviews)
            print(f"Sampled 2000/{len(reviews)} reviews for keyword extraction")
        
        # Extract keywords using KeyBERT (semantic similarity)
        keywords = self.keybert_model.extract_keywords(
            cluster_text,
            keyphrase_ngram_range=self.ngram_range,
            stop_words='english',
            top_n=self.top_n * 2,  # Extract more, then filter
            use_mmr=True,  # Maximal Marginal Relevance for diversity
            diversity=0.7
        )
        
        # Extract keyword strings only
        keyword_list = [kw[0] for kw in keywords][:self.top_n]
        
        return keyword_list
    
    def _fallback_ctfidf(self, reviews: List[str]) -> List[str]:
        """
        Fallback method using class-based TF-IDF
        More robust but less semantic than KeyBERT
        Fast and memory-efficient
        """
        # Sample if too many reviews
        if len(reviews) > 5000:
            import random
            reviews = random.sample(reviews, 5000)
        
        vectorizer = CountVectorizer(
            max_features=100,
            ngram_range=self.ngram_range,
            stop_words='english',
            min_df=2,
            max_df=0.95  # Ignore very common terms
        )
        
        try:
            X = vectorizer.fit_transform(reviews)
            
            # Get feature names and their frequencies
            feature_names = vectorizer.get_feature_names_out()
            frequencies = np.asarray(X.sum(axis=0)).ravel()
            
            # Sort by frequency
            top_indices = frequencies.argsort()[-self.top_n:][::-1]
            keywords = [feature_names[i] for i in top_indices]
            
            return keywords
            
        except Exception as e:
            print(f"⚠️  c-TF-IDF also failed: {e}, using simple frequency count")
            # Ultimate fallback: most common words
            from collections import Counter
            import re
            
            # Clean and tokenize
            all_words = []
            for review in reviews[:1000]:  # Sample first 1000
                # Simple tokenization
                words = re.findall(r'\b[a-z]{3,}\b', review.lower())
                all_words.extend(words)
            
            # Remove common stop words manually
            stop_words = {'the', 'and', 'for', 'not', 'but', 'with', 'this', 'that', 
                         'was', 'are', 'have', 'has', 'had', 'been', 'will', 'can',
                         'from', 'they', 'were', 'would', 'there', 'their', 'what',
                         'when', 'make', 'which', 'like', 'time', 'just', 'know'}
            
            filtered_words = [w for w in all_words if w not in stop_words]
            
            # Get most common
            common_words = [word for word, _ in Counter(filtered_words).most_common(self.top_n)]
            return common_words if common_words else ['feedback', 'review', 'service']
    
    def compute_keyword_overlap(self, keywords1: List[str], 
                               keywords2: List[str]) -> float:
        """
        Compute Jaccard similarity between two keyword sets
        
        Returns:
            Overlap score (0-1)
        """
        if not keywords1 or not keywords2:
            return 0.0
        
        set1 = set(keywords1)
        set2 = set(keywords2)
        
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        
        return intersection / union if union > 0 else 0.0
    
    def get_statistics(self) -> Dict:
        """Get extraction statistics"""
        total = self.keybert_success + self.keybert_failures + self.timeout_count
        
        return {
            'total_clusters': total,
            'keybert_success': self.keybert_success,
            'keybert_failures': self.keybert_failures,
            'timeout_count': self.timeout_count,
            'success_rate': self.keybert_success / total if total > 0 else 0
        }



# import numpy as np
# from keybert import KeyBERT
# from sklearn.feature_extraction.text import CountVectorizer
# from typing import List, Dict
# import pandas as pd

# class KeywordAgent:
    
#     def __init__(self, top_n: int = 5, ngram_range: tuple = (1, 3)):
#         """
#         Args:
#             top_n: Number of keywords to extract per topic
#             ngram_range: N-gram range for keyphrases
#         """
#         self.top_n = top_n
#         self.ngram_range = ngram_range
#         self.keybert_model = None
    
#     def initialize(self, embedding_model):
#         """Initialize with the same embedding model for consistency"""
#         self.keybert_model = KeyBERT(model=embedding_model)

#     def extract_keywords_from_cluster(self, reviews: List[str], 
#                                      cluster_embedding: np.ndarray) -> List[str]:
#         """
#         Extract representative keywords for a topic cluster
        
#         Args:
#             reviews: List of review texts in this cluster
#             cluster_embedding: Centroid embedding of the cluster
            
#         Returns:
#             List of top keywords
#         """
#         if not reviews:
#             return []
        
#         # Combine all reviews in cluster
#         cluster_text = " ".join(reviews)
        
#         # Extract keywords using KeyBERT (semantic similarity)
#         try:
#             keywords = self.keybert_model.extract_keywords(
#                 cluster_text,
#                 keyphrase_ngram_range=self.ngram_range,
#                 stop_words='english',
#                 top_n=self.top_n * 2,  # Extract more, then filter
#                 use_mmr=True,  # Maximal Marginal Relevance for diversity
#                 diversity=0.7
#             )
            
#             # Extract keyword strings only
#             keyword_list = [kw[0] for kw in keywords][:self.top_n]
            
#         except Exception as e:
#             print(f"KeyBERT failed: {e}, falling back to c-TF-IDF")
#             keyword_list = self._fallback_ctfidf(reviews)
        
#         return keyword_list
    
#     def _fallback_ctfidf(self, reviews: List[str]) -> List[str]:
#         """
#         Fallback method using class-based TF-IDF
#         More robust but less semantic than KeyBERT
#         """
#         vectorizer = CountVectorizer(
#             max_features=100,
#             ngram_range=self.ngram_range,
#             stop_words='english',
#             min_df=2
#         )
        
#         try:
#             X = vectorizer.fit_transform(reviews)
            
#             # Get feature names and their frequencies
#             feature_names = vectorizer.get_feature_names_out()
#             frequencies = np.asarray(X.sum(axis=0)).ravel()
            
#             # Sort by frequency
#             top_indices = frequencies.argsort()[-self.top_n:][::-1]
#             keywords = [feature_names[i] for i in top_indices]
            
#             return keywords
#         except:
#             # Ultimate fallback: most common words
#             from collections import Counter
#             all_words = " ".join(reviews).lower().split()
#             common_words = [word for word, _ in Counter(all_words).most_common(self.top_n)]
#             return common_words
    
#     def compute_keyword_overlap(self, keywords1: List[str], 
#                                keywords2: List[str]) -> float:
#         """
#         Compute Jaccard similarity between two keyword sets
        
#         Returns:
#             Overlap score (0-1)
#         """
#         if not keywords1 or not keywords2:
#             return 0.0
        
#         set1 = set(keywords1)
#         set2 = set(keywords2)
        
#         intersection = len(set1 & set2)
#         union = len(set1 | set2)
        
#         return intersection / union if union > 0 else 0.0