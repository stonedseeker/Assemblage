import numpy as np
from keybert import KeyBERT
from sklearn.feature_extraction.text import CountVectorizer
from typing import List, Dict
import pandas as pd

class KeywordAgent:
    
    def __init__(self, top_n: int = 5, ngram_range: tuple = (1, 3)):
        """
        Args:
            top_n: Number of keywords to extract per topic
            ngram_range: N-gram range for keyphrases
        """
        self.top_n = top_n
        self.ngram_range = ngram_range
        self.keybert_model = None
    
    def initialize(self, embedding_model):
        """Initialize with the same embedding model for consistency"""
        self.keybert_model = KeyBERT(model=embedding_model)

    def extract_keywords_from_cluster(self, reviews: List[str], 
                                     cluster_embedding: np.ndarray) -> List[str]:
        """
        Extract representative keywords for a topic cluster
        
        Args:
            reviews: List of review texts in this cluster
            cluster_embedding: Centroid embedding of the cluster
            
        Returns:
            List of top keywords
        """
        if not reviews:
            return []
        
        # Combine all reviews in cluster
        cluster_text = " ".join(reviews)
        
        # Extract keywords using KeyBERT (semantic similarity)
        try:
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
            
        except Exception as e:
            print(f"KeyBERT failed: {e}, falling back to c-TF-IDF")
            keyword_list = self._fallback_ctfidf(reviews)
        
        return keyword_list
    
    def _fallback_ctfidf(self, reviews: List[str]) -> List[str]:
        """
        Fallback method using class-based TF-IDF
        More robust but less semantic than KeyBERT
        """
        vectorizer = CountVectorizer(
            max_features=100,
            ngram_range=self.ngram_range,
            stop_words='english',
            min_df=2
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
        except:
            # Ultimate fallback: most common words
            from collections import Counter
            all_words = " ".join(reviews).lower().split()
            common_words = [word for word, _ in Counter(all_words).most_common(self.top_n)]
            return common_words
    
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