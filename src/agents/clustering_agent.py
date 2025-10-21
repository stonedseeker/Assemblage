import numpy as np
from hdbscan import HDBSCAN
from typing import Tuple, List
from sklearn.preprocessing import StandardScaler

class ClusteringAgent:
    
    def __init__(self, min_cluster_size: int = 15, min_samples: int = 5,
                 cluster_selection_epsilon: float = 0.0):
        """
        Args:
            min_cluster_size: Minimum reviews to form a topic
            min_samples: Core point threshold for density
            cluster_selection_epsilon: Distance threshold (0 = no threshold)
        """
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.cluster_selection_epsilon = cluster_selection_epsilon
        
        self.clusterer = None
        self.n_clusters = 0
        self.noise_count = 0
    
    def discover_clusters(self, embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Discover topic clusters from embeddings
        
        Args:
            embeddings: Array of shape (n_reviews, embedding_dim)
            
        Returns:
            labels: Cluster assignment for each review (-1 = noise)
            probabilities: Cluster membership probabilities
        """
        print(f"\n🔍 Discovering clusters from {len(embeddings)} reviews...")
        
        # Initialize HDBSCAN
        self.clusterer = HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            cluster_selection_epsilon=self.cluster_selection_epsilon,
            metric='euclidean',  # Works well with normalized embeddings
            cluster_selection_method='eom',  # Excess of Mass - more stable
            prediction_data=True  # Enable soft clustering
        )
        
        # Fit and predict
        labels = self.clusterer.fit_predict(embeddings)
        
        # Get membership probabilities
        probabilities = self.clusterer.probabilities_
        
        # Statistics
        self.n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        self.noise_count = np.sum(labels == -1)
        
        print(f"Discovered {self.n_clusters} clusters")
        print(f"Noise points (unclustered): {self.noise_count} ({self.noise_count/len(labels)*100:.1f}%)")
        
        return labels, probabilities
    
    def get_cluster_centroids(self, embeddings: np.ndarray, 
                             labels: np.ndarray) -> np.ndarray:
        """
        Compute centroid (mean embedding) for each cluster
        
        Args:
            embeddings: Array of shape (n_reviews, embedding_dim)
            labels: Cluster labels
            
        Returns:
            centroids: Array of shape (n_clusters, embedding_dim)
        """
        unique_labels = sorted(set(labels) - {-1})  # Exclude noise
        centroids = []
        
        for label in unique_labels:
            cluster_mask = labels == label
            cluster_embeddings = embeddings[cluster_mask]
            centroid = cluster_embeddings.mean(axis=0)
            
            # Normalize centroid
            centroid = centroid / np.linalg.norm(centroid)
            centroids.append(centroid)
        
        return np.array(centroids)
    
    def assign_to_nearest_cluster(self, embedding: np.ndarray, 
                                  centroids: np.ndarray) -> Tuple[int, float]:
        """
        Assign a new review to nearest cluster
        
        Args:
            embedding: Single review embedding
            centroids: Cluster centroids
            
        Returns:
            cluster_id: Assigned cluster
            confidence: Similarity score (0-1)
        """
        # Compute similarity to all centroids
        similarities = centroids @ embedding
        
        # Get best match
        best_cluster = int(np.argmax(similarities))
        confidence = float(similarities[best_cluster])
        
        return best_cluster, confidence