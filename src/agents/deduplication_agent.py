import numpy as np
from typing import List, Dict, Tuple, Set
from difflib import SequenceMatcher
from collections import defaultdict

class DeduplicationAgent:
    """
    Agent responsible for identifying and merging duplicate/similar topics
    Uses multi-factor scoring for robust similarity detection
    """
    
    def __init__(self, 
                 embedding_threshold: float = 0.85,
                 merge_threshold: float = 0.82,
                 weight_embedding: float = 0.40,
                 weight_keyword: float = 0.30,
                 weight_cooccur: float = 0.20,
                 weight_edit: float = 0.10):
        """
        Args:
            embedding_threshold: Min similarity to consider as merge candidate
            merge_threshold: Final score threshold for merging
            weight_*: Weights for multi-factor scoring (must sum to 1.0)
        """
        self.embedding_threshold = embedding_threshold
        self.merge_threshold = merge_threshold
        
        # Validate weights sum to 1.0
        total_weight = weight_embedding + weight_keyword + weight_cooccur + weight_edit
        assert abs(total_weight - 1.0) < 0.01, "Weights must sum to 1.0"
        
        self.weights = {
            'embedding': weight_embedding,
            'keyword': weight_keyword,
            'cooccur': weight_cooccur,
            'edit': weight_edit
        }
        
        self.merge_history = []
    
    def find_duplicate_topics(self, topics: List[Dict], 
                             review_topic_map: Dict[str, int]) -> List[Tuple[int, int, float]]:
        """
        Identify topic pairs that should be merged
        
        Args:
            topics: List of topic dicts with embeddings, keywords, etc.
            review_topic_map: Dict mapping review_id -> topic_id
            
        Returns:
            List of (source_id, target_id, score) tuples to merge
        """
        print(f"\n🔍 Analyzing {len(topics)} topics for duplicates...")
        
        if len(topics) < 2:
            return []
        
        # Build topic ID to index mapping
        topic_id_to_idx = {t['topic_id']: i for i, t in enumerate(topics)}
        
        # Step 1: Find merge candidates using embedding similarity
        candidates = self._find_embedding_candidates(topics)
        print(f"📊 Found {len(candidates)} candidate pairs (embedding similarity > {self.embedding_threshold})")
        
        if not candidates:
            return []
        
        # Step 2: Score each candidate pair using multi-factor analysis
        merge_decisions = []
        
        for idx1, idx2 in candidates:
            topic1 = topics[idx1]
            topic2 = topics[idx2]
            
            # Compute multi-factor score
            score = self._compute_merge_score(topic1, topic2, review_topic_map)
            
            if score >= self.merge_threshold:
                # Merge smaller topic into larger one
                if topic1['review_count'] >= topic2['review_count']:
                    target_id = topic1['topic_id']
                    source_id = topic2['topic_id']
                else:
                    target_id = topic2['topic_id']
                    source_id = topic1['topic_id']
                
                merge_decisions.append((source_id, target_id, score))
        
        # Sort by score (highest first) and remove conflicts
        merge_decisions = self._resolve_conflicts(merge_decisions)
        
        print(f"Identified {len(merge_decisions)} topic pairs to merge")
        
        return merge_decisions
    
    def _find_embedding_candidates(self, topics: List[Dict]) -> List[Tuple[int, int]]:
        """Find candidate pairs based on embedding similarity"""
        n_topics = len(topics)
        
        # Extract embeddings
        embeddings = np.array([t['embedding'] for t in topics])
        
        # Compute similarity matrix
        similarity_matrix = embeddings @ embeddings.T
        
        # Find pairs above threshold
        candidates = []
        for i in range(n_topics):
            for j in range(i + 1, n_topics):
                if similarity_matrix[i, j] >= self.embedding_threshold:
                    candidates.append((i, j))
        
        return candidates
    
    def _compute_merge_score(self, topic1: Dict, topic2: Dict, 
                            review_topic_map: Dict[str, int]) -> float:
        """
        Compute multi-factor similarity score between two topics
        
        Factors:
        1. Embedding similarity (semantic)
        2. Keyword overlap (lexical)
        3. Co-occurrence in reviews (behavioral)
        4. Edit distance (string similarity)
        """
        # Factor 1: Embedding similarity
        emb_sim = float(np.dot(topic1['embedding'], topic2['embedding']))
        
        # Factor 2: Keyword overlap (Jaccard similarity)
        kw1 = set(topic1['keywords'])
        kw2 = set(topic2['keywords'])
        kw_sim = len(kw1 & kw2) / len(kw1 | kw2) if (kw1 | kw2) else 0.0
        
        # Factor 3: Co-occurrence in reviews
        cooccur_sim = self._compute_cooccurrence(
            topic1['topic_id'], 
            topic2['topic_id'], 
            review_topic_map
        )
        
        # Factor 4: Edit distance between topic names
        edit_sim = SequenceMatcher(None, 
                                   topic1['topic_name'].lower(), 
                                   topic2['topic_name'].lower()).ratio()
        
        # Weighted combination
        final_score = (
            self.weights['embedding'] * emb_sim +
            self.weights['keyword'] * kw_sim +
            self.weights['cooccur'] * cooccur_sim +
            self.weights['edit'] * edit_sim
        )
        
        return final_score
    
    def _compute_cooccurrence(self, topic_id1: int, topic_id2: int, 
                             review_topic_map: Dict[str, int]) -> float:
        """
        Compute how often these two topics appear in similar contexts
        
        Strategy: If reviews close in time mention both topics,
        they're likely related
        """
        # Count reviews mentioning each topic
        reviews1 = {rid for rid, tid in review_topic_map.items() if tid == topic_id1}
        reviews2 = {rid for rid, tid in review_topic_map.items() if tid == topic_id2}
        
        if not reviews1 or not reviews2:
            return 0.0
        
        # Jaccard similarity of review sets
        intersection = len(reviews1 & reviews2)
        union = len(reviews1 | reviews2)
        
        return intersection / union if union > 0 else 0.0
    
    def _resolve_conflicts(self, merge_decisions: List[Tuple[int, int, float]]) -> List[Tuple[int, int, float]]:
        """
        Resolve conflicts where a topic appears in multiple merge pairs
        Strategy: Keep only the highest-scoring merge for each topic
        """
        # Sort by score descending
        merge_decisions.sort(key=lambda x: x[2], reverse=True)
        
        # Track which topics have been merged
        merged_topics = set()
        final_decisions = []
        
        for source_id, target_id, score in merge_decisions:
            # Skip if either topic already involved in a merge
            if source_id in merged_topics or target_id in merged_topics:
                continue
            
            final_decisions.append((source_id, target_id, score))
            merged_topics.add(source_id)
            # Don't add target_id - it can absorb multiple sources
        
        return final_decisions
    
    def get_merge_explanation(self, topic1: Dict, topic2: Dict, score: float) -> str:
        """Generate human-readable explanation for merge decision"""
        return (f"Merged '{topic1['topic_name']}' into '{topic2['topic_name']}' "
                f"(similarity: {score:.2%})")