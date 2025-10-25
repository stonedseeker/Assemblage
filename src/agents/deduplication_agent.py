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
                 embedding_threshold: float = 0.75,
                 merge_threshold: float = 0.57,
                 weight_embedding: float = 0.70,
                 weight_keyword: float = 0.05,
                 weight_cooccur: float = 0.05,
                 weight_edit: float = 0.20):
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
        print(f"\nAnalyzing {len(topics)} topics for duplicates...")

        if len(topics) < 2:
            return []

        topic_id_to_idx = {t['topic_id']: i for i, t in enumerate(topics)}

        candidates = self._find_embedding_candidates(topics)
        print(f"Found {len(candidates)} candidate pairs (embedding similarity > {self.embedding_threshold})")

        if not candidates:
            return []

        merge_decisions = []

        for idx1, idx2 in candidates:
            topic1 = topics[idx1]
            topic2 = topics[idx2]

            score = self._compute_merge_score(topic1, topic2, review_topic_map)

            if score >= self.merge_threshold:
                # Safe way to get review_count with fallback
                count1 = topic1.get('review_count', 0)
                count2 = topic2.get('review_count', 0)
                
                # Merge smaller into larger (or by topic_id if counts equal)
                if count1 > count2:
                    target_id = topic1['topic_id']
                    source_id = topic2['topic_id']
                elif count2 > count1:
                    target_id = topic2['topic_id']
                    source_id = topic1['topic_id']
                else:
                    # Equal counts, merge higher ID into lower ID
                    if topic1['topic_id'] < topic2['topic_id']:
                        target_id = topic1['topic_id']
                        source_id = topic2['topic_id']
                    else:
                        target_id = topic2['topic_id']
                        source_id = topic1['topic_id']

                merge_decisions.append((source_id, target_id, score))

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
        # This will be 0.0 if review_topic_map is empty, which is correct.
        cooccur_sim = self._compute_cooccurrence(
            topic1['topic_id'],
            topic2['topic_id'],
            review_topic_map
        )

        # Factor 4: Edit distance between topic names
        edit_sim = SequenceMatcher(None,
                                     topic1['topic_name'].lower(),
                                     topic2['topic_name'].lower()).ratio()
        
        # --- START OF DEBUG ---
        # Check if we are comparing a potential topic vs existing during pre-deduplication
        is_potential1 = topic1.get('is_potential', False)
        is_potential2 = topic2.get('is_potential', False)
        comparing_potential_vs_existing = (is_potential1 != is_potential2)

        if comparing_potential_vs_existing:
             print(f"\nDEBUG: Comparing Pot:'{topic1['topic_name']}' vs Ex:'{topic2['topic_name']}' (or vice versa)")
             print(f"  Scores: Emb={emb_sim:.3f}, KW={kw_sim:.3f}, Edit={edit_sim:.3f}")
        # --- END OF DEBUG ---

        # Weighted combination
        # --- START OF FIX ---
        
        # Check if the map was empty. If so, re-normalize the score
        # without the co-occurrence factor.
        if not review_topic_map:
            # Map is empty, co-occurrence is impossible.
            # Re-normalize score based on other weights.
            base_score = (
                self.weights['embedding'] * emb_sim +
                self.weights['keyword'] * kw_sim +
                self.weights['edit'] * edit_sim
            )
            # Total weight of these factors is (1.0 - weight_cooccur)
            total_other_weights = 1.0 - self.weights['cooccur']
            
            if total_other_weights == 0: # Avoid division by zero
                return base_score 
            
            final_score = base_score / total_other_weights
            
        else:
            # Map is NOT empty, use the full formula
            final_score = (
                self.weights['embedding'] * emb_sim +
                self.weights['keyword'] * kw_sim +
                self.weights['cooccur'] * cooccur_sim +
                self.weights['edit'] * edit_sim
            )

        # --- END OF FIX ---

        if comparing_potential_vs_existing:
            print(f"  Weighted Score (Renormalized: {not review_topic_map}): {final_score:.3f} | Threshold: {self.merge_threshold}")
            if final_score < self.merge_threshold:
                print(f"  ---> SCORE TOO LOW - NO MERGE")
            else:
                print(f"  ---> SCORE OK - MERGE")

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
