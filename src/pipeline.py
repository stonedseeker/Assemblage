import json
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
from tqdm import tqdm

# Import configuration
import sys
sys.path.append(str(Path(__file__).parent.parent))
import config

# Import utilities
from src.utils.db_manager import DatabaseManager
from src.utils.preprocessor import ReviewPreprocessor

# Import models
from src.models.embedder import SemanticEmbedder

# Import agents
from src.agents.clustering_agent import ClusteringAgent
from src.agents.keyword_agent import KeywordAgent
from src.agents.naming_agent import NamingAgent
from src.agents.deduplication_agent import DeduplicationAgent
from src.agents.trend_agent import TrendAgent

class ReviewAnalysisPipeline:
    """
    End-to-end pipeline for review topic analysis
    
    Pipeline Stages:
    1. Load and preprocess reviews
    2. Generate semantic embeddings
    3. Discover topic clusters
    4. Extract keywords and name topics
    5. Deduplicate similar topics
    6. Map reviews to topics 
    7. Generate trend report
    """
    
    def __init__(self):
        print("=" * 70)
        print("INITIALIZING REVIEW ANALYSIS PIPELINE")
        print("=" * 70)
        
        # Initialize components
        self.db = DatabaseManager(config.DB_PATH)
        self.preprocessor = ReviewPreprocessor()
        self.embedder = SemanticEmbedder(
            model_name=config.EMBEDDING_MODEL,
            batch_size=config.EMBEDDING_BATCH_SIZE,
            use_gpu=config.USE_GPU
        )
        
        # Initialize agents
        self.clustering_agent = ClusteringAgent(
            min_cluster_size=config.MIN_CLUSTER_SIZE,
            min_samples=config.MIN_SAMPLES,
            cluster_selection_epsilon=config.CLUSTER_SELECTION_EPSILON
        )
        
        self.keyword_agent = KeywordAgent(
            top_n=config.TOP_N_KEYWORDS,
            ngram_range=config.KEYPHRASE_NGRAM_RANGE
        )
        self.keyword_agent.initialize(self.embedder.model)
        
        self.naming_agent = NamingAgent(
            api_key=config.OPENAI_API_KEY,
            model=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE
        )
        
        self.deduplication_agent = DeduplicationAgent(
            embedding_threshold=config.EMBEDDING_SIMILARITY_THRESHOLD,
            merge_threshold=config.TOPIC_MERGE_THRESHOLD,
            weight_embedding=config.SIMILARITY_WEIGHT_EMBEDDING,
            weight_keyword=config.SIMILARITY_WEIGHT_KEYWORD,
            weight_cooccur=config.SIMILARITY_WEIGHT_COOCCUR,
            weight_edit=config.SIMILARITY_WEIGHT_EDIT
        )
        
        self.trend_agent = TrendAgent(window_days=config.TREND_WINDOW_DAYS)
        
        print("Pipeline initialized successfully\n")
    
    def run(self, reviews_file: Path, target_date: str) -> Path:
        """
        Execute full pipeline
        



        Args:
            revie
            ws_file: Path to JSON file with reviews
            target_date: Target date in 'YYYY-MM-DD' format
            
        Returns:
            Path to generated report
        """
        start_time = datetime.now()
        print(f"Started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        print("STAGE 1: Loading and preprocessing reviews...")
        reviews_df = self._load_and_preprocess(reviews_file)
        
        print("\nSTAGE 2: Generating semantic embeddings...")
        embeddings = self._generate_embeddings(reviews_df)
        
        print("\nSTAGE 3: Discovering topic clusters...")
        labels, probabilities, centroids = self._discover_clusters(embeddings)
        
        print("\nSTAGE 4: Extracting keywords and naming topics...")
        topics = self._extract_and_name_topics(
            reviews_df, labels, probabilities, centroids
        )
        
        print("\nSTAGE 5: Deduplicating similar topics...")
        topics = self._deduplicate_topics(topics, reviews_df, labels)
        
        print("\nSTAGE 6: Mapping reviews to consolidated topics...")
        self._map_reviews_to_topics(reviews_df, labels, topics, embeddings, centroids)
        
        print("\nSTAGE 7: Generating trend analysis report...")
        report_path = self._generate_report(target_date)
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        print("\n" + "=" * 70)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print(f"Total execution time: {duration:.1f} seconds ({duration/60:.1f} minutes)")
        print(f"Database stats: {self.db.get_stats()}")
        print(f"Report saved to: {report_path}")
        print("=" * 70 + "\n")
        
        return report_path
    
    def _load_and_preprocess(self, reviews_file: Path):
        """Load and clean reviews"""
        # Load JSON
        with open(reviews_file, 'r', encoding='utf-8') as f:
            reviews = json.load(f)
        
        print(f"Loaded {len(reviews)} reviews from {reviews_file.name}")
        
        # Preprocess
        df = self.preprocessor.preprocess_batch(reviews)
        
        return df
    
    def _generate_embeddings(self, reviews_df):
        """Generate or retrieve cached embeddings"""
        embeddings_list = []
        to_embed = []
        to_embed_indices = []
        
        # Check cache first
        for idx, row in tqdm(reviews_df.iterrows(), total=len(reviews_df), 
                            desc="Checking cache"):
            cached_emb = self.db.get_cached_embedding(row['review_id'])
            
            if cached_emb is not None:
                embeddings_list.append(cached_emb)
            else:
                embeddings_list.append(None)
                to_embed.append(row['content_clean'])
                to_embed_indices.append(idx)
        
        print(f"Found {len(reviews_df) - len(to_embed)} cached embeddings")
        print(f"Need to generate {len(to_embed)} new embeddings")
        
        # Generate new embeddings
        if to_embed:
            try:
                new_embeddings = self.embedder.encode_batch(to_embed, show_progress=True)
                
                # Cache new embeddings
                cache_data = []
                for i, idx in enumerate(to_embed_indices):
                    embeddings_list[idx] = new_embeddings[i]
                    cache_data.append((
                        reviews_df.iloc[idx]['review_id'],
                        new_embeddings[i],
                        reviews_df.iloc[idx]['content_hash']
                    ))
                
                self.db.batch_cache_embeddings(cache_data)
                print("Cached new embeddings")
            except Exception as e:
                print(f"Error: {e}")

        return np.array(embeddings_list)
    
    def _discover_clusters(self, embeddings):
        """Discover topic clusters"""
        labels, probabilities = self.clustering_agent.discover_clusters(embeddings)
        centroids = self.clustering_agent.get_cluster_centroids(embeddings, labels)
        
        return labels, probabilities, centroids
    
    def _extract_and_name_topics(self, reviews_df, labels, probabilities, centroids):
        """Extract keywords and generate topic names"""
        unique_labels = sorted(set(labels) - {-1})
        
        topics_for_naming = []
        
        print(f"Processing {len(unique_labels)} clusters...")
        
        for cluster_id in tqdm(unique_labels, desc="Extracting keywords"):
            cluster_mask = labels == cluster_id
            cluster_reviews = reviews_df[cluster_mask]['content_clean'].tolist()
            cluster_review_ids = reviews_df[cluster_mask]['review_id'].tolist()
            
            keywords = self.keyword_agent.extract_keywords_from_cluster(
                cluster_reviews,
                centroids[cluster_id]
            )
            
            topics_for_naming.append({
                'cluster_id': cluster_id,
                'keywords': keywords,
                'sample_reviews': cluster_reviews[:5],
                'review_count': len(cluster_reviews),
                'centroid': centroids[cluster_id]
            })
        
        stats = self.keyword_agent.get_statistics()
        print(f"\nKeyword Extraction Statistics:")
        print(f"   Total clusters: {stats['total_clusters']}")
        print(f"   KeyBERT success: {stats['keybert_success']} ({stats['success_rate']*100:.1f}%)")
        print(f"   KeyBERT failures: {stats['keybert_failures']}")
        print(f"   Timeouts: {stats['timeout_count']}")
        
        topic_names = self.naming_agent.batch_name_topics(topics_for_naming)
        
        new_topics = 0
        reused_topics = 0
        
        topics = []
        for topic_data in topics_for_naming:
            cluster_id = topic_data['cluster_id']
            
            topic_name = topic_names.get(
                cluster_id, 
                ' '.join(topic_data['keywords'][:3]).title()
            )
            
            topic_name = self.preprocessor.normalize_topic_name(topic_name)
            
            # Check if topic exists before insert
            existing_check = self.db.conn.execute(
                "SELECT topic_id FROM topics WHERE topic_name = ? AND is_active = 1", 
                (topic_name,)
            ).fetchone()
            
            if existing_check:
                reused_topics += 1
            else:
                new_topics += 1
            
            topic_id = self.db.insert_topic(
                topic_name=topic_name,
                keywords=topic_data['keywords'],
                embedding=topic_data['centroid']
            )
            
            topics.append({
                'topic_id': topic_id,
                'cluster_id': cluster_id,
                'topic_name': topic_name,
                'keywords': topic_data['keywords'],
                'embedding': topic_data['centroid'],
                'review_count': topic_data['review_count']
            })
        
        print(f"\nCreated {len(topics)} topics ({new_topics} new, {reused_topics} reused)")
        
        return topics
    
    def _deduplicate_topics(self, topics, reviews_df, labels):
        if len(topics) < 2:
            print("Only 1 topic, skipping deduplication")
            return topics
        
        cluster_to_topic_before = {t['cluster_id']: t['topic_id'] for t in topics}
        
        existing_topics = self.db.get_all_active_topics()
        
        if existing_topics:
            print(f"Found {len(existing_topics)} existing topics in database")
            all_topics = existing_topics + topics
            print(f"Checking {len(topics)} new topics against {len(existing_topics)} existing topics...")
        else:
            all_topics = topics
            print("No existing topics in database")
        
        review_topic_map = {}
        for idx, label in enumerate(labels):
            if label != -1:
                review_id = reviews_df.iloc[idx]['review_id']
                topic_id = next(
                    (t['topic_id'] for t in topics if t['cluster_id'] == label),
                    None
                )
                if topic_id:
                    review_topic_map[review_id] = topic_id
        
        merge_decisions = self.deduplication_agent.find_duplicate_topics(
            all_topics,
            review_topic_map
        )
        
        existing_topic_ids = {t['topic_id'] for t in existing_topics}
        new_topic_ids = {t['topic_id'] for t in topics}
        
        filtered_merges = []
        for source_id, target_id, score in merge_decisions:
            if source_id in existing_topic_ids and target_id in existing_topic_ids:
                continue
            
            if source_id == target_id:
                continue
            
            filtered_merges.append((source_id, target_id, score))
        
        merge_decisions = filtered_merges
        
        topic_id_mapping = {}
        
        if merge_decisions:
            print(f"\n🔧 Executing {len(merge_decisions)} topic merges...")
            
            for source_id, target_id, score in merge_decisions:
                source_topic = next(t for t in all_topics if t['topic_id'] == source_id)
                target_topic = next(t for t in all_topics if t['topic_id'] == target_id)
                
                print(f"    Merging: '{source_topic['topic_name']}' → '{target_topic['topic_name']}' (score: {score:.3f})")
                
                self.db.merge_topics(
                    source_id=source_id,
                    target_id=target_id,
                    similarity_score=score,
                    reason=f"Multi-factor similarity: {score:.3f}"
                )
                
                topic_id_mapping[source_id] = target_id
            
            topics_from_db = self.db.get_all_active_topics()
            print(f"Consolidated to {len(topics_from_db)} active topics")
        else:
            print("No duplicates found")
            topics_from_db = self.db.get_all_active_topics()
            topic_id_mapping = {}
        
        cluster_to_topic_after = {}
        
        for cluster_id, original_topic_id in cluster_to_topic_before.items():
            final_topic_id = original_topic_id
            
            while final_topic_id in topic_id_mapping:
                final_topic_id = topic_id_mapping[final_topic_id]
            
            cluster_to_topic_after[cluster_id] = final_topic_id
        
        for topic in topics_from_db:
            topic['cluster_id'] = None
            
            for cluster_id, topic_id in cluster_to_topic_after.items():
                if topic_id == topic['topic_id']:
                    topic['cluster_id'] = cluster_id
                    break
        
        return topics_from_db

    
    def _map_reviews_to_topics(self, reviews_df, labels, topics, embeddings, centroids):
        mappings = []
        
        cluster_to_topic = {}
        
        for t in topics:
            if 'cluster_id' in t and t['cluster_id'] is not None:
                cluster_to_topic[t['cluster_id']] = t['topic_id']
        
        if not cluster_to_topic:
            print("No cluster_id mappings found, rebuilding from HDBSCAN labels...")
            
            unique_labels = sorted(set(labels) - {-1})
            
            for cluster_id in unique_labels:
                cluster_mask = labels == cluster_id
                cluster_embeddings = embeddings[cluster_mask]
                cluster_centroid = cluster_embeddings.mean(axis=0)
                cluster_centroid = cluster_centroid / np.linalg.norm(cluster_centroid)
                
                best_similarity = -1
                best_topic_id = None
                
                for topic in topics:
                    similarity = float(np.dot(cluster_centroid, topic['embedding']))
                    if similarity > best_similarity:
                        best_similarity = similarity
                        best_topic_id = topic['topic_id']
                
                if best_topic_id:
                    cluster_to_topic[cluster_id] = best_topic_id
                    print(f"    Cluster {cluster_id} -> Topic {best_topic_id} (similarity: {best_similarity:.3f})")
        
        print(f"Mapping {len(reviews_df)} reviews to topics...")
        
        for idx, row in tqdm(reviews_df.iterrows(), total=len(reviews_df),
                            desc="Mapping reviews"):
            label = labels[idx]
            
            if label == -1:
                embedding = embeddings[idx]
                
                best_similarity = -1
                best_topic_id = None
                
                for topic in topics:
                    similarity = float(np.dot(embedding, topic['embedding']))
                    if similarity > best_similarity:
                        best_similarity = similarity
                        best_topic_id = topic['topic_id']
                
                topic_id = best_topic_id
                confidence = best_similarity
                
            else:
                topic_id = cluster_to_topic.get(label)
                confidence = 1.0
            
            if topic_id:
                mappings.append((
                    row['review_id'],
                    topic_id,
                    confidence,
                    row['date']
                ))
        
        self.db.batch_map_reviews(mappings)
        print(f"Mapped {len(mappings)} reviews to topics")
    
    def _generate_report(self, target_date: str):
        """Generate final trend analysis report"""
        # Calculate date range
        end_date = datetime.strptime(target_date, '%Y-%m-%d')
        start_date = end_date - timedelta(days=config.TREND_WINDOW_DAYS - 1)
        
        start_str = start_date.strftime('%Y-%m-%d')
        end_str = end_date.strftime('%Y-%m-%d')
        
        # Get topic frequencies from database
        topic_frequencies = self.db.get_topic_frequencies(start_str, end_str)
        
        # Generate report
        report_filename = f"trend_report_{target_date}.csv"
        report_path = config.OUTPUT_DIR / report_filename
        
        df = self.trend_agent.generate_trend_report(
            topic_frequencies,
            target_date,
            report_path
        )
        
        # Also generate topic summary JSON
        topics = self.db.get_all_active_topics()
        summary_path = config.OUTPUT_DIR / f"topic_summary_{target_date}.json"
        self.trend_agent.generate_topic_summary(topics, summary_path)
        
        return report_path
    
    def close(self):
        """Cleanup resources"""
        self.db.close()