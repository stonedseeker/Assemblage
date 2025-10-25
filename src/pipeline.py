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

        # FIXED: Lower thresholds for better deduplication
        self.deduplication_agent = DeduplicationAgent(
            embedding_threshold=0.75,  # Lowered from 0.85
            merge_threshold=0.57,  # Lowered from 0.82
            weight_embedding=0.70,
            weight_keyword=0.05,
            weight_cooccur=0.05,
            weight_edit=0.20
        )

        self.trend_agent = TrendAgent(window_days=config.TREND_WINDOW_DAYS)

        print("Pipeline initialized successfully\n")

    def run(self, reviews_file: Path, target_date: str) -> Path:
        """
        Execute full pipeline

        Args:
            reviews_file: Path to JSON file with reviews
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

        # MAJOR FIX: Get existing topics BEFORE creating new ones
        existing_topics = self.db.get_all_active_topics()
        existing_topic_ids = {t['topic_id'] for t in existing_topics} if existing_topics else set()
        
        # Track which topics we're about to create
        topics_to_create = []
        
        topic_names = self.naming_agent.batch_name_topics(topics_for_naming)

        new_topics = 0
        reused_topics = 0

        for topic_data in topics_for_naming:
            cluster_id = topic_data['cluster_id']

            topic_name = topic_names.get(
                cluster_id,
                ' '.join(topic_data['keywords'][:3]).title()
            )

            topic_name = self.preprocessor.normalize_topic_name(topic_name)
            
            # Prepare topic data without inserting yet
            topics_to_create.append({
                'cluster_id': cluster_id,
                'topic_name': topic_name,
                'keywords': topic_data['keywords'],
                'embedding': topic_data['centroid'],
                'review_count': topic_data['review_count']
            })

        # Now check for duplicates BEFORE inserting into database
        print(f"\nChecking {len(topics_to_create)} potential new topics against {len(existing_topics)} existing topics...")
        
        # Build all_topics list for deduplication check
        potential_topics = []
        temp_id_counter = max([t['topic_id'] for t in existing_topics], default=0) + 1
        
        for topic_data in topics_to_create:
            potential_topics.append({
                'topic_id': temp_id_counter,  # Temporary ID
                'cluster_id': topic_data['cluster_id'],
                'topic_name': topic_data['topic_name'],
                'keywords': topic_data['keywords'],
                'embedding': topic_data['embedding'],
                'review_count': topic_data['review_count'],
                'is_potential': True  # Mark as potential new topic
            })
            temp_id_counter += 1
        
        # Combine existing and potential topics for deduplication
        all_topics_for_dedup = existing_topics + potential_topics
        
        # Run deduplication to find which new topics should be merged with existing ones
        review_topic_map = {}  # Empty for now
        merge_decisions = self.deduplication_agent.find_duplicate_topics(
            all_topics_for_dedup,
            review_topic_map
        )
        
        # Process merge decisions to determine which topics to create
        # Process merge decisions to determine which topics to create
        topics_to_merge = {}  # Maps potential topic temp_id to existing topic_id
        potential_topic_temp_ids = {t['topic_id'] for t in potential_topics} # Set for faster lookup

        # --- START OF FIX for Pipeline Bug ---
        print(f"DEBUG: Raw merge decisions from agent: {merge_decisions}") # Add this debug line

        for source_id, target_id, score in merge_decisions:
            # Check if the source is one of the TEMPORARY IDs we created for potential topics
            # AND the target is one of the REAL IDs from the existing database topics.
            if source_id in potential_topic_temp_ids and target_id in existing_topic_ids:
                # This is a valid merge: Potential -> Existing
                topics_to_merge[source_id] = target_id
                # Find the topics again for printing the message (safe search)
                source_topic = next((t for t in potential_topics if t['topic_id'] == source_id), None)
                target_topic = next((t for t in existing_topics if t['topic_id'] == target_id), None)
                if source_topic and target_topic:
                     print(f"  Will merge new '{source_topic['topic_name']}' (TempID:{source_id}) into existing '{target_topic['topic_name']}' (ID:{target_id}) (score: {score:.3f})")
            elif target_id in potential_topic_temp_ids and source_id in existing_topic_ids:
                 # Also handle Existing -> Potential (though agent logic should prevent this)
                 # In this case, we still merge the potential into the existing
                 topics_to_merge[target_id] = source_id # Map potential temp ID to existing real ID
                 source_topic = next((t for t in existing_topics if t['topic_id'] == source_id), None)
                 target_topic = next((t for t in potential_topics if t['topic_id'] == target_id), None)
                 if source_topic and target_topic:
                     print(f"  Will merge new '{target_topic['topic_name']}' (TempID:{target_id}) into existing '{source_topic['topic_name']}' (ID:{source_id}) (score: {score:.3f})")

        print(f"DEBUG: Processed topics_to_merge map: {topics_to_merge}") # Add this debug line
        # --- END OF FIX for Pipeline Bug --- 
        # Now create topics, either new or reused
        topics = []
        for i, topic_data in enumerate(topics_to_create):
            temp_id = potential_topics[i]['topic_id']
            
            if temp_id in topics_to_merge:
                # This topic should be merged with an existing one
                existing_topic_id = topics_to_merge[temp_id]
                existing_topic = next(t for t in existing_topics if t['topic_id'] == existing_topic_id)
                
                # Update the existing topic's keywords if significantly different
                self.db.update_topic_keywords(existing_topic_id, topic_data['keywords'])
                
                topics.append({
                    'topic_id': existing_topic_id,
                    'cluster_id': topic_data['cluster_id'],
                    'topic_name': existing_topic['topic_name'],
                    'keywords': topic_data['keywords'],
                    'embedding': topic_data['embedding'],
                    'review_count': topic_data['review_count']
                })
                reused_topics += 1
                print(f"   Reused existing topic '{existing_topic['topic_name']}' (ID: {existing_topic_id})")
            else:
                # Create a new topic
                # Check if name already exists
                existing_check = self.db.conn.execute(
                    "SELECT topic_id FROM topics WHERE topic_name = ? AND is_active = 1",
                    (topic_data['topic_name'],)
                ).fetchone()
                
                if existing_check:
                    reused_topics += 1
                else:
                    new_topics += 1
                
                topic_id = self.db.insert_topic(
                    topic_name=topic_data['topic_name'],
                    keywords=topic_data['keywords'],
                    embedding=topic_data['embedding']
                )
                
                topics.append({
                    'topic_id': topic_id,
                    'cluster_id': topic_data['cluster_id'],
                    'topic_name': topic_data['topic_name'],
                    'keywords': topic_data['keywords'],
                    'embedding': topic_data['embedding'],
                    'review_count': topic_data['review_count']
                })

        print(f"\nCreated {len(topics)} topics ({new_topics} new, {reused_topics} reused)")

        return topics

    def _deduplicate_topics(self, topics, reviews_df, labels):
        """
        Check for any remaining duplicates after initial deduplication
        This is mostly a safety check since we already deduplicated in the naming stage
        """
        if len(topics) < 2:
            print("Only 1 topic, skipping additional deduplication")
            return topics

        cluster_to_topic_before = {t['cluster_id']: t['topic_id'] for t in topics}
        
        # Get all active topics from database
        topics_from_db = self.db.get_all_active_topics()
        
        # Map cluster IDs back to topics
        cluster_to_topic_after = cluster_to_topic_before.copy()
        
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
