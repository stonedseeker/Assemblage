import sqlite3
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import numpy as np

class DatabaseManager:
    """Manages persistent storage of topics, embeddings, and trends"""
    
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.conn = None
        self._init_database()
    
    def _init_database(self):
        """Initialize database with optimized schema"""
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row  # Access columns by name
        
        # Enable Write-Ahead Logging for better concurrency
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        
        cursor = self.conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS topics (
                topic_id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic_name TEXT NOT NULL UNIQUE,
                keywords TEXT NOT NULL,  -- JSON array of keywords
                embedding BLOB NOT NULL,  -- 384-dim vector as bytes
                parent_topic_id INTEGER,  -- For future hierarchical support
                is_active BOOLEAN DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                review_count INTEGER DEFAULT 0,  -- Total reviews mapped
                FOREIGN KEY (parent_topic_id) REFERENCES topics(topic_id)
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS review_embeddings (
                review_id TEXT PRIMARY KEY,
                embedding BLOB NOT NULL,
                content_hash TEXT NOT NULL,  -- SHA256 for deduplication
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS review_topics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                review_id TEXT NOT NULL,
                topic_id INTEGER NOT NULL,
                confidence REAL NOT NULL,  -- 0-1 score
                review_date DATE NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (topic_id) REFERENCES topics(topic_id),
                UNIQUE(review_id, topic_id)
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS topic_merges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_topic_id INTEGER NOT NULL,
                target_topic_id INTEGER NOT NULL,
                similarity_score REAL NOT NULL,
                merge_reason TEXT,
                merged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (source_topic_id) REFERENCES topics(topic_id),
                FOREIGN KEY (target_topic_id) REFERENCES topics(topic_id)
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS daily_stats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic_id INTEGER NOT NULL,
                date DATE NOT NULL,
                frequency INTEGER NOT NULL,
                avg_score REAL,  -- Average review rating
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (topic_id) REFERENCES topics(topic_id),
                UNIQUE(topic_id, date)
            )
        """)
        
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_topics_name ON topics(topic_name)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_topics_active ON topics(is_active)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_review_topics_date ON review_topics(review_date)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_review_topics_topic ON review_topics(topic_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_daily_stats_date ON daily_stats(date)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_embeddings_hash ON review_embeddings(content_hash)")
        
        self.conn.commit()

    
  
    def insert_topic(self, topic_name: str, keywords: List[str], 
                 embedding: np.ndarray) -> int:
        """
        Insert new topic or return existing topic_id if name exists
        
        Args:
            topic_name: Human-readable topic name
            keywords: List of representative keywords
            embedding: Topic centroid embedding
            
        Returns:
            topic_id: Primary key (existing or newly created)
        """
        cursor = self.conn.cursor()
        
        # Check for existing topic
        cursor.execute("""
            SELECT topic_id, keywords, embedding 
            FROM topics 
            WHERE topic_name = ? AND is_active = 1
        """, (topic_name,))
        
        existing = cursor.fetchone()
        
        if existing:
            existing_id = existing['topic_id']
            existing_keywords = json.loads(existing['keywords'])
            
            print(f"   Topic '{topic_name}' already exists (ID: {existing_id})")
            
            # Check if keywords changed significantly
            new_keywords_set = set(keywords)
            existing_keywords_set = set(existing_keywords)
            
            overlap = len(new_keywords_set & existing_keywords_set)
            total = len(new_keywords_set | existing_keywords_set)
            similarity = overlap / total if total > 0 else 0
            
            if similarity < 0.5:
                print(f"   Keywords changed significantly (similarity: {similarity:.2f}), updating")
                
                embedding_bytes = embedding.astype(np.float32).tobytes()
                keywords_json = json.dumps(keywords)
                
                cursor.execute("""
                    UPDATE topics 
                    SET keywords = ?, embedding = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE topic_id = ?
                """, (keywords_json, embedding_bytes, existing_id))
                
                self.conn.commit()
            
            return existing_id
        
        # Insert new topic
        embedding_bytes = embedding.astype(np.float32).tobytes()
        keywords_json = json.dumps(keywords)
        
        cursor.execute("""
            INSERT INTO topics (topic_name, keywords, embedding)
            VALUES (?, ?, ?)
        """, (topic_name, keywords_json, embedding_bytes))
        
        self.conn.commit()
        new_id = cursor.lastrowid
        
        print(f"   Created new topic '{topic_name}' (ID: {new_id})")
        
        return new_id
        
    def get_all_active_topics(self) -> List[Dict]:
        """Retrieve all active topics with embeddings"""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT topic_id, topic_name, keywords, embedding, review_count
            FROM topics
            WHERE is_active = 1
            ORDER BY review_count DESC
        """)
        
        topics = []
        for row in cursor.fetchall():
            topics.append({
                'topic_id': row['topic_id'],
                'topic_name': row['topic_name'],
                'keywords': json.loads(row['keywords']),
                'embedding': np.frombuffer(row['embedding'], dtype=np.float32),
                'review_count': row['review_count']
            })
        
        return topics
        
    def merge_topics(self, source_id: int, target_id: int, 
                    similarity_score: float, reason: str):
        """Merge source topic into target topic"""
        cursor = self.conn.cursor()
        
        # Deactivate source topic
        cursor.execute("""
            UPDATE topics 
            SET is_active = 0, updated_at = CURRENT_TIMESTAMP
            WHERE topic_id = ?
        """, (source_id,))
        
        # Update all review mappings to target topic
        cursor.execute("""
            UPDATE review_topics
            SET topic_id = ?
            WHERE topic_id = ?
        """, (target_id, source_id))
        
        # Record merge
        cursor.execute("""
            INSERT INTO topic_merges (source_topic_id, target_topic_id, 
                                    similarity_score, merge_reason)
            VALUES (?, ?, ?, ?)
        """, (source_id, target_id, similarity_score, reason))
        
        # Update review count for target
        cursor.execute("""
            UPDATE topics
            SET review_count = (
                SELECT COUNT(*) FROM review_topics WHERE topic_id = ?
            )
            WHERE topic_id = ?
        """, (target_id, target_id))
        
        self.conn.commit()
        
  
    
    def update_topic_keywords(self, topic_id, new_keywords):
        """Update keywords for an existing topic"""
        try:
            keywords_str = json.dumps(new_keywords)
            self.conn.execute("""
                UPDATE topics 
                SET keywords = ?, updated_at = CURRENT_TIMESTAMP
                WHERE topic_id = ?
            """, (keywords_str, topic_id))
            self.conn.commit()
        except Exception as e:
            print(f"Error updating keywords: {e}")

    def cache_embedding(self, review_id: str, embedding: np.ndarray, 
                       content_hash: str):
        """Cache review embedding for reuse"""
        cursor = self.conn.cursor()
        embedding_bytes = embedding.astype(np.float32).tobytes()
        
        cursor.execute("""
            INSERT OR REPLACE INTO review_embeddings (review_id, embedding, content_hash)
            VALUES (?, ?, ?)
        """, (review_id, embedding_bytes, content_hash))
        
        self.conn.commit()
    
    def get_cached_embedding(self, review_id: str) -> Optional[np.ndarray]:
        """Retrieve cached embedding if exists"""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT embedding FROM review_embeddings WHERE review_id = ?
        """, (review_id,))
        
        row = cursor.fetchone()
        if row:
            return np.frombuffer(row['embedding'], dtype=np.float32)
        return None
    
    def batch_cache_embeddings(self, data: List[Tuple[str, np.ndarray, str]]):
        """Batch insert embeddings for performance"""
        cursor = self.conn.cursor()
        
        processed_data = [
            (rid, emb.astype(np.float32).tobytes(), chash)
            for rid, emb, chash in data
        ]
        
        cursor.executemany("""
            INSERT OR REPLACE INTO review_embeddings (review_id, embedding, content_hash)
            VALUES (?, ?, ?)
        """, processed_data)
        
        self.conn.commit()
    
  
    def map_review_to_topic(self, review_id: str, topic_id: int, 
                           confidence: float, review_date: str):
        """Map a review to a topic"""
        cursor = self.conn.cursor()
        
        cursor.execute("""
            INSERT OR REPLACE INTO review_topics 
            (review_id, topic_id, confidence, review_date)
            VALUES (?, ?, ?, ?)
        """, (review_id, topic_id, confidence, review_date))
        
        self.conn.commit()
    
    def batch_map_reviews(self, mappings: List[Tuple[str, int, float, str]]):
        """Batch insert review-topic mappings"""
        cursor = self.conn.cursor()
        
        cursor.executemany("""
            INSERT OR REPLACE INTO review_topics 
            (review_id, topic_id, confidence, review_date)
            VALUES (?, ?, ?, ?)
        """, mappings)
        
        self.conn.commit()
    
    
    def get_topic_frequencies(self, start_date: str, end_date: str) -> Dict:
        """Get topic frequencies for date range"""
        cursor = self.conn.cursor()
        
        cursor.execute("""
            SELECT t.topic_name, rt.review_date, COUNT(*) as frequency
            FROM review_topics rt
            JOIN topics t ON rt.topic_id = t.topic_id
            WHERE rt.review_date BETWEEN ? AND ?
              AND t.is_active = 1
            GROUP BY t.topic_name, rt.review_date
            ORDER BY t.topic_name, rt.review_date
        """, (start_date, end_date))
        
        results = {}
        for row in cursor.fetchall():
            topic = row['topic_name']
            date = row['review_date']
            freq = row['frequency']
            
            if topic not in results:
                results[topic] = {}
            results[topic][date] = freq
        
        return results
    
    def update_daily_stats(self, topic_id: int, date: str, 
                          frequency: int, avg_score: float):
        """Cache daily statistics"""
        cursor = self.conn.cursor()
        
        cursor.execute("""
            INSERT OR REPLACE INTO daily_stats 
            (topic_id, date, frequency, avg_score)
            VALUES (?, ?, ?, ?)
        """, (topic_id, date, frequency, avg_score))
        
        self.conn.commit()
    

    def get_stats(self) -> Dict:
        """Get database statistics"""
        cursor = self.conn.cursor()
        
        stats = {}
        
        # Total topics
        cursor.execute("SELECT COUNT(*) as count FROM topics WHERE is_active = 1")
        stats['active_topics'] = cursor.fetchone()['count']
        
        # Total reviews mapped
        cursor.execute("SELECT COUNT(DISTINCT review_id) as count FROM review_topics")
        stats['total_reviews'] = cursor.fetchone()['count']
        
        # Cached embeddings
        cursor.execute("SELECT COUNT(*) as count FROM review_embeddings")
        stats['cached_embeddings'] = cursor.fetchone()['count']
        
        # Total merges
        cursor.execute("SELECT COUNT(*) as count FROM topic_merges")
        stats['total_merges'] = cursor.fetchone()['count']
        
        return stats
    
    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
