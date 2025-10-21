import re
import hashlib
from typing import List, Dict
import pandas as pd

class ReviewPreprocessor:
    """Cleans and normalizes review text"""
    
    def __init__(self):
        # Compile regex patterns once for performance
        self.url_pattern = re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')
        self.email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
        self.phone_pattern = re.compile(r'[\+]?[(]?[0-9]{3}[)]?[-\s\.]?[0-9]{3}[-\s\.]?[0-9]{4,6}')
        self.emoji_pattern = re.compile("["
                                       u"\U0001F600-\U0001F64F"  # emoticons
                                       u"\U0001F300-\U0001F5FF"  # symbols & pictographs
                                       u"\U0001F680-\U0001F6FF"  # transport & map
                                       u"\U0001F1E0-\U0001F1FF"  # flags
                                       u"\U00002702-\U000027B0"
                                       u"\U000024C2-\U0001F251"
                                       "]+", flags=re.UNICODE)
        self.whitespace_pattern = re.compile(r'\s+')
        
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text
        - Remove URLs, emails, phone numbers
        - Remove excessive punctuation
        - Normalize whitespace
        - Keep emojis converted to text (they carry sentiment)
        """
        if not isinstance(text, str) or not text.strip():
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = self.url_pattern.sub(' ', text)
        
        # Remove emails
        text = self.email_pattern.sub(' ', text)
        
        # Remove phone numbers
        text = self.phone_pattern.sub(' ', text)
        
        # Remove emojis (they're noisy for semantic models)
        text = self.emoji_pattern.sub(' ', text)
        
        # Remove excessive punctuation (but keep some for semantic meaning)
        text = re.sub(r'([!?.]){2,}', r'\1', text)
        
        # Normalize whitespace
        text = self.whitespace_pattern.sub(' ', text)
        
        return text.strip()
    
    def compute_hash(self, text: str) -> str:
        """Compute SHA256 hash for deduplication"""
        return hashlib.sha256(text.encode('utf-8')).hexdigest()
    
    def preprocess_batch(self, reviews: List[Dict]) -> pd.DataFrame:
        """
        Preprocess batch of reviews
        Returns: DataFrame with cleaned reviews
        """
        df = pd.DataFrame(reviews)
        
        # Clean content
        df['content_clean'] = df['content'].apply(self.clean_text)
        
        # Remove empty reviews after cleaning
        df = df[df['content_clean'].str.len() > 10]  # At least 10 chars
        
        # Compute content hash for deduplication
        df['content_hash'] = df['content_clean'].apply(self.compute_hash)
        
        # Remove exact duplicates
        df = df.drop_duplicates(subset=['content_hash'], keep='first')
        
        # Filter by language (simple heuristic: if mostly ASCII, likely English)
        df['is_english'] = df['content_clean'].apply(
            lambda x: sum(ord(c) < 128 for c in x) / max(len(x), 1) > 0.8
        )
        df = df[df['is_english']]
        
        print(f"Preprocessed {len(df)} reviews (removed {len(reviews) - len(df)} duplicates/non-English)")
        
        return df.reset_index(drop=True)
    
    def normalize_topic_name(self, topic: str) -> str:
        """Normalize topic names for consistency"""
        # Capitalize first letter of each word
        topic = ' '.join(word.capitalize() for word in topic.split())
        
        # Remove excessive spaces
        topic = ' '.join(topic.split())
        
        return topic.strip()