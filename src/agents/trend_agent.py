import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List
from pathlib import Path

class TrendAgent:
    """
    Agent responsible for analyzing topic trends over time
    Generates the final CSV report
    """
    
    def __init__(self, window_days: int = 30):
        """
        Args:
            window_days: Number of days to include in trend analysis
        """
        self.window_days = window_days
    
    def generate_trend_report(self, topic_frequencies: Dict, 
                             end_date: str,
                             output_path: Path) -> pd.DataFrame:
        """
        Generate trend analysis report
        
        Args:
            topic_frequencies: Dict[topic_name][date] = frequency
            end_date: Target date (T) in 'YYYY-MM-DD' format
            output_path: Path to save CSV report
            
        Returns:
            DataFrame with trend data
        """
        print(f"\nGenerating trend report for {end_date} (T-{self.window_days} to T)")
        
        # Calculate date range
        end_dt = datetime.strptime(end_date, '%Y-%m-%d')
        start_dt = end_dt - timedelta(days=self.window_days - 1)
        
        # Generate all dates in range
        date_range = pd.date_range(start=start_dt, end=end_dt, freq='D')
        date_strings = [d.strftime('%Y-%m-%d') for d in date_range]
        
        # Build DataFrame
        rows = []
        
        for topic_name, date_freq in topic_frequencies.items():
            row = {'Topic': topic_name}
            
            # Add frequency for each date
            for date_str in date_strings:
                row[date_str] = date_freq.get(date_str, 0)
            
            # Calculate total frequency across all dates
            row['Total'] = sum(row[d] for d in date_strings)
            
            rows.append(row)
        
        # Create DataFrame
        df = pd.DataFrame(rows)
        
        # Sort by total frequency (most common topics first)
        df = df.sort_values('Total', ascending=False).reset_index(drop=True)
        
        # Save to CSV
        df.to_csv(output_path, index=False)
        print(f"Report saved to {output_path}")
        
        # Print summary
        print(f"\nTrend Summary:")
        print(f"   Total topics: {len(df)}")
        print(f"   Date range: {date_strings[0]} to {date_strings[-1]}")
        print(f"   Top 5 topics by volume:")
        for i, row in df.head(5).iterrows():
            print(f"      {i+1}. {row['Topic']}: {int(row['Total'])} mentions")
        
        return df
    
    def generate_topic_summary(self, topics: List[Dict], 
                              output_path: Path) -> Dict:
        """
        Generate detailed topic summary JSON
        
        Args:
            topics: List of topic dicts
            output_path: Path to save JSON
            
        Returns:
            Summary dict
        """
        summary = {
            'total_topics': len(topics),
            'generated_at': datetime.now().isoformat(),
            'topics': []
        }
        
        for topic in topics:
            summary['topics'].append({
                'topic_id': topic['topic_id'],
                'topic_name': topic['topic_name'],
                'keywords': topic['keywords'],
                'review_count': topic['review_count']
            })
        
        # Sort by review count
        summary['topics'].sort(key=lambda x: x['review_count'], reverse=True)
        
        # Save to JSON
        import json
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"Topic summary saved to {output_path}")
        
        return summary