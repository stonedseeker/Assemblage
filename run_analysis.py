import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.append(str(PROJECT_ROOT))

import config
from src.pipeline import ReviewAnalysisPipeline

def validate_date(date_str: str) -> bool:
    """Validate date format"""
    try:
        datetime.strptime(date_str, '%Y-%m-%d')
        return True
    except ValueError:
        return False

def main():
    
    print("SWIGGY REVIEW TREND ANALYSIS - AGENTIC AI SYSTEM\n")
    
    
    # Parse arguments
    if len(sys.argv) < 3:
        print("Usage: python run_analysis.py <reviews_file> <target_date>")
        print("\nExample:")
        print("  python run_analysis.py data/raw/swiggy_reviews_2025-09.json 2025-09-30")
        sys.exit(1)
    
    reviews_file_arg = sys.argv[1]
    target_date = sys.argv[2]
    
    # Validate inputs
    reviews_file = Path(reviews_file_arg)
    if not reviews_file.exists():
        print(f"Error: File not found: {reviews_file}")
        sys.exit(1)
    
    if not validate_date(target_date):
        print(f"Error: Invalid date format. Use YYYY-MM-DD (e.g., 2025-09-30)")
        sys.exit(1)
    
    print(f"Input file: {reviews_file}")
    print(f"Target date: {target_date}")
    print(f"Analysis window: T-{config.TREND_WINDOW_DAYS} to T\n")
    
    # Initialize and run pipeline
    try:
        pipeline = ReviewAnalysisPipeline()
        report_path = pipeline.run(reviews_file, target_date)
        
        print("\nSUCCESS! Analysis complete.")
        print(f"\nView your report at: {report_path}")
        print(f"Database saved at: {config.DB_PATH}")
        
        pipeline.close()
        
    except Exception as e:
        print(f"\nPIPELINE FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()