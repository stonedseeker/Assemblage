import json
import os
from google_play_scraper import reviews, Sort
from datetime import datetime, timezone  # Removed timedelta

APP_ID = "in.swiggy.android"
# Updated file name to be specific to the date range
RAW_DATA_FILE = "swiggy_reviews_2024-06.json"

# --- MODIFIED SECTION ---
# Define the fixed, target date range
# We use timezone.utc to compare correctly with the scraper's output
START_DATE = datetime(2025, 9, 1)
TARGET_DATE = datetime(2025, 9, 30)
# --- END OF MODIFIED SECTION ---

def scrape_and_save_reviews(start_date: datetime, target_date: datetime):
    """
    Scrapes reviews from START_DATE until a review older than
    START_DATE is found. Then filters and saves only the reviews
    between START_DATE and TARGET_DATE (inclusive).
    """
    result, continuation_token = reviews(
        APP_ID,
        lang='en',
        country='in',
        sort=Sort.NEWEST,
        count=200,  # Fetch in batches of 200
        filter_score_with=None
    )

    if not result:
        print("No reviews found in the first fetch.")
        return

    all_reviews = result
    print(f"Fetched initial batch of {len(result)} reviews. Oldest: {all_reviews[-1]['at']}")

    while continuation_token:
        # Stop fetching if the oldest review in our list is already
        # older than our desired start date.
        if all_reviews[-1]['at'] < start_date:
            print(f"Oldest review found ({all_reviews[-1]['at']}) is before {start_date}. Stopping fetch.")
            break

        result, continuation_token = reviews(
            APP_ID,
            lang='en',
            country='in',
            sort=Sort.NEWEST,
            continuation_token=continuation_token
        )

        if not result:
            print("No more results returned. Stopping fetch.")
            break
        
        all_reviews.extend(result)
        print(f"Fetched new batch. Total reviews: {len(all_reviews)}. Oldest: {all_reviews[-1]['at']}")

    print(f"Total reviews fetched: {len(all_reviews)}")

    # Filter the collected reviews to match the exact date range
    filtered_reviews = []
    for r in all_reviews:
        review_date = r['at']
        # Compare the .date() part for inclusive filtering
        if start_date.date() <= review_date.date() <= target_date.date():
            filtered_reviews.append({
                "review_id": r['reviewId'],
                "content": r['content'],
                "date": r['at'].strftime('%Y-%m-%d'),
                "time": r['at'].strftime('%H:%M:%S'), # Added time for more detail
                "score": r['score'],
                "thumbs_up_count": r['thumbsUpCount'] # Added thumbs up count
            })

    print(f"Found {len(filtered_reviews)} reviews within the specified date range.")

    # Save the filtered data
    with open(RAW_DATA_FILE, 'w', encoding='utf-8') as f:
        json.dump(filtered_reviews, f, indent=2, ensure_ascii=False)
    
    print(f"Successfully saved {len(filtered_reviews)} reviews to {RAW_DATA_FILE}")

def get_daily_batch(date_str: str) -> list:
    """
    Reads the JSON file and returns all reviews for a specific date.
    """
    if not os.path.exists(RAW_DATA_FILE):
        print(f"Error: File {RAW_DATA_FILE} not found.")
        return []

    try:
        with open(RAW_DATA_FILE, 'r', encoding='utf-8') as f:
            all_reviews = json.load(f)
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {RAW_DATA_FILE}.")
        return []

    daily_batch = [r for r in all_reviews if r['date'] == date_str]
    return daily_batch

if __name__ == "__main__":
    print(f"Starting review scrape for {APP_ID} from {START_DATE.date()} to {TARGET_DATE.date()}...")
    scrape_and_save_reviews(start_date=START_DATE, target_date=TARGET_DATE)
    
    # Example: You can still use get_daily_batch to check the data
    # after scraping is complete.
    june_5_reviews = get_daily_batch("2024-06-05")
    print(f"\nFound {len(june_5_reviews)} reviews for 2024-06-05.")
    
    june_30_reviews = get_daily_batch("2024-06-30")
    print(f"Found {len(june_30_reviews)} reviews for 2024-06-30.")
