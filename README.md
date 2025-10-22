# Assemblage


A production-grade agentic AI system for analyzing app store reviews and generating actionable trend reports. Built for automated topic discovery, intelligent deduplication, and time-series analysis of customer feedback.

[Google Drive link of recording](https://drive.google.com/file/d/1zhxXwvVF_p2QBx4pdv_-_-qOm7_Xf9J3/view?usp=sharing)

## Overview
Assemblage processes thousands of app store reviews to identify trending issues, feature requests, and feedback patterns. The system employs a multi-agent architecture where specialized AI agents handle clustering, keyword extraction, topic naming, deduplication, and trend analysis.

## Quick Setup
1. Setup .env file with your openai key
2. ```conda create -n assemblage python=3.11```
3. ```conda activate assemblage```
4. ```pip install -r requirements.txt```
5. Open scrap.py and change the following parameters:
   1. RAW_DATA_FILE - name of the file where you want to save scraped data.
   2. APP_ID - get this from the play store page of the app you want to scrap. 
   3. START_DATE 
   4. TARGET_DATE 
   5. Go for a coffee break while reviews are being stored.
   6. move the scraped file to ```data/raw```
6. Run ```python run_analysis.py data/raw/reviews.json 2025-09-30```\
   Usage ```python run_analysis.py $path-to-scraped-json $date-to-start-analysing-from```

## Architecture

The pipeline consists of seven sequential stages:

- Preprocessing - Text normalization, deduplication, and language filtering
- Embedding Generation - Semantic vector representation using sentence transformers
- Clustering - Density-based topic discovery with HDBSCAN
- Keyword Extraction - Representative term identification using KeyBERT
- Topic Naming - LLM-based batch naming via GPT-4o-mini (minimal $0.0002 cost)
- Deduplication - Multi-factor similarity scoring to merge duplicate topics
- Trend Analysis - Frequency table generation for T-30 to T date range

## Technical Stack

- Embeddings: sentence-transformers/all-MiniLM-L6-v2 (384-dimensional)
- Clustering: HDBSCAN (density-based, parameter-free)
- Keyword Extraction: KeyBERT with c-TF-IDF fallback
- Topic Naming: OpenAI GPT-4o-mini (batch processing)
- Storage: SQLite with indexed queries and embedding cache

## Code Excerpt 
![alt text](https://github.com/stonedseeker/Assemblage/blob/main/code_run.png?raw=true)
