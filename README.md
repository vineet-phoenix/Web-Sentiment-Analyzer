# Web Sentiment Analyzer

A Streamlit app that predicts emotions from pasted text or content scraped from a URL using Crawl4AI Cloud.

## Setup

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Add your Crawl4AI Cloud API key to `.env`:

   ```dotenv
   CRAWL4AI_API_KEY=your_crawl4ai_api_key
   ```

   Get an API key from the [Crawl4AI dashboard](https://api.crawl4ai.com/dashboard). The `.env` file is excluded from Git.

3. Start the app:

   ```bash
   streamlit run app.py
   ```

Enter a URL to scrape its content with Crawl4AI Cloud, or paste text directly to analyze it.
