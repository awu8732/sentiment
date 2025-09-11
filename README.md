# News Sentiment Trading Project

This is a personal machine learning project that forecasts stock price movements and direction based off a combination of news headlines and market feature data. Pre-trained sentiment models like FinBERT are used to quantify the impact of news articles, which are then combined with hourly market data from yfinance. This allows the generation of statistical sentiment features representing the condition of a firm, sector, and market at any hour of the day. Given this was originally a 'what-if' idea that's usually lost in transition, I'm happy to have been able to actually take this idea into fruition. To say this was a learning experience is an understatement: from training a decently-large predictive model to writing my own README! Nevertheless, thanks for taking the time to give this project a look. 

## Project Overview

This project combines natural language processing (NLP) with quantitative finance to:
- Collect financial news from multiple sources (NewsAPI, Alpha Vantage, Reddit)
- Analyze sentiment using pre-trained models (FinBERT, VADER)
- Predict short-term stock returns using a transformer architecture and walk-forward training (PyLightning)
- Simulate portfolio performance based on sentiment-driven signals

## Project Structure

```
news_sentiment_trading/
├── config/           # Configuration files
├── src/              # Source code
│   ├── data/         # Data collection and management
│   ├── managers/     # Data & sentiment function managers
│   ├── models/       # DB types
│   ├── sentiment/    # Sentiment analysis
│   ├── tft/          # ML architecture & training infrastructure
│   └── utils/        # Utilities and helpers
├── scripts/          # Main executable scripts
├── tests/            # Unit tests & quick scripts
├── notebooks/        # Jupyter notebooks for analysis
└── data/             # Data storage
```

## Model Architecture

## Preliminary Results

## Limitations

A primary roadblock was the acquistion of high-fidelity news data, since the free API's imposed both strict rate limits and truncated daily returns. Consequently, the resulting dataset and derived sentiment features were somewhat sparse and spanned only approximately two years, which likely limited the model's capacity to genuinely learn robust directional and correlational signals. As seen above, the model seems to exhibit early performance saturation, suggesting that predictive capacity was constrained more by data richness than model architecture/setup. 

Looking forward, I'd potentially foresee augmenting the feature space with additional statistical and temporal indicators, such as more comprehensive metrics to differentiate pre-market, intraday, and post-market dynamics. Architectural modifications to better capture temporal dependencies (e.g. through enhanced sequence modeling or attention mechanisms) could be warranted, but likely come after improvements to data coverage and feature engineering. 

## Setup Instructions

### 1. Environment Setup
```bash
# Clone the repository
git clone https://github.com/awu8732/sentiment.git
cd news_sentiment_trading

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. API Keys Configuration
Create a `.env` file in the root directory:

```bash
# Required API Keys
NEWSAPI_KEY=your_newsapi_key_here
ALPHA_VANTAGE_KEY=your_alpha_vantage_key_here

# Optional: Reddit API (for additional sentiment data)
REDDIT_CLIENT_ID=your_reddit_client_id
REDDIT_CLIENT_SECRET=your_reddit_client_secret
REDDIT_USER_AGENT=NewssentimentTrader/1.0

# Database path (optional, defaults to data/financial_data.db)
DATABASE_PATH=data/financial_data.db

# Logging level (optional, defaults to INFO)
LOG_LEVEL=INFO
```

### 3. Get API Keys

#### NewsAPI (Required)
1. Visit https://newsapi.org/
2. Sign up for free account (1000 requests/day)
3. Copy your API key to `.env` file

#### Alpha Vantage (Required)
1. Visit https://www.alphavantage.co/
2. Get free API key (5 calls/minute, 500 calls/day)
3. Copy your API key to `.env` file

#### Reddit API (Optional)
1. Visit https://www.reddit.com/prefs/apps
2. Create a new application (script type)
3. Copy client ID and secret to `.env` file

## Usage

### Data Collection
```bash
# Collect data for specific symbols
python scripts/collect_data.py --symbols AAPL GOOGL MSFT --days 30

# Collect data for entire sector
python scripts/collect_data.py --sector technology --days 30

# Collect all available symbols
python scripts/collect_data.py --all --days 30

# Incremental update (last few hours)
python scripts/collect_data.py --symbols AAPL --incremental
```

### Data Summary
```bash
# View data collection summary and quality metrics
python scripts/data_summary.py
```

### Sentiment Analysis
```bash
# Create article sentiments and features (including cross-symbol) for specific symbols
python scripts/analyze_sentiment.py --cross-symbol --symbols AAPL --since 2023-12-31

# Repopulate DB with all sentiment feature data
python scripts/analyze_sentiment.py --all --force
```

### MODEL TRAINING
```bash
# Execute walk-through training script (adjustable in config)
python src/tft/walk_forward_entry.py
```

## Data Sources

- **Stock Prices**: Yahoo Finance (via yfinance)
- **Financial News**: NewsAPI, Alpha Vantage News & Sentiment
- **Social Sentiment**: Reddit (r/stocks, r/investing, etc.)

## Key Features

- **Multi-source data collection** with automatic rate limiting
- **Robust error handling** and logging
- **SQLite database** for efficient data storage
- **Modular architecture** for easy extension
- **Configuration management** via environment variables
- **Data quality validation** and monitoring
