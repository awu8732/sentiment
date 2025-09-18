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

The Temporal Fusion Transformer(TFT) implementation here is designed as a multi-horizon time series forecasting architecture that combines temporal attention mechanisms with dynamic feature selection. The model processes both time-varying input sequeneces and static contextual information to generate simultaneous predictions across the chosen forecast horizons of 1- and 5-days. This is particularly well-suited for financial time-series applications (where short and medium-term predictions are invaluable).

As a brief synopsis, the architecture begins with a Variable Selection Network that attempts to learn feature importance weights dynamically at each time step. Selected features are projected into higher-dimensional embeddings and temporal input for later model layers. 

The temporal processing core consists of stacked transformer blocks with causal multi-head self attention. Each block contains the standard transformer components (ie. attention, feed-forward, layer normalization, etc.) Note how the causal masking is critical for financial applications as it prevents the model from utilizing future information that is clearly not available in the present. 

Static contextual information is primarily integrated with a flexible system handling both categorical and continuous time-invariant features (ie. market hours category). It is combined with the final temporal representation using a Gated Residual Network (GRN), which provides sophisticated gating mechanisms to control information flow. 

For multi-horizon forecasting, the model extracts context from the final time step of the temporal blocks and feeds it through separate linear output heads, one for either prediction horizon. This design enables oint trianing across different, modifiable prediction windows, thereby improving generalization and the model's ability to learn shared data augmentations. 

The loss function design has several options to chooose from, supporting multiple configurations optimized for finanical time series training. Beyond standard MSE and Huber losses, the implementation includes a correlational loss that maximizes Perason correlation between predictions and targets, and a portfolio mix that combines correlation preservation, horizon-specific MSE, and directional accuracy penalties (under modifiable weights). 

Below is a crude character diagram of the model flow:

Input Features [B, L, F] + Static Features [B, S]
    |
    ↓
Variable Selection Network
    |
    ↓ [B, L, D]
Temporal Attention Blocks (N layers)
    |
    ├─→ Multi-Head Attention (causal)
    ├─→ Feed-Forward Network
    └─→ Residual + LayerNorm
    |
    ↓ [B, L, D]
Context Extraction (final timestep) [B, D]
    |
    ↓
Static Integration via GRN
    |
    ├─→ Static Embedding/Linear [B, D]
    └─→ Gated Residual Network
    |
    ↓ [B, D]
Multi-Horizon Output Heads
    |
    ├─→ Head_1d → [B, 1]
    └─→ Head_5d → [B, 1]
    |
    ↓
Final Predictions [B, H]

where B is batch size, L is sequence length, F is input feature size, D is model dimension, S is static feature size, and H is number of horizons

## Preliminary Results

The model was trained with a walk-forward validation methodology that simualtes realistic deployment conditions by maintaining a strict temporal ordering. The training process consists of repeated monthly rolling windows where the training set continuously expands whil validation & test preiods advanced forward in time. This appraoch prevents data leakage whilst also providing robust out-of-sample evaluation across different market regimes. Rather than simply adding more epochs, the system employs both a fine-tuning and refit option to adapt to new market conditions effiicently. The variable selection and early temporal attention layers are effectively frozen while the final temporal blocks, static integration components, and output heads are retrianed under a reduced learning rate (0.1 x base rate). 

The typical training setup runs under a 70/15/15 split from January 2024 to August 2025. The model architecture is set at 256-dimensional embeddings across 3 temporal attention layers with 8 heads each. Training utilizes a 256-timestep lookback window with 512-sample batches and a mixed portfolio loss option. 

Below are a few abbreviated results from training:

| Step | Type | Split | Corr 1d | Corr 5d | Dir Acc 1d | Dir Acc 5d | MAE 1d | MAE 5d | Portfolio Ret 1d | Portfolio Ret 5d |
|------|------|-------|---------|---------|------------|------------|--------|--------|------------------|------------------|
| 0 | Initial | Test | -0.027 | -0.078 | 49.2% | 44.8% | 0.058 | 0.110 | -0.011% | -0.214% |
| 0 | Initial | Val | 0.022 | 0.030 | 51.2% | 45.1% | 0.043 | 0.077 | 0.214% | -0.120% |
| 2 | Fine-tune | Test | 0.065 | 0.014 | 50.8% | 100.0%* | 0.261 | 0.494 | -0.228% | 1.571% |
| 2 | Fine-tune | Val | -0.072 | 0.232 | 0.0%* | 98.5% | 0.248 | 0.483 | -0.317% | 0.640% |

| Step | Type | Split | Corr 1d | Corr 5d | Dir Acc 1d | Dir Acc 5d | MAE 1d | MAE 5d | Portfolio Ret 1d | Portfolio Ret 5d |
|------|------|-------|---------|---------|------------|------------|--------|--------|------------------|------------------|
| 0 | Initial | Test | 0.004 | 0.018 | 52.2% | 53.5% | 0.081 | 0.076 | 0.031% | 0.087% |
| 0 | Initial | Val | 0.049 | 0.056 | 50.2% | 54.1% | 0.030 | 0.049 | 0.048% | 0.267% |
| 1 | Fine-tune | Test | -0.089 | 0.733 | 41.2% | 100.0%* | 0.031 | 0.189 | 0.011% | 2.240% |
| 1 | Fine-tune | Val | -0.945 | -0.878 | 59.3% | 71.2% | 0.097 | 0.060 | -0.033% | 0.241% |
| 2 | Fine-tune | Test | -0.304 | -0.177 | 100.0%* | 100.0%* | 0.003 | 0.045 | 1.806% | 3.385% |

*Indicates potential data anomalies requiring further investigation

## Limitations

A primary roadblock was the acquistion of high-fidelity news data, since the free API's imposed both strict rate limits and truncated daily returns. Consequently, the resulting dataset and derived sentiment features were somewhat sparse and spanned only approximately two years, which likely limited the model's capacity to genuinely learn robust directional and correlational signals. As seen above, the model seems to exhibit an early performance saturation, suggesting that its predictive capacity was constrained more by data richness than model architecture/setup. 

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

### Model Training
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
