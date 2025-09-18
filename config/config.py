import os
from typing import Dict, List
from dotenv import load_dotenv

load_dotenv()   

class Config:
    """Main configuration class"""
    
    # Database settings
    DATABASE_PATH = os.getenv('DATABASE_PATH', 'data/financial_data.db')
    
    # API Keys (should be set as environment variables)
    API_KEYS = {
        'newsapi': os.getenv('NEWSAPI_KEY'),
        'alpha_vantage': os.getenv('ALPHA_VANTAGE_KEY'),
        'reddit_client_id': os.getenv('REDDIT_CLIENT_ID'),
        'reddit_client_secret': os.getenv('REDDIT_CLIENT_SECRET'),
        'reddit_user_agent': os.getenv('REDDIT_USER_AGENT', 'NewssentimentTrader/1.0')
    }
    
    # Data collection settings
    DEFAULT_LOOKBACK_DAYS = 30
    STOCK_INTERVAL = "1h"
    STOCK_PERIOD = "3d"
    
    # Rate limiting (seconds)
    RATE_LIMITS = {
        'newsapi': 1.0,
        'alpha_vantage': 12.0,  # 5 calls per minute
        'reddit': 1.0,
        'yfinance': 0.1
    }
    
    # Logging
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    LOG_FILE = 'logs/trading_bot.log'

    VERBOSE = False
    
    # Model settings
    MODEL_CONFIGS = {
        'data': {
            'start_date': "2024-01-01",
            'end_date': "2025-08-25",
            'max_encoder_length': 60,
            'max_prediction_length': 5,
            'lookback': 256,
            'split': {
                'train': 0.6,
                'val': 0.2,
                'test': 0.2,
                'min_timestamps': 100
            }
        },
        'architecture': {
            'hidden_size': 64,
            'd_model': 256,
            'attention_head_size': 5,
            'n_heads': 8,
            'n_layers': 3,
            'dropout': 0.25,
        },
        'training': {
            'epochs': 12,
            'batch_size': 512,
            'num_workers': 4,
            'loss': 'portfolio_mix',
            'loss_ratio': 0.1,
            'learning_rate': 1e-5,
            'weight_decay': 1e-5,
            'amp': True,
            'refit': False,
            'log_interval': 50
        }
    }
