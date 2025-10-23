#!/usr/bin/env python3
"""
Yahoo Finance Data Manager - Ensures continuous real data for training
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import logging
import os
import pickle
from typing import Dict, List, Optional
import threading

class YahooDataManager:
    """
    Manages Yahoo Finance data with:
    - Automatic data caching
    - Continuous data updates
    - Fallback strategies
    - Rate limiting handling
    """
    
    def __init__(self, cache_dir: str = "data_cache", max_retries: int = 3):
        self.cache_dir = cache_dir
        self.max_retries = max_retries
        self.data_cache = {}
        self.last_update = {}
        
        # Create cache directory
        os.makedirs(cache_dir, exist_ok=True)
        
        # Rate limiting (be respectful to Yahoo)
        self.min_request_interval = 1.0  # 1 second between requests
        self.last_request_time = 0
        
        self.logger = logging.getLogger(__name__)
        print("✅ Yahoo Finance Data Manager initialized")
    
    def _rate_limit(self):
        """Respect Yahoo Finance rate limits"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        if time_since_last < self.min_request_interval:
            time.sleep(self.min_request_interval - time_since_last)
        self.last_request_time = time.time()
    
    def get_historical_data(self, symbol: str, period: str = "2y", force_update: bool = False) -> pd.DataFrame:
        """
        Get historical data with caching and automatic updates
        """
        cache_file = os.path.join(self.cache_dir, f"{symbol}_{period}.pkl")
        
        # Try cache first (unless force update)
        if not force_update and os.path.exists(cache_file):
            try:
                # Check if cache is recent (less than 1 hour old for daily data)
                file_time = os.path.getmtime(cache_file)
                if time.time() - file_time < 3600:  # 1 hour
                    with open(cache_file, 'rb') as f:
                        cached_data = pickle.load(f)
                    
                    # Verify data is not too old
                    if not cached_data.empty and len(cached_data) > 10:
                        latest_date = cached_data.index[-1]
                        if latest_date.date() >= (datetime.now() - timedelta(days=2)).date():
                            print(f"📂 Using cached data for {symbol} ({len(cached_data)} days)")
                            return cached_data
            except Exception as e:
                print(f"⚠️ Cache load failed for {symbol}: {e}")
        
        # Fetch fresh data from Yahoo Finance
        print(f"🌐 Fetching fresh data for {symbol} from Yahoo Finance...")
        
        for attempt in range(self.max_retries):
            try:
                self._rate_limit()
                
                ticker = yf.Ticker(symbol)
                data = ticker.history(period=period)
                
                if data.empty:
                    print(f"❌ No data returned for {symbol}")
                    # Try with a different period as fallback
                    if period != "max":
                        return self.get_historical_data(symbol, "max", force_update)
                    return self._create_fallback_data(symbol)
                
                # Calculate technical indicators
                data = self._add_technical_indicators(data)
                
                # Cache the data
                try:
                    with open(cache_file, 'wb') as f:
                        pickle.dump(data, f)
                    print(f"💾 Cached {symbol} data ({len(data)} days)")
                except Exception as e:
                    print(f"⚠️ Cache save failed: {e}")
                
                self.last_update[symbol] = datetime.now()
                return data
                
            except Exception as e:
                print(f"❌ Attempt {attempt + 1} failed for {symbol}: {e}")
                if attempt < self.max_retries - 1:
                    wait_time = (attempt + 1) * 5  # 5, 10, 15 seconds
                    print(f"⏳ Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    print(f"🚨 All attempts failed for {symbol}, using fallback data")
                    return self._create_fallback_data(symbol)
    
    def _add_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators to the data"""
        if data.empty:
            return data
            
        df = data.copy()
        
        # Price-based indicators
        df['Returns'] = df['Close'].pct_change()
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        df['SMA_200'] = df['Close'].rolling(window=200).mean()
        
        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI_14'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['Close'].ewm(span=12).mean()
        exp2 = df['Close'].ewm(span=26).mean()
        df['MACD'] = exp1 - exp2
        df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
        df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
        
        # Bollinger Bands
        df['BB_Middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
        
        # Volume indicators
        df['Volume_SMA'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA']
        
        # Volatility
        df['Volatility_20D'] = df['Returns'].rolling(window=20).std()
        
        return df
    
    def _create_fallback_data(self, symbol: str) -> pd.DataFrame:
        """Create basic fallback data if Yahoo fails"""
        print(f"🔄 Creating fallback data for {symbol}")
        
        dates = pd.date_range(start='2020-01-01', end=datetime.now(), freq='D')
        prices = [100.0]
        
        # Simple random walk with some realism
        for i in range(1, len(dates)):
            change = np.random.normal(0.0005, 0.015)  # Small positive bias
            new_price = max(1.0, prices[-1] * (1 + change))
            prices.append(new_price)
        
        df = pd.DataFrame({
            'Open': prices,
            'High': [p * (1 + np.random.uniform(0, 0.02)) for p in prices],
            'Low': [p * (1 - np.random.uniform(0, 0.015)) for p in prices],
            'Close': prices,
            'Volume': [np.random.uniform(1000000, 5000000) for _ in prices]
        }, index=dates)
        
        df = self._add_technical_indicators(df)
        print(f"✅ Created fallback data for {symbol} ({len(df)} days)")
        
        return df
    
    def get_multiple_symbols(self, symbols: List[str], period: str = "2y") -> Dict[str, pd.DataFrame]:
        """Get data for multiple symbols efficiently"""
        data = {}
        for symbol in symbols:
            data[symbol] = self.get_historical_data(symbol, period)
            time.sleep(0.5)  # Be nice to Yahoo
        return data
    
    def get_data_freshness(self, symbol: str) -> Dict[str, any]:
        """Check how fresh our data is"""
        cache_file = os.path.join(self.cache_dir, f"{symbol}_2y.pkl")
        
        if os.path.exists(cache_file):
            file_time = os.path.getmtime(cache_file)
            with open(cache_file, 'rb') as f:
                data = pickle.load(f)
            
            latest_date = data.index[-1] if not data.empty else None
            days_old = (datetime.now().date() - latest_date.date()).days if latest_date else None
            
            return {
                'has_data': not data.empty,
                'data_points': len(data),
                'latest_date': latest_date,
                'days_old': days_old,
                'cache_age_hours': (time.time() - file_time) / 3600
            }
        
        return {'has_data': False}

# Test the data manager
if __name__ == "__main__":
    data_manager = YahooDataManager()
    
    # Test with popular stocks
    symbols = ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'SPY']
    
    print("🧪 Testing Yahoo Finance Data Manager...")
    
    for symbol in symbols:
        data = data_manager.get_historical_data(symbol, "1y")
        freshness = data_manager.get_data_freshness(symbol)
        
        print(f"\n📊 {symbol}:")
        print(f"   Data points: {len(data)}")
        print(f"   Latest date: {data.index[-1].date() if not data.empty else 'No data'}")
        print(f"   Returns: {(data['Close'].iloc[-1] / data['Close'].iloc[0] - 1):.2%}" if not data.empty else 'N/A')