"""
Live Data Feed - Real-time and historical data from Yahoo Finance
"""

import yfinance as yf
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime, timedelta
import time
import threading
from collections import deque

class LiveDataFeed:
    """
    Real-time and historical market data from Yahoo Finance
    Provides live updates and technical indicators
    """
    
    def __init__(self, 
                 symbols: List[str] = None,
                 update_interval: int = 60,  # seconds
                 history_days: int = 365):
        
        self.symbols = symbols or ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'SPY']
        self.update_interval = update_interval
        self.history_days = history_days
        
        # Data storage
        self.historical_data = {}
        self.live_data = {}
        self.technical_indicators = {}
        self.data_buffer = {symbol: deque(maxlen=100) for symbol in self.symbols}
        
        # Live update control
        self.is_running = False
        self.update_thread = None
        
        # Cache management
        self.last_update = {}
        self.data_cache = {}
        
        self.logger = logging.getLogger(__name__)
        
        # Initialize historical data
        self._initialize_historical_data()
    
    def _initialize_historical_data(self):
        """Load historical data for all symbols"""
        self.logger.info("Loading historical market data...")
        
        for symbol in self.symbols:
            try:
                # Get historical data
                ticker = yf.Ticker(symbol)
                hist_data = ticker.history(period=f"{self.history_days}d")
                
                if not hist_data.empty:
                    self.historical_data[symbol] = hist_data
                    
                    # Calculate technical indicators
                    self.technical_indicators[symbol] = self._calculate_technical_indicators(hist_data)
                    
                    # Initialize live data with latest values
                    self.live_data[symbol] = self._get_latest_data(hist_data)
                    
                    self.logger.info(f"Loaded data for {symbol}: {len(hist_data)} days")
                else:
                    self.logger.warning(f"No data available for {symbol}")
                    
            except Exception as e:
                self.logger.error(f"Error loading data for {symbol}: {e}")
    
    def _calculate_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate technical indicators for historical data"""
        indicators = df.copy()
        
        # Moving averages
        indicators['SMA_20'] = indicators['Close'].rolling(window=20).mean()
        indicators['SMA_50'] = indicators['Close'].rolling(window=50).mean()
        indicators['SMA_200'] = indicators['Close'].rolling(window=200).mean()
        
        # RSI
        indicators['RSI_14'] = self._calculate_rsi(indicators['Close'], 14)
        
        # MACD
        indicators['MACD'], indicators['MACD_Signal'], indicators['MACD_Hist'] = self._calculate_macd(indicators['Close'])
        
        # Bollinger Bands
        indicators['BB_Upper'], indicators['BB_Lower'] = self._calculate_bollinger_bands(indicators['Close'])
        
        # Volume indicators
        indicators['Volume_SMA'] = indicators['Volume'].rolling(window=20).mean()
        indicators['Volume_Ratio'] = indicators['Volume'] / indicators['Volume_SMA']
        
        # Price changes
        indicators['Daily_Return'] = indicators['Close'].pct_change()
        indicators['Volatility_20D'] = indicators['Daily_Return'].rolling(window=20).std()
        
        return indicators
    
    def _calculate_rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """Calculate Relative Strength Index"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_macd(self, prices: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Calculate MACD indicator"""
        exp1 = prices.ewm(span=12).mean()
        exp2 = prices.ewm(span=26).mean()
        macd = exp1 - exp2
        signal = macd.ewm(span=9).mean()
        histogram = macd - signal
        return macd, signal, histogram
    
    def _calculate_bollinger_bands(self, prices: pd.Series, window: int = 20) -> Tuple[pd.Series, pd.Series]:
        """Calculate Bollinger Bands"""
        sma = prices.rolling(window=window).mean()
        std = prices.rolling(window=window).std()
        upper_band = sma + (std * 2)
        lower_band = sma - (std * 2)
        return upper_band, lower_band
    
    def _get_latest_data(self, df: pd.DataFrame) -> Dict[str, float]:
        """Extract latest data point from historical data"""
        if df.empty:
            return {}
        
        latest = df.iloc[-1]
        return {
            'symbol': df.index[-1].strftime('%Y-%m-%d'),
            'open': float(latest['Open']),
            'high': float(latest['High']),
            'low': float(latest['Low']),
            'close': float(latest['Close']),
            'volume': float(latest['Volume']),
            'timestamp': datetime.now()
        }
    
    def start_live_updates(self):
        """Start live data updates in background thread"""
        if self.is_running:
            self.logger.warning("Live updates already running")
            return
        
        self.is_running = True
        self.update_thread = threading.Thread(target=self._update_loop, daemon=True)
        self.update_thread.start()
        self.logger.info("Started live data updates")
    
    def stop_live_updates(self):
        """Stop live data updates"""
        self.is_running = False
        if self.update_thread:
            self.update_thread.join(timeout=10)
        self.logger.info("Stopped live data updates")
    
    def _update_loop(self):
        """Background thread for live data updates"""
        while self.is_running:
            try:
                self._update_live_data()
                time.sleep(self.update_interval)
            except Exception as e:
                self.logger.error(f"Error in update loop: {e}")
                time.sleep(30)  # Wait longer on error
    
    def _update_live_data(self):
        """Update live data for all symbols"""
        for symbol in self.symbols:
            try:
                ticker = yf.Ticker(symbol)
                
                # Get current market data
                info = ticker.info
                history = ticker.history(period="1d", interval="1m")
                
                if not history.empty:
                    latest = history.iloc[-1]
                    
                    live_data = {
                        'symbol': symbol,
                        'open': float(latest['Open']),
                        'high': float(latest['High']),
                        'low': float(latest['Low']),
                        'close': float(latest['Close']),
                        'volume': float(latest['Volume']),
                        'timestamp': datetime.now(),
                        'market_cap': info.get('marketCap'),
                        'pe_ratio': info.get('trailingPE'),
                        'day_change': info.get('regularMarketChange'),
                        'day_change_pct': info.get('regularMarketChangePercent')
                    }
                    
                    # Update live data
                    self.live_data[symbol] = live_data
                    
                    # Add to buffer for real-time analysis
                    self.data_buffer[symbol].append(live_data)
                    
                    self.last_update[symbol] = datetime.now()
                    
            except Exception as e:
                self.logger.error(f"Error updating {symbol}: {e}")
    
    def get_current_price(self, symbol: str) -> Optional[float]:
        """Get current price for a symbol"""
        if symbol in self.live_data:
            return self.live_data[symbol].get('close')
        return None
    
    def get_historical_prices(self, 
                            symbol: str, 
                            period: str = "1y") -> Optional[pd.DataFrame]:
        """Get historical price data"""
        try:
            ticker = yf.Ticker(symbol)
            return ticker.history(period=period)
        except Exception as e:
            self.logger.error(f"Error getting historical data for {symbol}: {e}")
            return None
    
    def get_technical_indicators(self, symbol: str) -> Dict[str, float]:
        """Get current technical indicators for a symbol"""
        if symbol not in self.technical_indicators:
            return {}
        
        indicators_df = self.technical_indicators[symbol]
        if indicators_df.empty:
            return {}
        
        latest = indicators_df.iloc[-1]
        
        return {
            'sma_20': float(latest.get('SMA_20', 0)),
            'sma_50': float(latest.get('SMA_50', 0)),
            'sma_200': float(latest.get('SMA_200', 0)),
            'rsi_14': float(latest.get('RSI_14', 50)),
            'macd': float(latest.get('MACD', 0)),
            'macd_signal': float(latest.get('MACD_Signal', 0)),
            'macd_hist': float(latest.get('MACD_Hist', 0)),
            'bb_upper': float(latest.get('BB_Upper', 0)),
            'bb_lower': float(latest.get('BB_Lower', 0)),
            'volume_ratio': float(latest.get('Volume_Ratio', 1)),
            'volatility_20d': float(latest.get('Volatility_20D', 0))
        }
    
    def get_market_state(self, symbol: str) -> Dict[str, Any]:
        """Get comprehensive market state for a symbol"""
        current_data = self.live_data.get(symbol, {})
        technicals = self.get_technical_indicators(symbol)
        
        # Calculate market regime
        volatility = technicals.get('volatility_20d', 0.15)
        if volatility > 0.25:
            regime = "high_volatility"
        elif volatility > 0.15:
            regime = "medium_volatility"
        else:
            regime = "low_volatility"
        
        # Trend analysis
        price = current_data.get('close', 0)
        sma_20 = technicals.get('sma_20', price)
        sma_50 = technicals.get('sma_50', price)
        
        if price > sma_20 > sma_50:
            trend = "strong_uptrend"
        elif price > sma_20:
            trend = "weak_uptrend"
        elif price < sma_20 < sma_50:
            trend = "strong_downtrend"
        elif price < sma_20:
            trend = "weak_downtrend"
        else:
            trend = "sideways"
        
        return {
            'symbol': symbol,
            'current_price': price,
            'volume': current_data.get('volume', 0),
            'market_cap': current_data.get('market_cap'),
            'pe_ratio': current_data.get('pe_ratio'),
            'day_change_pct': current_data.get('day_change_pct', 0),
            'technicals': technicals,
            'market_regime': regime,
            'trend': trend,
            'timestamp': current_data.get('timestamp', datetime.now())
        }
    
    def get_portfolio_data(self, symbols: List[str] = None) -> Dict[str, Dict]:
        """Get market data for multiple symbols (portfolio view)"""
        symbols = symbols or self.symbols
        portfolio_data = {}
        
        for symbol in symbols:
            portfolio_data[symbol] = self.get_market_state(symbol)
        
        # Calculate overall market metrics
        changes = [data['day_change_pct'] for data in portfolio_data.values() 
                  if data['day_change_pct'] is not None]
        avg_change = np.mean(changes) if changes else 0
        
        portfolio_data['_market_summary'] = {
            'average_change': avg_change,
            'timestamp': datetime.now(),
            'symbol_count': len(symbols)
        }
        
        return portfolio_data
    
    def is_market_open(self) -> bool:
        """Check if US stock market is currently open"""
        now = datetime.now()
        # Simple check: market hours 9:30 AM - 4:00 PM ET, Mon-Fri
        # Note: This is simplified - would need timezone handling for production
        if now.weekday() >= 5:  # Saturday or Sunday
            return False
        
        hour = now.hour
        return 9 <= hour < 16  # 9 AM to 4 PM
    
    def get_data_quality(self) -> Dict[str, Any]:
        """Get data feed quality metrics"""
        now = datetime.now()
        quality_metrics = {
            'total_symbols': len(self.symbols),
            'live_data_available': len(self.live_data),
            'historical_data_available': len(self.historical_data),
            'last_update_times': {},
            'data_freshness': {}
        }
        
        for symbol in self.symbols:
            last_update = self.last_update.get(symbol)
            if last_update:
                minutes_ago = (now - last_update).total_seconds() / 60
                quality_metrics['last_update_times'][symbol] = f"{minutes_ago:.1f} minutes ago"
                quality_metrics['data_freshness'][symbol] = minutes_ago < 5  # Fresh if <5 minutes
        
        return quality_metrics