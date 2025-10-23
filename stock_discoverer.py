#!/usr/bin/env python3
"""
Automated Stock Discovery - Finds and categorizes stocks automatically
"""

import yfinance as yf
import pandas as pd
import numpy as np
import requests
import time
import logging
from typing import List, Dict, Tuple
import json
import os
from datetime import datetime

class StockDiscoverer:
    """
    Automatically discovers stocks from various sources and categorizes them
    """
    
    def __init__(self, cache_dir: str = "stock_cache"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        
        # Known stock lists and ETFs that contain many stocks
        self.etf_holdings = {
            'SPY': 'S&P 500', 'QQQ': 'NASDAQ 100', 'DIA': 'Dow Jones', 
            'IWM': 'Russell 2000', 'VTI': 'Total Stock Market',
            'VOO': 'S&P 500 ETF', 'IVV': 'S&P 500', 'VUG': 'Growth Stocks',
            'VTV': 'Value Stocks', 'VOOG': 'S&P 500 Growth', 'VOOV': 'S&P 500 Value'
        }
        
        self.sector_etfs = {
            'XLK': 'Technology', 'XLV': 'Healthcare', 'XLE': 'Energy',
            'XLF': 'Financial', 'XLI': 'Industrial', 'XLP': 'Consumer Staples',
            'XLY': 'Consumer Discretionary', 'XLU': 'Utilities', 'XLRE': 'Real Estate',
            'XLB': 'Materials', 'XLC': 'Communication'
        }
        
        self.logger = logging.getLogger(__name__)
    
    def get_etf_holdings(self, etf_symbol: str) -> List[str]:
        """Get stock holdings from an ETF"""
        cache_file = os.path.join(self.cache_dir, f"{etf_symbol}_holdings.json")
        
        # Try cache first
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'r') as f:
                    return json.load(f)
            except:
                pass
        
        try:
            print(f"🔍 Discovering stocks from {etf_symbol}...")
            etf = yf.Ticker(etf_symbol)
            
            # Try different methods to get holdings
            holdings = []
            
            # Method 1: From Yahoo Finance
            try:
                holdings_data = etf.get_holdings()
                if holdings_data is not None and not holdings_data.empty:
                    holdings = holdings_data.index.tolist()[:50]  # Top 50 holdings
            except:
                pass
            
            # Method 2: From info
            if not holdings:
                try:
                    info = etf.info
                    if 'holdings' in info:
                        holdings = info['holdings'][:50]
                except:
                    pass
            
            # Method 3: Known top holdings for major ETFs
            if not holdings:
                known_holdings = {
                    'SPY': ['AAPL', 'MSFT', 'AMZN', 'GOOGL', 'GOOG', 'TSLA', 'BRK-B', 'UNH', 'JNJ', 'XOM',
                           'JPM', 'V', 'NVDA', 'PG', 'HD', 'CVX', 'LLY', 'MA', 'ABBV', 'MRK'],
                    'QQQ': ['AAPL', 'MSFT', 'AMZN', 'GOOGL', 'GOOG', 'TSLA', 'NVDA', 'META', 'AVGO', 'PEP',
                           'COST', 'TMUS', 'CSCO', 'ADBE', 'TXN', 'CMCSA', 'AMGN', 'HON', 'NFLX', 'QCOM'],
                    'DIA': ['UNH', 'GS', 'MSFT', 'HD', 'AMGN', 'CAT', 'MCD', 'V', 'HON', 'CRM',
                           'TRV', 'BA', 'JPM', 'AXP', 'IBM', 'JNJ', 'PG', 'DIS', 'WMT', 'CVX']
                }
                holdings = known_holdings.get(etf_symbol, [])
            
            # Cache the results
            with open(cache_file, 'w') as f:
                json.dump(holdings, f)
            
            print(f"✅ Found {len(holdings)} stocks in {etf_symbol}")
            return holdings
            
        except Exception as e:
            print(f"❌ Failed to get holdings for {etf_symbol}: {e}")
            return []
    
    def discover_all_stocks(self) -> Dict[str, List[str]]:
        """Discover stocks from multiple sources"""
        all_stocks = {}
        
        print("🚀 Starting automated stock discovery...")
        
        # Get stocks from major ETFs
        for etf, description in self.etf_holdings.items():
            stocks = self.get_etf_holdings(etf)
            if stocks:
                all_stocks[f"etf_{etf}"] = {
                    'stocks': stocks,
                    'description': description,
                    'count': len(stocks)
                }
                time.sleep(1)  # Be nice to Yahoo
        
        # Get stocks from sector ETFs
        for etf, sector in self.sector_etfs.items():
            stocks = self.get_etf_holdings(etf)
            if stocks:
                all_stocks[f"sector_{sector.lower()}"] = {
                    'stocks': stocks,
                    'description': f"{sector} Sector",
                    'count': len(stocks)
                }
                time.sleep(1)
        
        # Add some popular individual stocks that might be missed
        popular_stocks = ['TSLA', 'NVDA', 'AMD', 'MRNA', 'SHOP', 'NET', 'SNOW', 'DDOG', 'CRWD', 'ZS']
        all_stocks['popular_individual'] = {
            'stocks': popular_stocks,
            'description': 'Popular Individual Stocks',
            'count': len(popular_stocks)
        }
        
        # Save discovery results
        with open(os.path.join(self.cache_dir, 'discovered_stocks.json'), 'w') as f:
            json.dump(all_stocks, f, indent=2)
        
        total_stocks = sum(category['count'] for category in all_stocks.values())
        print(f"🎉 Discovery complete: Found {total_stocks} unique stocks across {len(all_stocks)} categories")
        
        return all_stocks
    
    def get_next_training_universe(self, last_trained: str = None) -> Tuple[str, List[str]]:
        """Get the next stock universe to train on"""
        discovered_file = os.path.join(self.cache_dir, 'discovered_stocks.json')
        
        # If no discovery yet, do discovery first
        if not os.path.exists(discovered_file):
            all_stocks = self.discover_all_stocks()
        else:
            with open(discovered_file, 'r') as f:
                all_stocks = json.load(f)
        
        # Get all available universes
        universes = list(all_stocks.keys())
        
        if not universes:
            # Fallback to basic tech stocks
            return 'fallback_tech', ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'TSLA', 'NVDA']
        
        # If no last trained, start with first universe
        if last_trained is None:
            next_universe = universes[0]
        else:
            # Find next universe in rotation
            try:
                current_index = universes.index(last_trained)
                next_index = (current_index + 1) % len(universes)
                next_universe = universes[next_index]
            except ValueError:
                next_universe = universes[0]
        
        stocks = all_stocks[next_universe]['stocks']
        description = all_stocks[next_universe]['description']
        
        print(f"🔄 Next training universe: {next_universe} ({description})")
        print(f"📊 Stocks: {', '.join(stocks[:10])}{'...' if len(stocks) > 10 else ''}")
        
        return next_universe, stocks
    
    def validate_stocks(self, stocks: List[str]) -> List[str]:
        """Validate that stocks actually have data available"""
        valid_stocks = []
        
        print(f"🔍 Validating {len(stocks)} stocks...")
        
        for stock in stocks:
            try:
                # Quick check if data is available
                ticker = yf.Ticker(stock)
                info = ticker.info
                
                # Basic validation checks
                if (info.get('regularMarketPrice') and 
                    info.get('marketCap', 0) > 1000000000 and  # At least $1B market cap
                    info.get('averageVolume', 0) > 100000):     # Reasonable volume
                    valid_stocks.append(stock)
                else:
                    print(f"  ⚠️  Skipping {stock}: insufficient data")
                    
            except Exception as e:
                print(f"  ❌ Failed to validate {stock}: {e}")
            
            time.sleep(0.5)  # Be nice to Yahoo
        
        print(f"✅ Validated {len(valid_stocks)}/{len(stocks)} stocks")
        return valid_stocks

# Test the discoverer
if __name__ == "__main__":
    discoverer = StockDiscoverer()
    all_stocks = discoverer.discover_all_stocks()
    
    print("\n📋 Discovered Stock Categories:")
    for category, data in all_stocks.items():
        print(f"  {category}: {data['count']} stocks - {data['description']}")
    
    # Test rotation
    print("\n🔄 Testing rotation:")
    last = None
    for _ in range(5):
        next_universe, stocks = discoverer.get_next_training_universe(last)
        print(f"  Next: {next_universe} ({len(stocks)} stocks)")
        last = next_universe