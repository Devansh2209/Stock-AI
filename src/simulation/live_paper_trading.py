"""
Live Paper Trading - Real-time simulated trading with live market data
"""

import threading
import time
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from datetime import datetime, timedelta
import logging
from dataclasses import dataclass
from collections import deque, defaultdict
import queue

from ..environment.live_data_feed import LiveDataFeed
from ..agent.trading_agent import TradingAgent
from ..environment.portfolio_tracker import PortfolioTracker
from .performance_analyzer import PerformanceAnalyzer

@dataclass
class PaperTradingSession:
    """Live paper trading session configuration"""
    session_id: str
    initial_capital: float
    symbols: List[str]
    trading_hours: Tuple[str, str] = ("09:30", "16:00")  # ET
    max_position_size: float = 0.1  # 10% per position
    commission: float = 0.001  # 0.1% per trade
    update_interval: int = 60  # seconds

class LivePaperTrading:
    """
    Real-time paper trading system with live market data
    Simulates actual trading with realistic execution and market impact
    """
    
    def __init__(self,
                 data_feed: LiveDataFeed,
                 session: PaperTradingSession):
        
        self.data_feed = data_feed
        self.session = session
        
        # Trading components
        self.portfolio_tracker = PortfolioTracker(session.initial_capital)
        self.performance_analyzer = PerformanceAnalyzer()
        
        # Trading state
        self.is_running = False
        self.trading_thread = None
        self.current_prices = {}
        self.pending_orders = queue.Queue()
        
        # Monitoring
        self.performance_history = []
        self.trade_history = []
        self.market_data_history = defaultdict(lambda: deque(maxlen=1000))
        
        # Risk management
        self.daily_pnl_limit = session.initial_capital * 0.05  # 5% daily loss limit
        self.position_limits = {symbol: session.initial_capital * session.max_position_size 
                               for symbol in session.symbols}
        
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Initialized paper trading session: {session.session_id}")
    
    def start_trading(self, agent: TradingAgent):
        """Start live paper trading session"""
        if self.is_running:
            self.logger.warning("Trading session already running")
            return
        
        self.agent = agent
        self.is_running = True
        
        # Start data feed if not already running
        if not self.data_feed.is_running:
            self.data_feed.start_live_updates()
        
        # Start trading thread
        self.trading_thread = threading.Thread(target=self._trading_loop, daemon=True)
        self.trading_thread.start()
        
        self.logger.info(f"Started paper trading session with {len(self.session.symbols)} symbols")
    
    def stop_trading(self):
        """Stop paper trading session"""
        self.is_running = False
        
        if self.trading_thread:
            self.trading_thread.join(timeout=30)
        
        self.data_feed.stop_live_updates()
        self.logger.info("Paper trading session stopped")
    
    def _trading_loop(self):
        """Main trading loop running in background thread"""
        last_update = datetime.now()
        
        while self.is_running:
            try:
                current_time = datetime.now()
                
                # Check if within trading hours
                if not self._is_market_hours():
                    time.sleep(60)  # Check every minute outside market hours
                    continue
                
                # Update at specified interval
                if (current_time - last_update).seconds >= self.session.update_interval:
                    self._process_trading_cycle()
                    last_update = current_time
                
                # Process pending orders
                self._process_pending_orders()
                
                # Small sleep to prevent CPU spinning
                time.sleep(1)
                
            except Exception as e:
                self.logger.error(f"Error in trading loop: {e}")
                time.sleep(30)  # Wait longer on error
    
    def _is_market_hours(self) -> bool:
        """Check if current time is within trading hours"""
        now = datetime.now()
        current_time = now.strftime("%H:%M")
        
        # Simple time check (would need timezone handling for production)
        return self.session.trading_hours[0] <= current_time <= self.session.trading_hours[1]
    
    def _process_trading_cycle(self):
        """Process one complete trading cycle"""
        try:
            # Update market data
            self._update_market_data()
            
            # Get current portfolio state
            portfolio_state = self.portfolio_tracker.get_portfolio_state()
            
            # Prepare state for agent
            state = self._prepare_agent_state(portfolio_state)
            
            # Get agent's trading decision
            action, action_info = self.agent.act(state, training=False)
            
            # Execute trade based on action
            if action != 0:  # Not hold
                self._execute_agent_action(action, action_info, portfolio_state)
            
            # Record performance
            self._record_performance(portfolio_state, action_info)
            
            # Check risk limits
            self._enforce_risk_limits(portfolio_state)
            
        except Exception as e:
            self.logger.error(f"Trading cycle error: {e}")
    
    def _update_market_data(self):
        """Update current market data"""
        for symbol in self.session.symbols:
            market_state = self.data_feed.get_market_state(symbol)
            
            if market_state:
                self.current_prices[symbol] = market_state['current_price']
                
                # Store historical data
                self.market_data_history[symbol].append({
                    'timestamp': datetime.now(),
                    'price': market_state['current_price'],
                    'volume': market_state.get('volume', 0),
                    'technicals': market_state.get('technicals', {})
                })
    
    def _prepare_agent_state(self, portfolio_state: Dict[str, Any]) -> np.ndarray:
        """Prepare state vector for trading agent"""
        state_features = []
        
        # Market data for each symbol
        for symbol in self.session.symbols:
            price = self.current_prices.get(symbol, 0)
            technicals = self.data_feed.get_technical_indicators(symbol)
            
            symbol_features = [
                price,
                technicals.get('rsi_14', 50),
                technicals.get('sma_20', price),
                technicals.get('volatility_20d', 0.15),
                technicals.get('macd', 0),
                len(self.market_data_history[symbol])  # Data history length
            ]
            state_features.extend(symbol_features)
        
        # Portfolio state
        state_features.extend([
            portfolio_state['cash'],
            portfolio_state['total_value'],
            portfolio_state['unrealized_pnl'],
            len(portfolio_state['positions']),
            portfolio_state.get('drawdown', 0)
        ])
        
        # Market conditions
        avg_volatility = np.mean([
            self.data_feed.get_technical_indicators(symbol).get('volatility_20d', 0.15)
            for symbol in self.session.symbols
        ])
        state_features.append(avg_volatility)
        
        return np.array(state_features, dtype=np.float32)
    
    def _execute_agent_action(self, 
                            action: int, 
                            action_info: Dict[str, Any],
                            portfolio_state: Dict[str, Any]):
        """Execute agent's trading action"""
        try:
            # For simplicity, trade the first symbol in the list
            symbol = self.session.symbols[0]
            current_price = self.current_prices.get(symbol)
            
            if not current_price:
                return
            
            if action == 1:  # Buy
                self._execute_buy_order(symbol, current_price, portfolio_state, action_info)
                
            elif action == 2:  # Sell
                self._execute_sell_order(symbol, current_price, portfolio_state, action_info)
                
        except Exception as e:
            self.logger.error(f"Action execution error: {e}")
    
    def _execute_buy_order(self, 
                          symbol: str, 
                          price: float,
                          portfolio_state: Dict[str, Any],
                          action_info: Dict[str, Any]):
        """Execute buy order with risk checks"""
        # Check position limits
        current_positions = portfolio_state['positions']
        current_position_value = current_positions.get(symbol, {}).get('current_value', 0)
        
        if current_position_value >= self.position_limits[symbol]:
            self.logger.warning(f"Position limit reached for {symbol}")
            return
        
        # Calculate affordable shares
        available_cash = portfolio_state['cash']
        max_shares = int(available_cash * 0.1 / price)  # Use 10% of cash
        
        if max_shares <= 0:
            return
        
        # Determine order size based on confidence
        confidence = action_info.get('confidence', 0.5)
        shares_to_buy = int(max_shares * confidence)
        shares_to_buy = max(1, min(shares_to_buy, max_shares))
        
        # Execute buy
        cost = shares_to_buy * price * (1 + self.session.commission)
        
        if cost <= available_cash:
            success = self.portfolio_tracker.buy_stock(
                symbol, shares_to_buy, price, self.session.commission * shares_to_buy * price
            )
            
            if success:
                trade_record = {
                    'timestamp': datetime.now(),
                    'symbol': symbol,
                    'action': 'BUY',
                    'shares': shares_to_buy,
                    'price': price,
                    'cost': cost,
                    'confidence': confidence,
                    'portfolio_value': portfolio_state['total_value']
                }
                self.trade_history.append(trade_record)
                
                self.logger.info(f"Executed BUY: {shares_to_buy} {symbol} @ ${price:.2f}")
    
    def _execute_sell_order(self,
                           symbol: str,
                           price: float,
                           portfolio_state: Dict[str, Any],
                           action_info: Dict[str, Any]):
        """Execute sell order"""
        current_positions = portfolio_state['positions']
        
        if symbol not in current_positions:
            return
        
        current_shares = current_positions[symbol]['shares']
        
        if current_shares <= 0:
            return
        
        # Determine sell amount based on confidence
        confidence = action_info.get('confidence', 0.5)
        shares_to_sell = int(current_shares * confidence)
        shares_to_sell = max(1, min(shares_to_sell, current_shares))
        
        # Execute sell
        success = self.portfolio_tracker.sell_stock(
            symbol, shares_to_sell, price, self.session.commission * shares_to_sell * price
        )
        
        if success:
            trade_record = {
                'timestamp': datetime.now(),
                'symbol': symbol,
                'action': 'SELL',
                'shares': shares_to_sell,
                'price': price,
                'confidence': confidence,
                'portfolio_value': portfolio_state['total_value']
            }
            self.trade_history.append(trade_record)
            
            self.logger.info(f"Executed SELL: {shares_to_sell} {symbol} @ ${price:.2f}")
    
    def _process_pending_orders(self):
        """Process any pending orders in the queue"""
        try:
            while not self.pending_orders.empty():
                order = self.pending_orders.get_nowait()
                self._execute_pending_order(order)
        except queue.Empty:
            pass
        except Exception as e:
            self.logger.error(f"Pending order processing error: {e}")
    
    def _execute_pending_order(self, order: Dict[str, Any]):
        """Execute a pending order"""
        # Implementation for more sophisticated order types
        # (limit orders, stop orders, etc.)
        pass
    
    def _record_performance(self, 
                          portfolio_state: Dict[str, Any],
                          action_info: Dict[str, Any]):
        """Record current performance metrics"""
        performance_snapshot = {
            'timestamp': datetime.now(),
            'portfolio_value': portfolio_state['total_value'],
            'cash': portfolio_state['cash'],
            'positions': len(portfolio_state['positions']),
            'unrealized_pnl': portfolio_state['unrealized_pnl'],
            'realized_pnl': portfolio_state['realized_pnl'],
            'action_confidence': action_info.get('confidence', 0),
            'action_entropy': action_info.get('action_entropy', 0)
        }
        
        self.performance_history.append(performance_snapshot)
        
        # Keep only recent history
        if len(self.performance_history) > 10000:
            self.performance_history = self.performance_history[-10000:]
    
    def _enforce_risk_limits(self, portfolio_state: Dict[str, Any]):
        """Enforce risk management limits"""
        # Check daily P&L limit
        today_pnl = self._calculate_today_pnl()
        
        if today_pnl < -self.daily_pnl_limit:
            self.logger.warning(f"Daily P&L limit exceeded: ${today_pnl:.2f}")
            # Could implement automatic position reduction here
        
        # Check position concentration
        for symbol, position in portfolio_state['positions'].items():
            position_value = position.get('current_value', 0)
            if position_value > self.position_limits[symbol]:
                self.logger.warning(f"Position limit exceeded for {symbol}: ${position_value:.2f}")
    
    def _calculate_today_pnl(self) -> float:
        """Calculate today's P&L"""
        if not self.performance_history:
            return 0.0
        
        today = datetime.now().date()
        today_performance = [p for p in self.performance_history 
                           if p['timestamp'].date() == today]
        
        if len(today_performance) < 2:
            return 0.0
        
        start_value = today_performance[0]['portfolio_value']
        current_value = today_performance[-1]['portfolio_value']
        
        return current_value - start_value
    
    def get_current_performance(self) -> Dict[str, Any]:
        """Get current performance summary"""
        portfolio_state = self.portfolio_tracker.get_portfolio_state()
        
        # Calculate additional metrics
        if len(self.performance_history) >= 2:
            recent_returns = [
                (self.performance_history[i]['portfolio_value'] - 
                 self.performance_history[i-1]['portfolio_value']) / 
                self.performance_history[i-1]['portfolio_value']
                for i in range(1, len(self.performance_history))
            ]
            volatility = np.std(recent_returns) * np.sqrt(252) if recent_returns else 0
        else:
            volatility = 0
        
        return {
            'session_id': self.session.session_id,
            'current_value': portfolio_state['total_value'],
            'total_return': (portfolio_state['total_value'] - self.session.initial_capital) / self.session.initial_capital,
            'cash': portfolio_state['cash'],
            'positions': len(portfolio_state['positions']),
            'unrealized_pnl': portfolio_state['unrealized_pnl'],
            'realized_pnl': portfolio_state['realized_pnl'],
            'total_trades': len(self.trade_history),
            'today_trades': len([t for t in self.trade_history 
                               if t['timestamp'].date() == datetime.now().date()]),
            'volatility': volatility,
            'current_prices': self.current_prices,
            'is_running': self.is_running,
            'market_hours': self._is_market_hours()
        }
    
    def get_trading_statistics(self) -> Dict[str, Any]:
        """Get comprehensive trading statistics"""
        if not self.trade_history:
            return {}
        
        # Calculate trade statistics
        buy_trades = [t for t in self.trade_history if t['action'] == 'BUY']
        sell_trades = [t for t in self.trade_history if t['action'] == 'SELL']
        
        # Win rate calculation (simplified)
        profitable_trades = 0
        total_trade_pnl = 0
        
        for trade in self.trade_history:
            # This would need actual P&L calculation per trade
            # For now, use a simplified approach
            pass
        
        return {
            'total_trades': len(self.trade_history),
            'buy_trades': len(buy_trades),
            'sell_trades': len(sell_trades),
            'avg_trade_confidence': np.mean([t.get('confidence', 0) for t in self.trade_history]),
            'recent_activity': len([t for t in self.trade_history 
                                  if t['timestamp'] > datetime.now() - timedelta(hours=1)]),
            'most_traded_symbol': max(self.session.symbols, 
                                    key=lambda s: len([t for t in self.trade_history 
                                                     if t['symbol'] == s]))
        }
    
    def generate_session_report(self) -> Dict[str, Any]:
        """Generate comprehensive session report"""
        performance = self.get_current_performance()
        statistics = self.get_trading_statistics()
        portfolio_state = self.portfolio_tracker.get_portfolio_state()
        
        report = {
            'session_info': {
                'id': self.session.session_id,
                'start_time': self.performance_history[0]['timestamp'] if self.performance_history else None,
                'duration': str(datetime.now() - self.performance_history[0]['timestamp']) if self.performance_history else '0',
                'initial_capital': self.session.initial_capital,
                'symbols_traded': self.session.symbols
            },
            'performance': performance,
            'statistics': statistics,
            'portfolio': {
                'current_value': portfolio_state['total_value'],
                'positions': portfolio_state['positions'],
                'cash': portfolio_state['cash'],
                'diversification': len(portfolio_state['positions'])
            },
            'risk_metrics': {
                'daily_pnl_limit': self.daily_pnl_limit,
                'position_limits': self.position_limits,
                'current_drawdown': portfolio_state.get('drawdown', 0)
            }
        }
        
        return report