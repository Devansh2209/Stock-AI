"""
Portfolio Tracker - Manages virtual portfolio and positions
"""

from typing import Dict, List, Any, Optional
from datetime import datetime
import logging
from collections import defaultdict

class PortfolioTracker:
    """
    Tracks virtual portfolio, positions, and performance metrics
    """
    
    def __init__(self, initial_capital: float = 10000.0):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.positions = {}  # symbol -> position info
        self.trade_history = []
        self.performance_metrics = {
            'total_trades': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'total_commission': 0.0,
            'max_drawdown': 0.0,
            'peak_value': initial_capital
        }
        
        self.logger = logging.getLogger(__name__)
        self.reset()
    
    def reset(self):
        """Reset portfolio to initial state"""
        self.cash = self.initial_capital
        self.positions = {}
        self.trade_history = []
        self.performance_metrics.update({
            'total_trades': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'total_commission': 0.0,
            'max_drawdown': 0.0,
            'peak_value': self.initial_capital
        })
    
    def buy_stock(self, symbol: str, shares: int, price: float, commission: float = 0.0) -> bool:
        """Execute buy order"""
        if shares <= 0 or price <= 0:
            self.logger.warning(f"Invalid buy order: {symbol} {shares} shares @ ${price}")
            return False
        
        total_cost = shares * price + commission
        
        if total_cost > self.cash:
            self.logger.warning(f"Insufficient cash for buy order: ${total_cost:.2f} > ${self.cash:.2f}")
            return False
        
        # Execute buy
        self.cash -= total_cost
        
        if symbol in self.positions:
            # Average cost for existing position
            position = self.positions[symbol]
            total_shares = position['shares'] + shares
            total_cost_basis = position['cost_basis'] + (shares * price)
            position['shares'] = total_shares
            position['cost_basis'] = total_cost_basis
            position['average_price'] = total_cost_basis / total_shares
        else:
            # New position
            self.positions[symbol] = {
                'shares': shares,
                'average_price': price,
                'cost_basis': shares * price,
                'current_price': price,
                'unrealized_pnl': 0.0,
                'first_bought': datetime.now()
            }
        
        # Record trade
        trade = {
            'timestamp': datetime.now(),
            'symbol': symbol,
            'action': 'buy',
            'shares': shares,
            'price': price,
            'commission': commission,
            'total_cost': total_cost,
            'cash_after': self.cash
        }
        self.trade_history.append(trade)
        self.performance_metrics['total_trades'] += 1
        self.performance_metrics['total_commission'] += commission
        
        self.logger.info(f"Bought {shares} shares of {symbol} @ ${price:.2f}")
        return True
    
    def sell_stock(self, symbol: str, shares: int, price: float, commission: float = 0.0) -> bool:
        """Execute sell order"""
        if symbol not in self.positions:
            self.logger.warning(f"No position to sell for {symbol}")
            return False
        
        position = self.positions[symbol]
        
        if shares <= 0 or shares > position['shares']:
            self.logger.warning(f"Invalid sell quantity: {shares} shares, position: {position['shares']}")
            return False
        
        if price <= 0:
            self.logger.warning(f"Invalid sell price: ${price}")
            return False
        
        # Calculate P&L for this trade
        cost_basis = (shares / position['shares']) * position['cost_basis']
        proceeds = shares * price - commission
        pnl = proceeds - cost_basis
        
        # Update cash
        self.cash += proceeds
        
        # Update position
        if shares == position['shares']:
            # Sold entire position
            del self.positions[symbol]
        else:
            # Partial sale
            position['shares'] -= shares
            position['cost_basis'] -= cost_basis
            position['average_price'] = position['cost_basis'] / position['shares'] if position['shares'] > 0 else 0
        
        # Record trade and update performance
        trade = {
            'timestamp': datetime.now(),
            'symbol': symbol,
            'action': 'sell',
            'shares': shares,
            'price': price,
            'commission': commission,
            'proceeds': proceeds,
            'pnl': pnl,
            'cash_after': self.cash
        }
        self.trade_history.append(trade)
        
        self.performance_metrics['total_trades'] += 1
        self.performance_metrics['total_commission'] += commission
        
        if pnl > 0:
            self.performance_metrics['winning_trades'] += 1
        else:
            self.performance_metrics['losing_trades'] += 1
        
        self.logger.info(f"Sold {shares} shares of {symbol} @ ${price:.2f}, P&L: ${pnl:.2f}")
        return True
    
    def update_positions(self, current_prices: Dict[str, float]):
        """Update position values with current market prices"""
        for symbol, position in self.positions.items():
            current_price = current_prices.get(symbol, position['current_price'])
            position['current_price'] = current_price
            position['current_value'] = position['shares'] * current_price
            position['unrealized_pnl'] = position['current_value'] - position['cost_basis']
    
    def get_portfolio_value(self) -> float:
        """Calculate total portfolio value"""
        total_stock_value = sum(
            position.get('current_value', position['shares'] * position.get('current_price', position['average_price']))
            for position in self.positions.values()
        )
        return self.cash + total_stock_value
    
    def get_positions(self) -> Dict[str, Dict]:
        """Get current positions"""
        return self.positions.copy()
    
    def get_portfolio_state(self) -> Dict[str, Any]:
        """Get comprehensive portfolio state"""
        total_value = self.get_portfolio_value()
        
        # Calculate drawdown
        if total_value > self.performance_metrics['peak_value']:
            self.performance_metrics['peak_value'] = total_value
        
        drawdown = (self.performance_metrics['peak_value'] - total_value) / self.performance_metrics['peak_value']
        self.performance_metrics['max_drawdown'] = max(self.performance_metrics['max_drawdown'], drawdown)
        
        # Calculate P&L metrics
        unrealized_pnl = sum(position.get('unrealized_pnl', 0) for position in self.positions.values())
        realized_pnl = sum(trade['pnl'] for trade in self.trade_history if trade['action'] == 'sell')
        
        # Calculate win rate
        total_trades = self.performance_metrics['total_trades']
        winning_trades = self.performance_metrics['winning_trades']
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
        
        return {
            'cash': self.cash,
            'total_value': total_value,
            'unrealized_pnl': unrealized_pnl,
            'realized_pnl': realized_pnl,
            'total_pnl': unrealized_pnl + realized_pnl,
            'return_pct': (total_value - self.initial_capital) / self.initial_capital * 100,
            'positions': self.positions.copy(),
            'position_count': len(self.positions),
            'performance_metrics': self.performance_metrics.copy(),
            'win_rate': win_rate,
            'drawdown': drawdown * 100  # as percentage
        }
    
    def get_trade_history(self, symbol: str = None, limit: int = None) -> List[Dict]:
        """Get trade history, optionally filtered by symbol"""
        trades = self.trade_history
        
        if symbol:
            trades = [trade for trade in trades if trade['symbol'] == symbol]
        
        if limit:
            trades = trades[-limit:]
        
        return trades
    
    def get_position_performance(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get performance metrics for a specific position"""
        if symbol not in self.positions:
            return None
        
        position = self.positions[symbol]
        symbol_trades = self.get_trade_history(symbol=symbol)
        
        buy_trades = [t for t in symbol_trades if t['action'] == 'buy']
        sell_trades = [t for t in symbol_trades if t['action'] == 'sell']
        
        total_buy_cost = sum(t['total_cost'] for t in buy_trades)
        total_sell_proceeds = sum(t['proceeds'] for t in sell_trades)
        realized_pnl = sum(t['pnl'] for t in sell_trades)
        
        return {
            'symbol': symbol,
            'current_shares': position['shares'],
            'average_price': position['average_price'],
            'current_price': position.get('current_price', position['average_price']),
            'unrealized_pnl': position.get('unrealized_pnl', 0),
            'realized_pnl': realized_pnl,
            'total_pnl': realized_pnl + position.get('unrealized_pnl', 0),
            'total_buy_trades': len(buy_trades),
            'total_sell_trades': len(sell_trades),
            'current_value': position.get('current_value', position['shares'] * position['average_price'])
        }