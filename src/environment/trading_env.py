"""
Trading Environment - Stock market simulation for reinforcement learning
"""

import gym
from gym import spaces
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
from datetime import datetime, timedelta
import logging
from .portfolio_tracker import PortfolioTracker
from .reward_calculator import RewardCalculator
from .live_data_feed import LiveDataFeed

class TradingEnvironment(gym.Env):
    """
    Stock trading environment for reinforcement learning
    Simulates real market conditions with live data
    """
    
    def __init__(self,
                 symbols: List[str] = None,
                 initial_capital: float = 10000.0,
                 transaction_cost: float = 0.001,  # 0.1% per trade
                 max_steps: int = 1000,
                 use_live_data: bool = True):
        
        super().__init__()
        
        self.symbols = symbols or ['AAPL', 'MSFT', 'GOOGL']
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.max_steps = max_steps
        self.use_live_data = use_live_data
        
        # Initialize components
        self.portfolio_tracker = PortfolioTracker(initial_capital)
        self.reward_calculator = RewardCalculator()
        self.data_feed = LiveDataFeed(symbols=self.symbols)
        
        if use_live_data:
            self.data_feed.start_live_updates()
        
        # Environment state
        self.current_step = 0
        self.done = False
        self.current_prices = {}
        self.market_state = {}
        
        # Define action and observation spaces
        # Action: 0=Hold, 1=Buy, 2=Sell for each symbol + cash position
        self.action_space = spaces.Discrete(3)  # Simplified for now
        
        # Observation: Market data + portfolio state
        self.observation_space = spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(self._get_observation_dim(),),
            dtype=np.float32
        )
        
        self.logger = logging.getLogger(__name__)
        self.reset()
    
    def _get_observation_dim(self) -> int:
        """Calculate observation dimension"""
        # Market features per symbol: price, volume, technical indicators
        market_features_per_symbol = 10
        # Portfolio features: cash, positions, values, etc.
        portfolio_features = 5
        
        return len(self.symbols) * market_features_per_symbol + portfolio_features
    
    def reset(self) -> np.ndarray:
        """Reset environment to initial state"""
        self.current_step = 0
        self.done = False
        
        # Reset portfolio
        self.portfolio_tracker.reset()
        
        # Initialize market data
        self._update_market_data()
        
        # Initialize current prices
        self.current_prices = {
            symbol: self.data_feed.get_current_price(symbol) or 100.0
            for symbol in self.symbols
        }
        
        self.logger.info("Environment reset")
        return self._get_observation()
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Execute trading action and advance environment
        
        Args:
            action: Trading action (0=Hold, 1=Buy, 2=Sell)
            
        Returns:
            observation: New state observation
            reward: Reward for the action
            done: Whether episode is complete
            info: Additional information
        """
        if self.done:
            raise ValueError("Episode has already ended")
        
        # Store previous portfolio value for reward calculation
        previous_value = self.portfolio_tracker.get_portfolio_value()
        
        # Execute action
        action_result = self._execute_action(action)
        
        # Advance to next time step
        self.current_step += 1
        self._update_market_data()
        
        # Get new portfolio value
        current_value = self.portfolio_tracker.get_portfolio_value()
        
        # Calculate reward
        reward = self.reward_calculator.calculate_reward(
            action=action,
            action_result=action_result,
            previous_value=previous_value,
            current_value=current_value,
            portfolio_state=self.portfolio_tracker.get_portfolio_state(),
            market_state=self.market_state,
            step=self.current_step
        )
        
        # Check if episode is done
        self.done = self._is_episode_done(current_value)
        
        # Prepare info dictionary
        info = {
            'portfolio_value': current_value,
            'step': self.current_step,
            'action_executed': action_result,
            'market_state': self.market_state,
            'portfolio_state': self.portfolio_tracker.get_portfolio_state()
        }
        
        return self._get_observation(), reward, self.done, info
    
    def _execute_action(self, action: int) -> Dict[str, Any]:
        """Execute trading action in the environment"""
        action_result = {
            'action_type': action,
            'timestamp': datetime.now(),
            'trades_executed': [],
            'success': True
        }
        
        try:
            if action == 0:  # Hold
                action_result['description'] = "No action taken"
                
            elif action == 1:  # Buy
                # Simplified: Buy the first symbol in the list
                symbol = self.symbols[0]
                price = self.current_prices.get(symbol, 100.0)
                
                # Calculate position size (simplified)
                cash = self.portfolio_tracker.cash
                max_shares = int(cash * 0.1 / price)  # Use 10% of cash
                
                if max_shares > 0 and price > 0:
                    shares_to_buy = min(max_shares, 10)  # Limit to 10 shares
                    cost = shares_to_buy * price * (1 + self.transaction_cost)
                    
                    if cost <= cash:
                        self.portfolio_tracker.buy_stock(symbol, shares_to_buy, price)
                        action_result['trades_executed'].append({
                            'symbol': symbol,
                            'action': 'buy',
                            'shares': shares_to_buy,
                            'price': price,
                            'cost': cost
                        })
                        action_result['description'] = f"Bought {shares_to_buy} shares of {symbol}"
                    else:
                        action_result['success'] = False
                        action_result['description'] = "Insufficient cash for buy order"
                else:
                    action_result['success'] = False
                    action_result['description'] = "Invalid buy parameters"
                    
            elif action == 2:  # Sell
                # Sell existing positions
                positions = self.portfolio_tracker.get_positions()
                trades_executed = []
                
                for symbol, position in positions.items():
                    if position['shares'] > 0:
                        price = self.current_prices.get(symbol, 100.0)
                        shares_to_sell = min(position['shares'], 5)  # Sell up to 5 shares
                        
                        revenue = shares_to_sell * price * (1 - self.transaction_cost)
                        self.portfolio_tracker.sell_stock(symbol, shares_to_sell, price)
                        
                        trades_executed.append({
                            'symbol': symbol,
                            'action': 'sell',
                            'shares': shares_to_sell,
                            'price': price,
                            'revenue': revenue
                        })
                
                if trades_executed:
                    action_result['trades_executed'] = trades_executed
                    action_result['description'] = f"Sold positions in {len(trades_executed)} stocks"
                else:
                    action_result['success'] = False
                    action_result['description'] = "No positions to sell"
            
            else:
                action_result['success'] = False
                action_result['description'] = f"Invalid action: {action}"
                
        except Exception as e:
            action_result['success'] = False
            action_result['error'] = str(e)
            action_result['description'] = f"Action execution failed: {e}"
            self.logger.error(f"Action execution error: {e}")
        
        return action_result
    
    def _update_market_data(self):
        """Update current market data and prices"""
        try:
            if self.use_live_data:
                # Get live market data
                portfolio_data = self.data_feed.get_portfolio_data(self.symbols)
                
                for symbol, data in portfolio_data.items():
                    if symbol != '_market_summary':
                        self.current_prices[symbol] = data['current_price']
                        self.market_state[symbol] = data
            else:
                # Use historical data (for backtesting)
                for symbol in self.symbols:
                    # Simplified price movement for simulation
                    if symbol in self.current_prices:
                        # Random walk for simulation
                        current_price = self.current_prices[symbol]
                        change = np.random.normal(0, 0.02)  # 2% daily volatility
                        self.current_prices[symbol] = max(0.01, current_price * (1 + change))
                    
                    # Create simulated market state
                    self.market_state[symbol] = {
                        'current_price': self.current_prices[symbol],
                        'volume': np.random.uniform(1000000, 10000000),
                        'day_change_pct': np.random.normal(0, 0.01),
                        'technicals': {
                            'rsi_14': np.random.uniform(30, 70),
                            'sma_20': self.current_prices[symbol] * np.random.uniform(0.9, 1.1),
                            'volatility_20d': np.random.uniform(0.1, 0.3)
                        }
                    }
                    
        except Exception as e:
            self.logger.error(f"Error updating market data: {e}")
    
    def _get_observation(self) -> np.ndarray:
        """Get current environment observation"""
        observation = []
        
        # Market data for each symbol
        for symbol in self.symbols:
            market_data = self.market_state.get(symbol, {})
            technicals = market_data.get('technicals', {})
            
            symbol_features = [
                market_data.get('current_price', 100.0) or 100.0,
                market_data.get('volume', 1000000) or 1000000,
                market_data.get('day_change_pct', 0.0) or 0.0,
                technicals.get('rsi_14', 50.0) or 50.0,
                technicals.get('sma_20', 100.0) or 100.0,
                technicals.get('volatility_20d', 0.15) or 0.15,
                technicals.get('macd', 0.0) or 0.0,
                technicals.get('bb_upper', 100.0) or 100.0,
                technicals.get('bb_lower', 100.0) or 100.0,
                technicals.get('volume_ratio', 1.0) or 1.0
            ]
            observation.extend(symbol_features)
        
        # Portfolio state
        portfolio_state = self.portfolio_tracker.get_portfolio_state()
        portfolio_features = [
            portfolio_state['cash'],
            portfolio_state['total_value'],
            portfolio_state['unrealized_pnl'],
            portfolio_state['realized_pnl'],
            len(portfolio_state['positions'])
        ]
        observation.extend(portfolio_features)
        
        return np.array(observation, dtype=np.float32)
    
    def _is_episode_done(self, current_value: float) -> bool:
        """Check if episode should end"""
        conditions = [
            self.current_step >= self.max_steps,
            current_value <= self.initial_capital * 0.5,  # 50% loss
            current_value >= self.initial_capital * 2.0,  # 100% gain
        ]
        
        return any(conditions)
    
    def get_environment_state(self) -> Dict[str, Any]:
        """Get comprehensive environment state"""
        return {
            'current_step': self.current_step,
            'max_steps': self.max_steps,
            'portfolio_value': self.portfolio_tracker.get_portfolio_value(),
            'initial_capital': self.initial_capital,
            'current_prices': self.current_prices,
            'market_state_summary': {
                'symbols': list(self.market_state.keys()),
                'average_volatility': np.mean([
                    data.get('technicals', {}).get('volatility_20d', 0.15)
                    for data in self.market_state.values()
                ]) if self.market_state else 0.15
            },
            'portfolio_state': self.portfolio_tracker.get_portfolio_state(),
            'data_feed_quality': self.data_feed.get_data_quality() if self.use_live_data else {}
        }
    
    def render(self, mode: str = 'human'):
        """Render current environment state"""
        portfolio_state = self.portfolio_tracker.get_portfolio_state()
        
        print(f"\n=== Trading Environment Step {self.current_step}/{self.max_steps} ===")
        print(f"Portfolio Value: ${portfolio_state['total_value']:,.2f}")
        print(f"Cash: ${portfolio_state['cash']:,.2f}")
        print(f"Positions: {len(portfolio_state['positions'])}")
        print(f"Unrealized P&L: ${portfolio_state['unrealized_pnl']:,.2f}")
        print(f"Realized P&L: ${portfolio_state['realized_pnl']:,.2f}")
        
        print("\nCurrent Prices:")
        for symbol, price in self.current_prices.items():
            change_pct = self.market_state.get(symbol, {}).get('day_change_pct', 0) * 100
            print(f"  {symbol}: ${price:.2f} ({change_pct:+.2f}%)")
        
        if portfolio_state['positions']:
            print("\nCurrent Positions:")
            for symbol, position in portfolio_state['positions'].items():
                print(f"  {symbol}: {position['shares']} shares (Value: ${position['current_value']:.2f})")
    
    def close(self):
        """Clean up environment resources"""
        if self.use_live_data:
            self.data_feed.stop_live_updates()
        self.logger.info("Trading environment closed")