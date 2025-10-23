#!/usr/bin/env python3
"""
Real World Training with Yahoo Finance Data
"""

import os
import sys
import numpy as np
from datetime import datetime, timedelta
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from yahoo_data_manager import YahooDataManager
from neural_trainer import NeuralTradingAgent

class RealWorldTradingEnvironment:
    """Trading environment using REAL Yahoo Finance data"""
    
    def __init__(self, symbols=None, initial_capital=10000.0, lookback_days=252):
        self.symbols = symbols or ['AAPL', 'MSFT', 'GOOGL']
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.positions = {}
        self.current_step = 0
        self.lookback_days = lookback_days
        
        # Initialize data manager
        self.data_manager = YahooDataManager()
        
        # Load real historical data
        print("📥 Loading real market data from Yahoo Finance...")
        self.historical_data = self.data_manager.get_multiple_symbols(self.symbols, "2y")
        
        # Verify we have enough data
        for symbol, data in self.historical_data.items():
            if len(data) < lookback_days + 100:  # Need extra for indicators
                print(f"⚠️ Warning: Limited data for {symbol} ({len(data)} days)")
        
        # Find common date range
        self.all_dates = self._get_common_dates()
        print(f"✅ Loaded data for {len(self.all_dates)} trading days")
        
        self.observation_space = type('Object', (), {'shape': (75,)})()
    
    def _get_common_dates(self):
        """Get dates where we have data for all symbols"""
        common_dates = None
        for symbol, data in self.historical_data.items():
            if common_dates is None:
                common_dates = set(data.index)
            else:
                common_dates = common_dates.intersection(set(data.index))
        
        return sorted(list(common_dates))
    
    def reset(self):
        """Reset to a random point in historical data"""
        self.cash = self.initial_capital
        self.positions = {}
        
        # Start at a random point (but leave room for the episode)
        min_start = self.lookback_days + 50  # Need data for indicators
        max_start = len(self.all_dates) - 100  # Leave room for episode
        
        self.current_step = np.random.randint(min_start, max_start)
        self.current_date = self.all_dates[self.current_step]
        
        print(f"🔄 Starting at {self.current_date.date()} (Step {self.current_step})")
        
        return self._get_state()
    
    def _get_state(self):
        """Get current market state from REAL data"""
        state = np.zeros(75, dtype=np.float32)
        idx = 0
        
        current_date = self.all_dates[self.current_step]
        
        for symbol in self.symbols:
            data = self.historical_data[symbol]
            
            # Get data up to current date
            date_mask = data.index <= current_date
            current_data = data[date_mask]
            
            if len(current_data) < 20:  # Need minimum data
                idx += 15  # Skip this symbol's features
                continue
            
            current_row = current_data.iloc[-1]
            recent_data = current_data.tail(50)  # Last 50 days
            
            # Price features (0-4)
            state[idx] = current_row['Close'] / 100.0  # Normalized
            idx += 1
            
            # Returns (1-3)
            if len(current_data) > 1:
                state[idx] = current_row['Returns']  # Daily return
                idx += 1
            if len(current_data) > 5:
                state[idx] = (current_row['Close'] - current_data['Close'].iloc[-5]) / current_data['Close'].iloc[-5]
                idx += 1
            if len(current_data) > 20:
                state[idx] = (current_row['Close'] - current_data['Close'].iloc[-20]) / current_data['Close'].iloc[-20]
                idx += 1
            
            # Technical indicators (4-9)
            state[idx] = (current_row['Close'] - current_row['SMA_20']) / current_row['SMA_20'] if not np.isnan(current_row['SMA_20']) else 0
            idx += 1
            state[idx] = (current_row['Close'] - current_row['SMA_50']) / current_row['SMA_50'] if not np.isnan(current_row['SMA_50']) else 0
            idx += 1
            state[idx] = (current_row['RSI_14'] - 50) / 50 if not np.isnan(current_row['RSI_14']) else 0
            idx += 1
            state[idx] = current_row['MACD_Histogram'] if not np.isnan(current_row['MACD_Histogram']) else 0
            idx += 1
            state[idx] = current_row['Volatility_20D'] if not np.isnan(current_row['Volatility_20D']) else 0.15
            idx += 1
            state[idx] = current_row['Volume_Ratio'] if not np.isnan(current_row['Volume_Ratio']) else 1.0
            idx += 1
            
            # Position information (10-11)
            position = self.positions.get(symbol, {})
            state[idx] = position.get('shares', 0) / 100.0  # Normalized
            idx += 1
            state[idx] = position.get('value', 0) / self.initial_capital  # Position size
            idx += 1
            
            # Market regime indicators (12-14)
            if len(recent_data) > 50:
                sma_20 = recent_data['SMA_20'].iloc[-1]
                sma_50 = recent_data['SMA_50'].iloc[-1]
                state[idx] = 1.0 if current_row['Close'] > sma_20 > sma_50 else 0.0  # Uptrend
                idx += 1
                state[idx] = 1.0 if current_row['Close'] < sma_20 < sma_50 else 0.0  # Downtrend
                idx += 1
            else:
                idx += 2
        
        # Portfolio state (fixed positions)
        state[70] = self.cash / self.initial_capital
        state[71] = len(self.positions) / 5.0
        state[72] = (self._get_portfolio_value() - self.initial_capital) / self.initial_capital
        state[73] = self.current_step / len(self.all_dates)
        state[74] = 1.0 if self.current_step > len(self.all_dates) * 0.7 else 0.0  # Late in dataset
        
        return state
    
    def _get_portfolio_value(self):
        """Calculate current portfolio value"""
        total_value = self.cash
        current_date = self.all_dates[self.current_step]
        
        for symbol, position in self.positions.items():
            data = self.historical_data[symbol]
            date_mask = data.index <= current_date
            current_data = data[date_mask]
            
            if not current_data.empty:
                current_price = current_data['Close'].iloc[-1]
                total_value += position['shares'] * current_price
        
        return total_value
    
    def step(self, action):
        """Execute trading action with REAL market data"""
        self.current_step += 1
        
        if self.current_step >= len(self.all_dates) - 1:
            return self._get_state(), 0, True, {'portfolio_value': self._get_portfolio_value()}
        
        self.current_date = self.all_dates[self.current_step]
        symbol = self.symbols[0]  # Trade the first symbol
        
        # Get current price
        data = self.historical_data[symbol]
        date_mask = data.index <= self.current_date
        current_data = data[date_mask]
        
        if current_data.empty:
            return self._get_state(), 0, False, {'error': 'No data'}
        
        current_price = current_data['Close'].iloc[-1]
        market_return = current_data['Returns'].iloc[-1] if len(current_data) > 1 else 0
        
        # Execute action
        transaction_cost = 0.001
        
        if action == 1 and self.cash > current_price:  # Buy
            max_shares = int((self.cash * 0.2) / current_price)  # Use 20% of cash
            if max_shares > 0:
                shares_to_buy = max(1, min(max_shares, 50))
                cost = shares_to_buy * current_price * (1 + transaction_cost)
                
                if cost <= self.cash:
                    self.cash -= cost
                    current_shares = self.positions.get(symbol, {}).get('shares', 0)
                    self.positions[symbol] = {
                        'shares': current_shares + shares_to_buy,
                        'avg_price': ((current_shares * self.positions.get(symbol, {}).get('avg_price', current_price)) + 
                                     (shares_to_buy * current_price)) / (current_shares + shares_to_bares)
                    }
                    reward = market_return * 2
                else:
                    reward = market_return * 0.5
            else:
                reward = market_return * 0.5
                
        elif action == 2 and self.positions.get(symbol, {}).get('shares', 0) > 0:  # Sell
            shares_to_sell = min(self.positions[symbol]['shares'], 25)
            revenue = shares_to_sell * current_price * (1 - transaction_cost)
            
            self.cash += revenue
            self.positions[symbol]['shares'] -= shares_to_sell
            
            if self.positions[symbol]['shares'] == 0:
                del self.positions[symbol]
            
            reward = -market_return * 1.5
            
        else:  # Hold
            reward = market_return
        
        # Calculate new portfolio value
        portfolio_value = self._get_portfolio_value()
        
        # Episode ends after 100 steps or significant loss
        steps_in_episode = self.current_step - (self.current_step - 100)  # Simplified
        done = (steps_in_episode >= 100 or 
                portfolio_value < self.initial_capital * 0.8 or
                self.current_step >= len(self.all_dates) - 10)
        
        info = {
            'portfolio_value': portfolio_value,
            'cash': self.cash,
            'date': self.current_date,
            'step': self.current_step,
            'action': action,
            'market_return': market_return
        }
        
        next_state = self._get_state()
        
        return next_state, reward, done, info

def main():
    """Train with REAL Yahoo Finance data"""
    print("🤖 AI Stock Investor - Real World Training")
    print("==========================================")
    
    logging.basicConfig(level=logging.INFO)
    
    try:
        # Create environment with real data
        env = RealWorldTradingEnvironment(
            symbols=['AAPL', 'MSFT', 'GOOGL'],  # Real stocks
            initial_capital=10000.0,
            lookback_days=252  # 1 year of lookback
        )
        
        agent = NeuralTradingAgent(state_dim=env.observation_space.shape[0])
        
        # Load previous model if exists
        model_path = "real_world_investor.pth"
        if os.path.exists(model_path):
            print("📂 Loading previous real-world model...")
            agent.load_model(model_path)
        
        print(f"📊 Training with {len(env.all_dates)} real trading days")
        print(f"📈 Symbols: {env.symbols}")
        print(f"🧠 State dimensions: {env.observation_space.shape[0]}")
        
        # Training
        training_episodes = 300
        best_portfolio = 0
        
        print(f"\n🎯 Starting Real World Training ({training_episodes} episodes)")
        print("=" * 60)
        
        for episode in range(training_episodes):
            state = env.reset()
            total_reward = 0
            done = False
            
            while not done:
                action, action_info = agent.act(state, training=True)
                next_state, reward, done, info = env.step(action)
                
                agent.remember(state, action, reward, next_state, done, info)
                
                if len(agent.memory) > agent.batch_size:
                    loss = agent.replay()
                
                state = next_state
                total_reward += reward
            
            portfolio_value = info['portfolio_value']
            best_portfolio = max(best_portfolio, portfolio_value)
            
            if (episode + 1) % 25 == 0 or episode < 10:
                profile = agent.get_investor_profile()
                market_return = info.get('market_return', 0)
                
                print(f"Episode {episode + 1:3d}/{training_episodes} | "
                      f"Portfolio: ${portfolio_value:8.2f} | "
                      f"Market: {market_return:7.2%} | "
                      f"Exp: {profile['experience_level']:.3f} | "
                      f"Explore: {agent.epsilon:.3f}")
            
            # Save checkpoint every 50 episodes
            if (episode + 1) % 50 == 0:
                agent.save_model(f"real_world_checkpoint_{episode + 1}.pth")
        
        # Final results
        final_return = (portfolio_value - 10000) / 10000
        best_return = (best_portfolio - 10000) / 10000
        
        print(f"\n🏆 REAL WORLD TRAINING COMPLETED")
        print(f"Final Portfolio: ${portfolio_value:.2f} ({final_return:+.2%})")
        print(f"Best Portfolio: ${best_portfolio:.2f} ({best_return:+.2%})")
        print(f"Total Experiences: {len(agent.memory)}")
        
        agent.save_model("real_world_investor.pth")
        
    except Exception as e:
        logging.error(f"Real world training failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()