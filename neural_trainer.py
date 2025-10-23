#!/usr/bin/env python3
"""
AI Stock Investor - Neural Network Training
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import logging
from datetime import datetime

# Add current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import knowledge modules
from knowledge.market_fundamentals import MarketFundamentals
from knowledge.technical_analysis_rules import TechnicalAnalysisRules
from knowledge.risk_principles import RiskPrinciples

print("✅ Knowledge modules loaded successfully!")

class SimpleNeuralNetwork(nn.Module):
    """Lightweight neural network for trading"""
    def __init__(self, input_dim, output_dim=3, hidden_dim=128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
    def forward(self, x):
        return self.network(x)

class NeuralTradingAgent:
    """Trading agent with neural network"""
    def __init__(self, state_dim, action_dim=3, learning_rate=0.001):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.learning_rate = learning_rate
        
        # Neural network
        self.device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        self.model = SimpleNeuralNetwork(state_dim, action_dim).to(self.device)
        self.target_model = SimpleNeuralNetwork(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        
        # Knowledge modules
        self.market_knowledge = MarketFundamentals()
        self.technical_knowledge = TechnicalAnalysisRules()
        self.risk_knowledge = RiskPrinciples()
        
        # Training state
        self.memory = []
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.batch_size = 32
        self.training_step = 0
        
        print(f"✅ Neural agent created on device: {self.device}")
        
    def act(self, state, training=True):
        """Choose action using neural network"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        # Exploration
        if training and np.random.random() <= self.epsilon:
            action = np.random.randint(self.action_dim)
            confidence = 1.0 / self.action_dim
        else:
            # Neural network prediction
            with torch.no_grad():
                q_values = self.model(state_tensor)
                action = torch.argmax(q_values).item()
                confidence = torch.softmax(q_values, dim=-1).max().item()
        
        # Apply knowledge constraints for beginners
        if training and self.epsilon > 0.5:  # Early learning phase
            market_volatility = abs(state[0]) if len(state) > 0 else 0
            if market_volatility > 0.25 and action != 0:
                action = 0  # Force hold during high volatility
                confidence = 0.3
        
        action_info = {
            'confidence': confidence,
            'q_values': [0, 0, 0],  # Placeholder
            'exploration': self.epsilon
        }
        
        return action, action_info
    
    def remember(self, state, action, reward, next_state, done, info=None):
        """Store experience in memory"""
        self.memory.append({
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'done': done
        })
        
        # Limit memory size
        if len(self.memory) > 10000:
            self.memory.pop(0)
    
    def replay(self):
        """Train neural network on experiences"""
        if len(self.memory) < self.batch_size:
            return 0.0
        
        # Sample batch
        batch = np.random.choice(self.memory, self.batch_size, replace=False)
        
        states = torch.FloatTensor([exp['state'] for exp in batch]).to(self.device)
        actions = torch.LongTensor([exp['action'] for exp in batch]).to(self.device)
        rewards = torch.FloatTensor([exp['reward'] for exp in batch]).to(self.device)
        next_states = torch.FloatTensor([exp['next_state'] for exp in batch]).to(self.device)
        dones = torch.BoolTensor([exp['done'] for exp in batch]).to(self.device)
        
        # Current Q values
        current_q_values = self.model(states).gather(1, actions.unsqueeze(1))
        
        # Target Q values
        with torch.no_grad():
            next_q_values = self.target_model(next_states).max(1)[0]
            target_q_values = rewards + (0.99 * next_q_values * ~dones)
        
        # Compute loss
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        
        # Update target network
        if self.training_step % 10 == 0:
            self.target_model.load_state_dict(self.model.state_dict())
        
        # Decay exploration
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        self.training_step += 1
        
        return loss.item()
    
    def get_investor_profile(self):
        """Get comprehensive agent profile"""
        if self.memory:
            positive_rewards = sum(1 for exp in self.memory if exp['reward'] > 0)
            win_rate = positive_rewards / len(self.memory)
        else:
            win_rate = 0.5
        
        return {
            'experience_level': min(1.0, len(self.memory) / 1000),
            'total_trades': len(self.memory),
            'win_rate': win_rate * 100,
            'portfolio_value': 10000.0,
            'exploration_rate': self.epsilon,
            'model_parameters': sum(p.numel() for p in self.model.parameters()),
            'device': str(self.device)
        }
    
    def save_model(self, filepath):
        """Save model checkpoint"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'memory_size': len(self.memory)
        }, filepath)
        print(f"💾 Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.target_model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        print(f"📂 Model loaded from {filepath}")

def create_advanced_environment():
    """Create more realistic trading environment"""
    class AdvancedEnv:
        def __init__(self, state_dim=50, initial_capital=10000.0):
            self.observation_space = type('Object', (), {'shape': (state_dim,)})()
            self.initial_capital = initial_capital
            self.portfolio_value = initial_capital
            self.cash = initial_capital
            self.positions = {}
            self.step_count = 0
            self.price_history = []
            
        def reset(self):
            self.portfolio_value = self.initial_capital
            self.cash = self.initial_capital
            self.positions = {}
            self.step_count = 0
            self.price_history = [100.0]  # Starting price
            
            # Generate realistic market state
            state = np.random.randn(50).astype(np.float32)
            
            # Add some realistic features
            state[0] = 0.0  # Price trend
            state[1] = 1.0  # Volume
            state[2] = 50.0  # RSI-like
            state[3] = 0.15  # Volatility
            
            return state
            
        def step(self, action):
            self.step_count += 1
            
            # Generate realistic price movement with momentum
            last_price = self.price_history[-1]
            momentum = np.random.normal(0, 0.02)
            
            # Add some market regimes
            if self.step_count < 25:
                trend = 0.01  # Bull market
            elif self.step_count < 75:
                trend = -0.005  # Bear market
            else:
                trend = 0.0  # Sideways
            
            price_change = trend + momentum + np.random.normal(0, 0.015)
            new_price = max(1.0, last_price * (1 + price_change))
            self.price_history.append(new_price)
            
            # Calculate returns
            market_return = price_change
            
            # Execute action with transaction costs
            transaction_cost = 0.001  # 0.1%
            
            if action == 1 and self.cash > new_price:  # Buy
                # Buy 10% of available cash
                shares_to_buy = int((self.cash * 0.1) / new_price)
                cost = shares_to_buy * new_price * (1 + transaction_cost)
                
                if cost <= self.cash:
                    self.cash -= cost
                    self.positions['STOCK'] = self.positions.get('STOCK', 0) + shares_to_buy
                    reward = market_return * 2  # Leveraged return
                else:
                    reward = market_return * 0.5  # Missed opportunity
                    
            elif action == 2 and self.positions.get('STOCK', 0) > 0:  # Sell
                shares_to_sell = min(self.positions['STOCK'], 10)  # Sell up to 10 shares
                revenue = shares_to_sell * new_price * (1 - transaction_cost)
                
                self.cash += revenue
                self.positions['STOCK'] -= shares_to_sell
                reward = -market_return * 2  # Inverse return
                
            else:  # Hold
                reward = market_return
            
            # Update portfolio value
            stock_value = self.positions.get('STOCK', 0) * new_price
            self.portfolio_value = self.cash + stock_value
            
            # Create next state with realistic features
            next_state = np.random.randn(50).astype(np.float32)
            
            # Add realistic technical indicators
            if len(self.price_history) > 5:
                price_trend = (new_price - self.price_history[-5]) / self.price_history[-5]
                volatility = np.std([self.price_history[-i] for i in range(1, 6)]) / new_price
            else:
                price_trend = 0.0
                volatility = 0.15
            
            next_state[0] = price_trend
            next_state[1] = np.random.uniform(0.8, 1.2)  # Volume
            next_state[2] = np.random.uniform(30, 70)    # RSI-like
            next_state[3] = volatility                   # Volatility
            
            done = self.step_count >= 100
            
            info = {
                'portfolio_value': self.portfolio_value,
                'cash': self.cash,
                'positions': self.positions.copy(),
                'step': self.step_count,
                'price': new_price,
                'action': action
            }
            
            return next_state, reward, done, info
    
    return AdvancedEnv()

def main():
    """Main neural network training function"""
    print("🤖 AI Stock Investor - Neural Network Training")
    print("=" * 60)
    
    # Setup
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    try:
        # Create environment and agent
        env = create_advanced_environment()
        agent = NeuralTradingAgent(state_dim=env.observation_space.shape[0])
        
        print(f"🧠 Neural Network: {agent.get_investor_profile()['model_parameters']} parameters")
        print(f"⚡ Training on: {agent.device}")
        
        # Training configuration
        training_episodes = 200
        
        print(f"\n🎯 Starting Neural Training ({training_episodes} episodes)")
        print("=" * 60)
        
        best_portfolio = 0
        portfolio_history = []
        
        for episode in range(training_episodes):
            state = env.reset()
            total_reward = 0
            done = False
            
            while not done:
                action, action_info = agent.act(state, training=True)
                next_state, reward, done, info = env.step(action)
                
                agent.remember(state, action, reward, next_state, done, info)
                
                # Train neural network
                if len(agent.memory) > agent.batch_size:
                    loss = agent.replay()
                
                state = next_state
                total_reward += reward
            
            # Track performance
            portfolio_value = info['portfolio_value']
            portfolio_history.append(portfolio_value)
            best_portfolio = max(best_portfolio, portfolio_value)
            
            # Episode summary
            if (episode + 1) % 20 == 0 or episode < 5:
                profile = agent.get_investor_profile()
                print(f"Episode {episode + 1:3d}/{training_episodes} | "
                      f"Portfolio: ${portfolio_value:8.2f} | "
                      f"Reward: {total_reward:6.2f} | "
                      f"Exp: {profile['experience_level']:.2f} | "
                      f"Explore: {agent.epsilon:.3f} | "
                      f"Win Rate: {profile['win_rate']:5.1f}%")
        
        # Final results
        print("\n" + "=" * 60)
        print("🏆 NEURAL TRAINING COMPLETED")
        print("=" * 60)
        
        final_profile = agent.get_investor_profile()
        final_return = (portfolio_value - 10000) / 10000
        
        print(f"Final Portfolio: ${portfolio_value:.2f}")
        print(f"Total Return: {final_return:.2%}")
        print(f"Best Portfolio: ${best_portfolio:.2f}")
        print(f"Experience Level: {final_profile['experience_level']:.2f}")
        print(f"Total Experiences: {final_profile['total_trades']}")
        print(f"Final Win Rate: {final_profile['win_rate']:.1f}%")
        print(f"Final Exploration: {agent.epsilon:.3f}")
        
        # Save trained model
        agent.save_model("trained_investor.pth")
        
        # Test knowledge application
        print(f"\n📚 Advanced Knowledge Analysis:")
        market_conditions = {'volatility': 0.18, 'trend': 'uptrend'}
        advice = agent.market_knowledge.get_beginner_advice(market_conditions)
        print(f"Recommended: {advice['recommended_actions'][:2]}")
        
        # Test technical analysis
        prices = np.array([100, 102, 105, 103, 108, 107, 110, 112, 115])
        technicals = agent.technical_knowledge.analyze_trend(prices)
        print(f"Technical Trend: {technicals['trend']}")
        
    except Exception as e:
        logger.error(f"Neural training failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()