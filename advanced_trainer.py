#!/usr/bin/env python3
"""
AI Stock Investor - Advanced Training with Real Components
"""

import os
import sys
import logging
import numpy as np
from datetime import datetime

# Add current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import knowledge modules
from knowledge.market_fundamentals import MarketFundamentals
from knowledge.technical_analysis_rules import TechnicalAnalysisRules
from knowledge.risk_principles import RiskPrinciples

print("✅ Knowledge modules loaded successfully!")

def create_simple_environment():
    """Create a simple trading environment for testing"""
    class SimpleEnv:
        def __init__(self, state_dim=50, initial_capital=10000.0):
            self.observation_space = type('Object', (), {'shape': (state_dim,)})()
            self.initial_capital = initial_capital
            self.portfolio_value = initial_capital
            self.step_count = 0
            
        def reset(self):
            self.portfolio_value = self.initial_capital
            self.step_count = 0
            return np.random.randn(50).astype(np.float32)
            
        def step(self, action):
            self.step_count += 1
            
            # Simulate market with some patterns
            if self.step_count < 10:
                market_return = np.random.normal(0.01, 0.02)  # Slight uptrend
            else:
                market_return = np.random.normal(0.00, 0.03)  # More volatile
            
            # Apply action with realistic impacts
            if action == 1:  # Buy
                reward = market_return * 2  # Leveraged returns
                self.portfolio_value *= (1 + market_return)
            elif action == 2:  # Sell
                reward = -market_return * 2  # Inverse returns  
                self.portfolio_value *= (1 - market_return)
            else:  # Hold
                reward = market_return * 0.5  # Reduced returns
                self.portfolio_value *= (1 + market_return * 0.5)
            
            next_state = np.random.randn(50).astype(np.float32)
            done = self.step_count >= 100
            
            info = {
                'portfolio_value': self.portfolio_value,
                'step': self.step_count,
                'action': action
            }
            
            return next_state, reward, done, info
    
    return SimpleEnv()

def create_simple_agent(state_dim):
    """Create a simple neural network agent"""
    class SimpleAgent:
        def __init__(self, state_dim, action_dim=3):
            self.state_dim = state_dim
            self.action_dim = action_dim
            self.memory = []
            self.epsilon = 1.0  # Exploration rate
            
            # Knowledge modules
            self.market_knowledge = MarketFundamentals()
            self.technical_knowledge = TechnicalAnalysisRules()
            self.risk_knowledge = RiskPrinciples()
            
            # Simple Q-table (instead of neural network for simplicity)
            self.q_table = {}
            
        def get_state_key(self, state):
            """Convert state to hashable key"""
            return tuple(state[:5].round(2))  # Use first 5 features as key
            
        def act(self, state, training=True):
            """Choose action with exploration"""
            state_key = self.get_state_key(state)
            
            # Initialize Q-values if new state
            if state_key not in self.q_table:
                self.q_table[state_key] = np.random.randn(self.action_dim) * 0.1
            
            # Exploration vs exploitation
            if training and np.random.random() < self.epsilon:
                action = np.random.randint(self.action_dim)
            else:
                action = np.argmax(self.q_table[state_key])
            
            # Apply beginner knowledge constraints
            if training:
                market_volatility = abs(state[0]) if len(state) > 0 else 0
                if market_volatility > 0.3 and action != 0:  # High volatility -> hold
                    action = 0
            
            action_info = {
                'confidence': 1.0 - self.epsilon,
                'q_values': self.q_table[state_key].tolist()
            }
            
            return action, action_info
            
        def remember(self, state, action, reward, next_state, done, info=None):
            """Store experience"""
            self.memory.append({
                'state': state,
                'action': action,
                'reward': reward,
                'next_state': next_state,
                'done': done
            })
            
            # Keep memory size manageable
            if len(self.memory) > 1000:
                self.memory.pop(0)
                
        def replay(self, batch_size=32):
            """Learn from experiences"""
            if len(self.memory) < batch_size:
                return 0.0
                
            # Sample random experiences
            batch = np.random.choice(self.memory, batch_size, replace=False)
            total_loss = 0
            
            for experience in batch:
                state = experience['state']
                action = experience['action']
                reward = experience['reward']
                next_state = experience['next_state']
                done = experience['done']
                
                state_key = self.get_state_key(state)
                next_state_key = self.get_state_key(next_state)
                
                # Initialize Q-values if needed
                if state_key not in self.q_table:
                    self.q_table[state_key] = np.random.randn(self.action_dim) * 0.1
                if next_state_key not in self.q_table:
                    self.q_table[next_state_key] = np.random.randn(self.action_dim) * 0.1
                
                # Q-learning update
                current_q = self.q_table[state_key][action]
                if done:
                    target_q = reward
                else:
                    target_q = reward + 0.95 * np.max(self.q_table[next_state_key])
                
                # Update Q-value
                self.q_table[state_key][action] = current_q + 0.1 * (target_q - current_q)
                total_loss += abs(target_q - current_q)
            
            # Decay exploration rate
            self.epsilon = max(0.01, self.epsilon * 0.995)
            
            return total_loss / batch_size
            
        def get_investor_profile(self):
            """Get agent profile"""
            win_rate = 0.5  # Placeholder
            if self.memory:
                positive_rewards = sum(1 for exp in self.memory if exp['reward'] > 0)
                win_rate = positive_rewards / len(self.memory)
                
            return {
                'experience_level': min(1.0, len(self.memory) / 1000),
                'total_trades': len(self.memory),
                'win_rate': win_rate * 100,
                'portfolio_value': 10000.0,  # Placeholder
                'exploration_rate': self.epsilon
            }
    
    return SimpleAgent(state_dim)

def main():
    """Main training function with real AI components"""
    print("🤖 AI Stock Investor - Advanced Training")
    print("=" * 50)
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    try:
        # Create environment and agent
        env = create_simple_environment()
        agent = create_simple_agent(state_dim=env.observation_space.shape[0])
        
        print(f"✅ Environment created: {env.observation_space.shape[0]} state dimensions")
        print(f"✅ Agent created with knowledge integration")
        
        # Training configuration
        training_episodes = 100
        
        print(f"\n🎯 Starting Advanced Training ({training_episodes} episodes)")
        print("=" * 50)
        
        # Training loop
        for episode in range(training_episodes):
            state = env.reset()
            total_reward = 0
            done = False
            step = 0
            
            while not done:
                # Get agent action with exploration
                action, action_info = agent.act(state, training=True)
                
                # Execute action
                next_state, reward, done, info = env.step(action)
                
                # Remember experience
                agent.remember(state, action, reward, next_state, done, info)
                
                # Learn from experience
                if len(agent.memory) > 32:
                    loss = agent.replay(32)
                
                state = next_state
                total_reward += reward
                step += 1
            
            # Get agent profile
            profile = agent.get_investor_profile()
            
            # Episode summary
            if (episode + 1) % 10 == 0 or episode == 0:
                print(f"Episode {episode + 1:3d}/{training_episodes} | "
                      f"Portfolio: ${info['portfolio_value']:8.2f} | "
                      f"Reward: {total_reward:6.2f} | "
                      f"Exp: {profile['experience_level']:.2f} | "
                      f"Explore: {agent.epsilon:.3f}")
        
        # Final results
        print("\n" + "=" * 50)
        print("🏆 TRAINING COMPLETED")
        print("=" * 50)
        
        final_profile = agent.get_investor_profile()
        print(f"Final Portfolio: ${info['portfolio_value']:.2f}")
        print(f"Total Return: {(info['portfolio_value'] - 10000) / 10000:.2%}")
        print(f"Experience Level: {final_profile['experience_level']:.2f}")
        print(f"Total Trades: {final_profile['total_trades']}")
        print(f"Win Rate: {final_profile['win_rate']:.1f}%")
        print(f"Final Exploration: {agent.epsilon:.3f}")
        
        # Test the trained agent
        print(f"\n🧪 Testing Trained Agent:")
        test_state = env.reset()
        test_action, test_info = agent.act(test_state, training=False)
        print(f"Test Action: {test_action}")
        print(f"Q-values: {[f'{q:.3f}' for q in test_info['q_values']]}")
        print(f"Confidence: {test_info['confidence']:.3f}")
        
        # Show knowledge application
        print(f"\n📚 Knowledge Application:")
        market_conditions = {'volatility': 0.18}
        advice = agent.market_knowledge.get_beginner_advice(market_conditions)
        print(f"Market Advice: {advice['recommended_actions'][0]}")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()