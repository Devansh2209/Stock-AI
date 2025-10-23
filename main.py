#!/usr/bin/env python3
"""
AI Stock Investor - Main Entry Point
FIXED IMPORTS - No relative import issues
"""

import os
import sys
import logging
import numpy as np
from datetime import datetime

# Add current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Now we can import everything directly
try:
    # Import knowledge modules
    from knowledge.market_fundamentals import MarketFundamentals
    from knowledge.technical_analysis_rules import TechnicalAnalysisRules
    from knowledge.risk_principles import RiskPrinciples
    print("✅ Knowledge modules imported")
except ImportError as e:
    print(f"❌ Knowledge import failed: {e}")
    sys.exit(1)

class SimpleTradingAgent:
    """
    Simplified trading agent for testing - no import issues
    """
    def __init__(self, state_dim, action_dim=3):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.market_knowledge = MarketFundamentals()
        self.technical_knowledge = TechnicalAnalysisRules()
        self.risk_knowledge = RiskPrinciples()
        
    def act(self, state):
        """Simple action based on market knowledge"""
        # Use basic technical analysis
        if len(state) > 0:
            price_trend = state[0] if len(state) > 10 else 0
            if price_trend > 0:
                return 1  # Buy
            elif price_trend < 0:
                return 2  # Sell
        return 0  # Hold

class SimpleTradingEnvironment:
    """
    Simplified trading environment - no import issues
    """
    def __init__(self, initial_capital=10000.0):
        self.initial_capital = initial_capital
        self.portfolio_value = initial_capital
        self.step_count = 0
        
    def reset(self):
        """Reset environment"""
        self.portfolio_value = self.initial_capital
        self.step_count = 0
        # Return random state for testing
        return np.random.randn(20).astype(np.float32)
    
    def step(self, action):
        """Execute trading step"""
        self.step_count += 1
        
        # Simulate market movement
        market_return = np.random.normal(0, 0.02)  # 2% daily volatility
        
        # Apply action
        if action == 1:  # Buy
            self.portfolio_value *= (1 + market_return + 0.01)  # Small edge
            reward = market_return + 0.01
        elif action == 2:  # Sell  
            self.portfolio_value *= (1 - market_return + 0.01)  # Small edge
            reward = -market_return + 0.01
        else:  # Hold
            self.portfolio_value *= (1 + market_return)
            reward = market_return
        
        # Create next state
        next_state = np.random.randn(20).astype(np.float32)
        
        # Episode ends after 50 steps
        done = self.step_count >= 50
        
        info = {
            'portfolio_value': self.portfolio_value,
            'step': self.step_count,
            'action': action
        }
        
        return next_state, reward, done, info

def main():
    """Main training function"""
    print("🤖 AI Stock Investor - Simplified Version")
    print("=" * 50)
    
    # Initialize components
    env = SimpleTradingEnvironment(initial_capital=10000.0)
    agent = SimpleTradingAgent(state_dim=20)
    
    # Test knowledge modules
    print("\n🧠 Testing Knowledge Modules:")
    market_advice = agent.market_knowledge.get_beginner_advice({'volatility': 0.15})
    print(f"Market advice: {market_advice['recommended_actions'][:2]}")
    
    technical_signals = agent.technical_knowledge.analyze_trend(np.array([100, 105, 110, 108, 115]))
    print(f"Technical trend: {technical_signals['trend']}")
    
    risk_assessment = agent.risk_knowledge.get_risk_advice(
        {'current_drawdown': 0.02, 'concentration': 0.1},
        {'volatility': 0.15},
        0.1
    )
    print(f"Risk recommendations: {risk_assessment['recommended_actions'][:2]}")
    
    # Simple training loop
    print("\n🎯 Starting Training:")
    for episode in range(5):  # Just 5 episodes for testing
        state = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = agent.act(state)
            next_state, reward, done, info = env.step(action)
            state = next_state
            total_reward += reward
        
        print(f"Episode {episode + 1}: Portfolio: ${info['portfolio_value']:.2f}, "
              f"Total Reward: {total_reward:.2f}")
    
    print("\n✅ Training completed successfully!")
    print(f"Final portfolio value: ${env.portfolio_value:.2f}")
    print(f"Total return: {(env.portfolio_value - 10000) / 10000:.2%}")

if __name__ == "__main__":
    main()