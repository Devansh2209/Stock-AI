#!/usr/bin/env python3
"""
Main training script for AI Stock Investor - FIXED IMPORTS
"""

import os
import sys
import logging
from datetime import datetime

# Add the project root to Python path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# Now import your modules
try:
    from src.agent.trading_agent import TradingAgent
    from src.environment.trading_env import TradingEnvironment
    from src.simulation.backtester import Backtester
    print("✅ All imports successful!")
except ImportError as e:
    print(f"❌ Import failed: {e}")
    sys.exit(1)

def setup_logging():
    """Setup logging configuration"""
    os.makedirs('logs', exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f'logs/training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
            logging.StreamHandler()
        ]
    )

def main():
    """Main training function"""
    setup_logging()
    logger = logging.getLogger(__name__)
    
    print("🤖 Starting AI Stock Investor Training...")
    logger.info("Initializing AI Stock Investor")
    
    # Configuration
    symbols = ['AAPL']  # Start with just one symbol for testing
    initial_capital = 10000.0
    training_episodes = 10  # Small number for testing
    
    try:
        # 1. Create trading environment
        logger.info("Creating trading environment")
        env = TradingEnvironment(
            symbols=symbols,
            initial_capital=initial_capital,
            use_live_data=False  # Use simulated data for initial training
        )
        
        # 2. Create AI investor agent
        logger.info("Creating trading agent")
        state_dim = env.observation_space.shape[0]
        print(f"State dimension: {state_dim}")
        
        agent = TradingAgent(
            state_dim=state_dim,
            action_dim=3,  # Buy/Hold/Sell
            initial_capital=initial_capital,
            learning_rate=0.001
        )
        
        # 3. Training loop
        logger.info(f"Starting training for {training_episodes} episodes")
        
        for episode in range(training_episodes):
            state = env.reset()
            total_reward = 0
            done = False
            step = 0
            
            while not done and step < 100:  # Limit steps per episode
                # Agent decides action
                action = agent.act(state, training=True)
                
                # Execute action in environment
                next_state, reward, done, info = env.step(action)
                
                # Remember experience
                agent.remember(state, action, reward, next_state, done, info)
                
                # Learn from experience
                if len(agent.memory) > 32:
                    loss = agent.replay(32)
                
                state = next_state
                total_reward += reward
                step += 1
            
            # Episode summary
            portfolio_value = info.get('portfolio_value', initial_capital)
            
            print(f"Episode {episode + 1}/{training_episodes} | "
                  f"Total Reward: {total_reward:.2f} | "
                  f"Portfolio: ${portfolio_value:.2f} | "
                  f"Steps: {step}")
        
        print("✅ Training completed successfully!")
        
        # Test the trained agent
        print("\n🧪 Testing trained agent...")
        state = env.reset()
        action, info = agent.act(state, training=False)
        print(f"Test action: {action}, Confidence: {info.get('confidence', 0):.2f}")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    main()