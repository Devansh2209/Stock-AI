#!/usr/bin/env python3
"""
Main training script for AI Stock Investor
"""

import os
import sys
import logging
from datetime import datetime

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.agent.trading_agent import TradingAgent
from src.environment.trading_env import TradingEnvironment
from src.simulation.backtester import Backtester
from src.models.model_manager import ModelManager

def setup_logging():
    """Setup logging configuration"""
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
    symbols = ['AAPL', 'MSFT', 'GOOGL']  # Start with simple, stable stocks
    initial_capital = 10000.0
    training_episodes = 1000
    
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
        agent = TradingAgent(
            state_dim=state_dim,
            action_dim=3,  # Buy/Hold/Sell
            initial_capital=initial_capital,
            learning_rate=0.001
        )
        
        # 3. Model manager for saving/loading
        model_manager = ModelManager(model_dir="saved_models")
        
        # 4. Training loop
        logger.info(f"Starting training for {training_episodes} episodes")
        
        for episode in range(training_episodes):
            state = env.reset()
            total_reward = 0
            done = False
            step = 0
            
            while not done:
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
            profile = agent.get_investor_profile()
            
            print(f"Episode {episode + 1}/{training_episodes} | "
                  f"Total Reward: {total_reward:.2f} | "
                  f"Portfolio: ${portfolio_value:.2f} | "
                  f"Experience: {profile['experience_level']:.2f} | "
                  f"Win Rate: {profile['win_rate']:.1f}%")
            
            # Save checkpoint every 100 episodes
            if (episode + 1) % 100 == 0:
                checkpoint_file = f"checkpoint_episode_{episode + 1}.pth"
                model_manager.save_checkpoint(
                    checkpoint_file, 
                    performance=total_reward,
                    metadata={
                        'episode': episode + 1,
                        'portfolio_value': portfolio_value,
                        'experience_level': profile['experience_level']
                    }
                )
        
        # 5. Save final model
        logger.info("Training completed, saving final model")
        model_manager.save_checkpoint("final_model.pth")
        
        # 6. Run backtest on trained model
        logger.info("Running backtest on trained model")
        backtester = Backtester()
        backtest_result = backtester.run_backtest(
            agent=agent,
            symbol='AAPL',
            start_date='2023-01-01',
            end_date='2023-12-31'
        )
        
        # 7. Generate performance report
        print("\n" + "="*50)
        print("🏆 TRAINING COMPLETED - PERFORMANCE SUMMARY")
        print("="*50)
        print(f"Total Return: {backtest_result.total_return:.2%}")
        print(f"Sharpe Ratio: {backtest_result.sharpe_ratio:.2f}")
        print(f"Max Drawdown: {backtest_result.max_drawdown:.2%}")
        print(f"Win Rate: {backtest_result.win_rate:.2%}")
        print(f"Final Portfolio: ${backtest_result.final_capital:.2f}")
        print("="*50)
        
        # Generate visual report
        backtester.generate_report(backtest_result, "training_report.png")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise

if __name__ == "__main__":
    main()