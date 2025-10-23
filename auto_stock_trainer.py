#!/usr/bin/env python3
"""
Fully Automated Stock Trainer - Discovers and trains on ALL stocks automatically
Runs continuously in background, cycling through different stock universes
"""

import os
import sys
import time
import json
import logging
from datetime import datetime, timedelta
import signal
import threading
from typing import List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stock_discoverer import StockDiscoverer
from real_world_trainer import RealWorldTradingEnvironment, NeuralTradingAgent

class AutomatedStockTrainer:
    """
    Fully automated training system that:
    - Discovers stocks automatically
    - Cycles through different universes
    - Runs continuously
    - Auto-saves progress
    - Handles errors gracefully
    """
    
    def __init__(self, training_sessions_dir: str = "auto_training_sessions"):
        self.discoverer = StockDiscoverer()
        self.training_sessions_dir = training_sessions_dir
        self.should_stop = False
        self.current_session = None
        
        # Create directories
        os.makedirs(training_sessions_dir, exist_ok=True)
        os.makedirs("auto_models", exist_ok=True)
        
        # Training state
        self.training_history = []
        self.last_trained_universe = None
        self.total_episodes_trained = 0
        self.session_start_time = datetime.now()
        
        # Setup signal handling for graceful shutdown
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
        
        self.logger = self.setup_logging()
        
        print("🤖 Fully Automated Stock Trainer Initialized")
        print("============================================")
        print("🔍 Will automatically discover stocks")
        print("🔄 Will cycle through different market sectors")  
        print("💾 Will auto-save progress every 30 minutes")
        print("⏸️  Press Ctrl+C to pause training")
    
    def setup_logging(self):
        """Setup logging for automated training"""
        log_dir = "auto_training_logs"
        os.makedirs(log_dir, exist_ok=True)
        
        logger = logging.getLogger('AutoTrainer')
        logger.setLevel(logging.INFO)
        
        # File handler
        log_file = os.path.join(log_dir, f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
    
    def signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully"""
        print(f"\n🛑 Received shutdown signal at {datetime.now()}")
        self.should_stop = True
    
    def save_training_state(self):
        """Save current training state"""
        state = {
            'last_trained_universe': self.last_trained_universe,
            'total_episodes_trained': self.total_episodes_trained,
            'training_history': self.training_history,
            'session_start_time': self.session_start_time.isoformat(),
            'current_time': datetime.now().isoformat()
        }
        
        state_file = os.path.join(self.training_sessions_dir, "training_state.json")
        with open(state_file, 'w') as f:
            json.dump(state, f, indent=2)
        
        self.logger.info("💾 Training state saved")
    
    def load_training_state(self):
        """Load previous training state"""
        state_file = os.path.join(self.training_sessions_dir, "training_state.json")
        
        if os.path.exists(state_file):
            try:
                with open(state_file, 'r') as f:
                    state = json.load(f)
                
                self.last_trained_universe = state.get('last_trained_universe')
                self.total_episodes_trained = state.get('total_episodes_trained', 0)
                self.training_history = state.get('training_history', [])
                self.session_start_time = datetime.fromisoformat(state.get('session_start_time', datetime.now().isoformat()))
                
                self.logger.info("📂 Loaded previous training state")
                return True
            except Exception as e:
                self.logger.error(f"Failed to load training state: {e}")
        
        return False
    
    def train_on_universe(self, universe_name: str, stocks: List[str], episodes: int = 100):
        """Train on a specific stock universe"""
        self.logger.info(f"🎯 Starting training on universe: {universe_name}")
        self.logger.info(f"📊 Stocks: {', '.join(stocks)}")
        
        try:
            # Create environment
            env = RealWorldTradingEnvironment(
                symbols=stocks,
                initial_capital=10000.0,
                lookback_days=252
            )
            
            # Load or create agent
            agent = NeuralTradingAgent(state_dim=env.observation_space.shape[0])
            model_path = f"auto_models/universal_investor.pth"
            
            if os.path.exists(model_path):
                self.logger.info("📂 Loading universal model...")
                agent.load_model(model_path)
            
            # Training session
            session_results = {
                'universe': universe_name,
                'stocks': stocks,
                'start_time': datetime.now().isoformat(),
                'episodes': [],
                'best_portfolio': 0
            }
            
            for episode in range(episodes):
                if self.should_stop:
                    break
                
                state = env.reset()
                total_reward = 0
                done = False
                
                while not done and not self.should_stop:
                    action, action_info = agent.act(state, training=True)
                    next_state, reward, done, info = env.step(action)
                    
                    agent.remember(state, action, reward, next_state, done, info)
                    
                    if len(agent.memory) > agent.batch_size:
                        loss = agent.replay()
                    
                    state = next_state
                    total_reward += reward
                
                portfolio_value = info['portfolio_value']
                session_results['best_portfolio'] = max(session_results['best_portfolio'], portfolio_value)
                
                episode_result = {
                    'episode': episode + 1,
                    'portfolio_value': portfolio_value,
                    'total_reward': total_reward,
                    'experience_level': agent.get_investor_profile()['experience_level']
                }
                session_results['episodes'].append(episode_result)
                
                self.total_episodes_trained += 1
                
                # Log progress every 10 episodes
                if (episode + 1) % 10 == 0:
                    profile = agent.get_investor_profile()
                    self.logger.info(
                        f"Universe: {universe_name} | "
                        f"Episode: {episode + 1}/{episodes} | "
                        f"Portfolio: ${portfolio_value:.2f} | "
                        f"Exp: {profile['experience_level']:.3f} | "
                        f"Total Episodes: {self.total_episodes_trained}"
                    )
            
            # Save session results
            session_results['end_time'] = datetime.now().isoformat()
            session_results['final_portfolio'] = portfolio_value
            session_results['final_experience'] = agent.get_investor_profile()['experience_level']
            
            self.training_history.append(session_results)
            
            # Save the universal model
            agent.save_model(model_path)
            self.logger.info(f"💾 Universal model saved: {model_path}")
            
            # Save training state
            self.save_training_state()
            
            return session_results
            
        except Exception as e:
            self.logger.error(f"❌ Training failed on universe {universe_name}: {e}")
            return None
    
    def run_continuous_training(self):
        """Main continuous training loop"""
        self.logger.info("🚀 Starting continuous automated training")
        
        # Load previous state
        self.load_training_state()
        
        # Initial stock discovery
        self.logger.info("🔍 Performing initial stock discovery...")
        self.discoverer.discover_all_stocks()
        
        training_cycle = 0
        
        while not self.should_stop:
            training_cycle += 1
            self.logger.info(f"\n🔄 Starting training cycle {training_cycle}")
            
            # Get next universe to train on
            universe_name, stocks = self.discoverer.get_next_training_universe(self.last_trained_universe)
            
            # Validate stocks have data
            valid_stocks = self.discoverer.validate_stocks(stocks)
            
            if not valid_stocks:
                self.logger.warning(f"⚠️ No valid stocks in universe {universe_name}, skipping")
                self.last_trained_universe = universe_name
                time.sleep(60)
                continue
            
            # Train on this universe
            session_result = self.train_on_universe(universe_name, valid_stocks, episodes=50)
            
            if session_result:
                self.logger.info(
                    f"✅ Completed {universe_name} | "
                    f"Final: ${session_result['final_portfolio']:.2f} | "
                    f"Best: ${session_result['best_portfolio']:.2f} | "
                    f"Exp: {session_result['final_experience']:.3f}"
                )
            
            self.last_trained_universe = universe_name
            
            # Save comprehensive report
            self.save_comprehensive_report()
            
            # Check if we should stop
            if self.should_stop:
                break
            
            # Brief pause between universes
            self.logger.info("⏸️  Pausing for 30 seconds before next universe...")
            for i in range(30):
                if self.should_stop:
                    break
                time.sleep(1)
            
            # Refresh stock discovery every 10 cycles
            if training_cycle % 10 == 0:
                self.logger.info("🔍 Refreshing stock discovery...")
                self.discoverer.discover_all_stocks()
        
        self.logger.info("🛑 Automated training stopped")
        self.save_comprehensive_report()
    
    def save_comprehensive_report(self):
        """Save a comprehensive training report"""
        report = {
            'total_episodes_trained': self.total_episodes_trained,
            'session_duration': str(datetime.now() - self.session_start_time),
            'training_history': self.training_history,
            'current_universe': self.last_trained_universe,
            'report_time': datetime.now().isoformat()
        }
        
        report_file = os.path.join(self.training_sessions_dir, f"training_report_{datetime.now().strftime('%Y%m%d_%H%M')}.json")
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        self.logger.info(f"📊 Comprehensive report saved: {report_file}")
    
    def print_status(self):
        """Print current training status"""
        duration = datetime.now() - self.session_start_time
        print(f"\n📊 AUTOMATED TRAINING STATUS")
        print(f"⏱️  Duration: {duration}")
        print(f"🎯 Total Episodes: {self.total_episodes_trained}")
        print(f"🌐 Current Universe: {self.last_trained_universe}")
        print(f"📈 Training Cycles: {len(self.training_history)}")
        
        if self.training_history:
            latest = self.training_history[-1]
            print(f"💼 Latest Portfolio: ${latest['final_portfolio']:.2f}")
            print(f"⭐ Best Portfolio: ${latest['best_portfolio']:.2f}")
            print(f"🧠 Experience: {latest['final_experience']:.3f}")

def main():
    """Start the fully automated trainer"""
    print("🤖 AI Stock Investor - Fully Automated Training")
    print("==============================================")
    print("This system will:")
    print("🔍 Automatically discover stocks from ETFs and sectors")
    print("🔄 Cycle through different market universes") 
    print("📚 Learn from real market data continuously")
    print("💾 Auto-save progress every session")
    print("⏸️  Press Ctrl+C to pause at any time")
    print("\n🚀 Starting in 5 seconds...")
    
    time.sleep(5)
    
    trainer = AutomatedStockTrainer()
    
    try:
        trainer.run_continuous_training()
    except KeyboardInterrupt:
        print("\n🛑 Manual interruption detected")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        trainer.save_comprehensive_report()
        trainer.print_status()
        print("✅ Automated training session completed")

if __name__ == "__main__":
    main()