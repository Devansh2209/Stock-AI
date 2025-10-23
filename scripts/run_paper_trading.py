#!/usr/bin/env python3
"""
Live paper trading with trained model
"""

import os
import sys
import logging
from datetime import datetime

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.agent.trading_agent import TradingAgent
from src.environment.live_data_feed import LiveDataFeed
from src.simulation.live_paper_trading import LivePaperTrading, PaperTradingSession
from src.models.model_manager import ModelManager

def main():
    """Run live paper trading with trained model"""
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    print("📈 Starting Live Paper Trading...")
    
    try:
        # 1. Load trained model
        model_manager = ModelManager(model_dir="saved_models")
        
        # Create agent with same dimensions as during training
        agent = TradingAgent(state_dim=50, action_dim=3)  # Adjust dimensions as needed
        
        # Load the trained weights
        try:
            model_manager.load_checkpoint("final_model.pth")
            print("✅ Loaded trained model")
        except FileNotFoundError:
            print("❌ No trained model found. Please train first using train_investor.py")
            return
        
        # 2. Setup paper trading session
        session = PaperTradingSession(
            session_id=f"paper_trading_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            initial_capital=10000.0,
            symbols=['AAPL', 'MSFT', 'GOOGL'],
            update_interval=60  # Check every minute
        )
        
        # 3. Initialize data feed and paper trading
        data_feed = LiveDataFeed(symbols=session.symbols)
        paper_trading = LivePaperTrading(data_feed=data_feed, session=session)
        
        # 4. Start trading
        print("🚀 Starting paper trading session...")
        print("Press Ctrl+C to stop trading")
        
        paper_trading.start_trading(agent)
        
        try:
            # Monitor performance
            while paper_trading.is_running:
                import time
                time.sleep(60)  # Check every minute
                
                # Print current performance
                performance = paper_trading.get_current_performance()
                print(f"\n📊 Live Performance Update:")
                print(f"Portfolio Value: ${performance['current_value']:.2f}")
                print(f"Total Return: {performance['total_return']:.2%}")
                print(f"Cash: ${performance['cash']:.2f}")
                print(f"Positions: {performance['positions']}")
                print(f"Total Trades: {performance['total_trades']}")
                
        except KeyboardInterrupt:
            print("\n🛑 Stopping paper trading...")
        
        finally:
            # 5. Stop trading and generate report
            paper_trading.stop_trading()
            report = paper_trading.generate_session_report()
            
            print("\n" + "="*50)
            print("📋 PAPER TRADING SESSION REPORT")
            print("="*50)
            print(f"Session ID: {report['session_info']['id']}")
            print(f"Duration: {report['session_info']['duration']}")
            print(f"Final Portfolio: ${report['performance']['current_value']:.2f}")
            print(f"Total Return: {report['performance']['total_return']:.2%}")
            print(f"Total Trades: {report['statistics']['total_trades']}")
            print("="*50)
            
    except Exception as e:
        logger.error(f"Paper trading failed: {e}")
        raise

if __name__ == "__main__":
    main()