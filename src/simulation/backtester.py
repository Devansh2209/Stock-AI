"""
Backtester - Historical performance testing for trading strategies
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from datetime import datetime, timedelta
import logging
from dataclasses import dataclass
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

from ..environment.trading_env import TradingEnvironment
from ..agent.trading_agent import TradingAgent
from .performance_analyzer import PerformanceAnalyzer, TradingMetrics

@dataclass
class BacktestResult:
    """Results from a backtesting session"""
    total_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    total_trades: int
    profitable_trades: int
    avg_trade_return: float
    start_date: datetime
    end_date: datetime
    initial_capital: float
    final_capital: float
    trading_days: int
    daily_returns: List[float]
    portfolio_values: List[float]
    trade_history: List[Dict[str, Any]]
    metrics: TradingMetrics

class Backtester:
    """
    Comprehensive backtesting system for trading strategies
    Tests strategies on historical data with realistic market conditions
    """
    
    def __init__(self,
                 initial_capital: float = 10000.0,
                 commission: float = 0.001,  # 0.1% per trade
                 slippage: float = 0.001,    # 0.1% slippage
                 risk_free_rate: float = 0.02):  # 2% annual
        
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage = slippage
        self.risk_free_rate = risk_free_rate
        
        self.performance_analyzer = PerformanceAnalyzer()
        self.logger = logging.getLogger(__name__)
    
    def run_backtest(self,
                    agent: TradingAgent,
                    symbol: str,
                    start_date: str,
                    end_date: str,
                    data_source: str = 'yahoo') -> BacktestResult:
        """
        Run backtest for a trading agent on historical data
        
        Args:
            agent: Trading agent to test
            symbol: Stock symbol to trade
            start_date: Backtest start date (YYYY-MM-DD)
            end_date: Backtest end date (YYYY-MM-DD)
            data_source: Data source for historical data
            
        Returns:
            BacktestResult with performance metrics
        """
        self.logger.info(f"Starting backtest for {symbol} from {start_date} to {end_date}")
        
        # Load historical data
        historical_data = self._load_historical_data(symbol, start_date, end_date, data_source)
        
        if historical_data.empty:
            raise ValueError(f"No historical data found for {symbol} in the specified date range")
        
        # Initialize tracking variables
        portfolio_value = self.initial_capital
        cash = self.initial_capital
        positions = {}
        trade_history = []
        daily_returns = []
        portfolio_values = [portfolio_value]
        
        # Convert date index to list for iteration
        dates = historical_data.index.tolist()
        
        # Main backtest loop
        for i, current_date in enumerate(dates):
            if i == 0:
                continue  # Skip first day (no previous data)
            
            # Get current and previous prices
            current_data = historical_data.loc[current_date]
            previous_date = dates[i-1]
            previous_data = historical_data.loc[previous_date]
            
            current_price = current_data['Close']
            previous_price = previous_data['Close']
            
            # Calculate daily market return
            market_return = (current_price - previous_price) / previous_price
            
            # Prepare state for agent
            state = self._prepare_state(
                current_data, portfolio_value, cash, positions, market_return
            )
            
            # Get agent's action
            action, action_info = agent.act(state, training=False)
            
            # Execute trade with realistic market impact
            trade_result = self._execute_trade(
                action, symbol, current_price, cash, positions, current_date
            )
            
            # Update portfolio
            if trade_result['executed']:
                cash = trade_result['new_cash']
                positions = trade_result['new_positions']
                trade_history.append(trade_result['trade_record'])
            
            # Update portfolio value
            portfolio_value = cash + sum(
                shares * current_price for shares in positions.values()
            )
            
            # Calculate daily return
            if i > 1:
                daily_return = (portfolio_value - portfolio_values[-1]) / portfolio_values[-1]
                daily_returns.append(daily_return)
            
            portfolio_values.append(portfolio_value)
        
        # Calculate performance metrics
        metrics = self.performance_analyzer.calculate_metrics(
            initial_capital=self.initial_capital,
            final_capital=portfolio_value,
            daily_returns=daily_returns,
            trade_history=trade_history,
            risk_free_rate=self.risk_free_rate
        )
        
        # Create result object
        result = BacktestResult(
            total_return=metrics.total_return,
            sharpe_ratio=metrics.sharpe_ratio,
            max_drawdown=metrics.max_drawdown,
            win_rate=metrics.win_rate,
            total_trades=metrics.total_trades,
            profitable_trades=metrics.profitable_trades,
            avg_trade_return=metrics.avg_trade_return,
            start_date=dates[0],
            end_date=dates[-1],
            initial_capital=self.initial_capital,
            final_capital=portfolio_value,
            trading_days=len(dates),
            daily_returns=daily_returns,
            portfolio_values=portfolio_values,
            trade_history=trade_history,
            metrics=metrics
        )
        
        self.logger.info(f"Backtest completed: {result.total_return:.2%} return, "
                        f"Sharpe: {result.sharpe_ratio:.2f}, "
                        f"Max DD: {result.max_drawdown:.2%}")
        
        return result
    
    def _load_historical_data(self, 
                            symbol: str, 
                            start_date: str, 
                            end_date: str,
                            data_source: str) -> pd.DataFrame:
        """Load historical price data"""
        try:
            if data_source == 'yahoo':
                import yfinance as yf
                ticker = yf.Ticker(symbol)
                data = ticker.history(start=start_date, end=end_date)
                
                # Calculate additional features
                data['Returns'] = data['Close'].pct_change()
                data['SMA_20'] = data['Close'].rolling(window=20).mean()
                data['SMA_50'] = data['Close'].rolling(window=50).mean()
                data['Volatility'] = data['Returns'].rolling(window=20).std()
                
                return data
            else:
                raise ValueError(f"Unsupported data source: {data_source}")
                
        except Exception as e:
            self.logger.error(f"Error loading data for {symbol}: {e}")
            return pd.DataFrame()
    
    def _prepare_state(self,
                      current_data: pd.Series,
                      portfolio_value: float,
                      cash: float,
                      positions: Dict[str, int],
                      market_return: float) -> np.ndarray:
        """Prepare state vector for agent"""
        state_features = []
        
        # Price features
        state_features.extend([
            current_data['Close'],
            current_data['Open'],
            current_data['High'], 
            current_data['Low'],
            current_data['Volume']
        ])
        
        # Technical indicators
        state_features.extend([
            current_data.get('SMA_20', current_data['Close']),
            current_data.get('SMA_50', current_data['Close']),
            current_data.get('Volatility', 0.15),
            market_return
        ])
        
        # Portfolio features
        state_features.extend([
            portfolio_value,
            cash,
            len(positions),
            sum(positions.values()) if positions else 0
        ])
        
        return np.array(state_features, dtype=np.float32)
    
    def _execute_trade(self,
                      action: int,
                      symbol: str,
                      price: float,
                      cash: float,
                      positions: Dict[str, int],
                      timestamp: datetime) -> Dict[str, Any]:
        """Execute trade with realistic market impact"""
        result = {
            'executed': False,
            'new_cash': cash,
            'new_positions': positions.copy(),
            'trade_record': None
        }
        
        # Apply slippage
        execution_price = price * (1 + np.random.normal(0, self.slippage))
        
        try:
            if action == 1:  # Buy
                # Calculate maximum affordable shares
                max_shares = int(cash / (execution_price * (1 + self.commission)))
                
                if max_shares > 0:
                    # Randomize order size for realism
                    shares_to_buy = min(max_shares, np.random.randint(1, max_shares + 1))
                    cost = shares_to_buy * execution_price * (1 + self.commission)
                    
                    if cost <= cash:
                        # Execute buy
                        result['new_cash'] = cash - cost
                        result['new_positions'][symbol] = result['new_positions'].get(symbol, 0) + shares_to_buy
                        result['executed'] = True
                        
                        result['trade_record'] = {
                            'timestamp': timestamp,
                            'symbol': symbol,
                            'action': 'BUY',
                            'shares': shares_to_buy,
                            'price': execution_price,
                            'cost': cost,
                            'commission': cost - (shares_to_buy * execution_price)
                        }
            
            elif action == 2:  # Sell
                current_shares = positions.get(symbol, 0)
                
                if current_shares > 0:
                    # Randomize order size
                    shares_to_sell = min(current_shares, np.random.randint(1, current_shares + 1))
                    revenue = shares_to_sell * execution_price * (1 - self.commission)
                    
                    # Execute sell
                    result['new_cash'] = cash + revenue
                    result['new_positions'][symbol] = current_shares - shares_to_sell
                    
                    if result['new_positions'][symbol] == 0:
                        del result['new_positions'][symbol]
                    
                    result['executed'] = True
                    
                    result['trade_record'] = {
                        'timestamp': timestamp,
                        'symbol': symbol,
                        'action': 'SELL', 
                        'shares': shares_to_sell,
                        'price': execution_price,
                        'revenue': revenue,
                        'commission': (shares_to_sell * execution_price) - revenue
                    }
        
        except Exception as e:
            self.logger.error(f"Trade execution error: {e}")
        
        return result
    
    def run_walk_forward_analysis(self,
                                agent: TradingAgent,
                                symbol: str,
                                start_date: str,
                                end_date: str,
                                window_size: int = 252,  # 1 year
                                step_size: int = 63) -> Dict[str, Any]:  # 3 months
        """
        Run walk-forward analysis for strategy validation
        
        Args:
            agent: Trading agent to test
            symbol: Stock symbol
            start_date: Analysis start date
            end_date: Analysis end date
            window_size: Training window size in days
            step_size: Step size between windows in days
            
        Returns:
            Walk-forward analysis results
        """
        self.logger.info(f"Starting walk-forward analysis for {symbol}")
        
        # Generate date ranges
        all_dates = pd.date_range(start=start_date, end=end_date, freq='D')
        results = []
        
        for i in range(0, len(all_dates) - window_size, step_size):
            train_start = all_dates[i]
            train_end = all_dates[i + window_size]
            test_start = train_end
            test_end = all_dates[min(i + window_size + step_size, len(all_dates) - 1)]
            
            # Skip if test period is too short
            if (test_end - test_start).days < 10:
                continue
            
            self.logger.info(f"Window {len(results) + 1}: {test_start.date()} to {test_end.date()}")
            
            # Run backtest for this window
            try:
                result = self.run_backtest(
                    agent=agent,
                    symbol=symbol,
                    start_date=test_start.strftime('%Y-%m-%d'),
                    end_date=test_end.strftime('%Y-%m-%d')
                )
                
                results.append({
                    'period': f"{test_start.date()} to {test_end.date()}",
                    'result': result,
                    'training_period': f"{train_start.date()} to {train_end.date()}"
                })
                
            except Exception as e:
                self.logger.error(f"Window {len(results) + 1} failed: {e}")
                continue
        
        # Analyze walk-forward results
        analysis = self._analyze_walk_forward_results(results)
        
        self.logger.info(f"Walk-forward analysis completed: {len(results)} windows processed")
        
        return analysis
    
    def _analyze_walk_forward_results(self, results: List[Dict]) -> Dict[str, Any]:
        """Analyze results from walk-forward analysis"""
        if not results:
            return {}
        
        returns = [r['result'].total_return for r in results]
        sharpe_ratios = [r['result'].sharpe_ratio for r in results]
        max_drawdowns = [r['result'].max_drawdown for r in results]
        win_rates = [r['result'].win_rate for r in results]
        
        analysis = {
            'total_windows': len(results),
            'avg_return': np.mean(returns),
            'std_return': np.std(returns),
            'avg_sharpe': np.mean(sharpe_ratios),
            'avg_max_drawdown': np.mean(max_drawdowns),
            'avg_win_rate': np.mean(win_rates),
            'consistency': np.sum(np.array(returns) > 0) / len(returns),
            'best_window': results[np.argmax(returns)],
            'worst_window': results[np.argmin(returns)],
            'return_series': returns,
            'sharpe_series': sharpe_ratios
        }
        
        return analysis
    
    def generate_report(self, result: BacktestResult, save_path: str = None):
        """
        Generate comprehensive backtest report
        
        Args:
            result: Backtest result to analyze
            save_path: Path to save report (optional)
        """
        import matplotlib.pyplot as plt
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Backtest Performance Report', fontsize=16, fontweight='bold')
        
        # 1. Portfolio value over time
        axes[0, 0].plot(result.portfolio_values, linewidth=2)
        axes[0, 0].set_title('Portfolio Value Over Time')
        axes[0, 0].set_xlabel('Trading Days')
        axes[0, 0].set_ylabel('Portfolio Value ($)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Daily returns distribution
        axes[0, 1].hist(result.daily_returns, bins=50, alpha=0.7, edgecolor='black')
        axes[0, 1].set_title('Daily Returns Distribution')
        axes[0, 1].set_xlabel('Daily Return')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Drawdown chart
        cumulative_returns = np.cumprod([1 + r for r in result.daily_returns])
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdown = (cumulative_returns - running_max) / running_max
        
        axes[1, 0].fill_between(range(len(drawdown)), drawdown * 100, 0, alpha=0.7, color='red')
        axes[1, 0].set_title('Portfolio Drawdown')
        axes[1, 0].set_xlabel('Trading Days')
        axes[1, 0].set_ylabel('Drawdown (%)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Performance metrics table
        metrics_data = [
            ['Total Return', f"{result.total_return:.2%}"],
            ['Sharpe Ratio', f"{result.sharpe_ratio:.2f}"],
            ['Max Drawdown', f"{result.max_drawdown:.2%}"],
            ['Win Rate', f"{result.win_rate:.2%}"],
            ['Total Trades', f"{result.total_trades}"],
            ['Avg Trade Return', f"{result.avg_trade_return:.2%}"],
            ['Initial Capital', f"${result.initial_capital:,.2f}"],
            ['Final Capital', f"${result.final_capital:,.2f}"]
        ]
        
        table = axes[1, 1].table(
            cellText=metrics_data,
            colLabels=['Metric', 'Value'],
            cellLoc='center',
            loc='center'
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        axes[1, 1].set_title('Performance Metrics')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Report saved to {save_path}")
        
        plt.show()
        
        return fig
    
    def compare_strategies(self,
                         strategies: Dict[str, TradingAgent],
                         symbol: str,
                         start_date: str,
                         end_date: str) -> Dict[str, BacktestResult]:
        """
        Compare multiple trading strategies
        
        Args:
            strategies: Dictionary of strategy names to agents
            symbol: Stock symbol to test
            start_date: Test start date
            end_date: Test end date
            
        Returns:
            Dictionary of strategy names to backtest results
        """
        self.logger.info(f"Comparing {len(strategies)} strategies on {symbol}")
        
        results = {}
        
        for strategy_name, agent in strategies.items():
            self.logger.info(f"Testing strategy: {strategy_name}")
            
            try:
                result = self.run_backtest(
                    agent=agent,
                    symbol=symbol,
                    start_date=start_date,
                    end_date=end_date
                )
                results[strategy_name] = result
                
            except Exception as e:
                self.logger.error(f"Strategy {strategy_name} failed: {e}")
                continue
        
        # Generate comparison report
        self._generate_comparison_report(results)
        
        return results
    
    def _generate_comparison_report(self, results: Dict[str, BacktestResult]):
        """Generate comparison report for multiple strategies"""
        if not results:
            return
        
        # Create comparison DataFrame
        comparison_data = []
        
        for strategy_name, result in results.items():
            comparison_data.append({
                'Strategy': strategy_name,
                'Total Return': result.total_return,
                'Sharpe Ratio': result.sharpe_ratio,
                'Max Drawdown': result.max_drawdown,
                'Win Rate': result.win_rate,
                'Total Trades': result.total_trades,
                'Final Capital': result.final_capital
            })
        
        df_comparison = pd.DataFrame(comparison_data)
        df_comparison = df_comparison.sort_values('Total Return', ascending=False)
        
        print("\n" + "="*80)
        print("STRATEGY COMPARISON REPORT")
        print("="*80)
        print(df_comparison.to_string(index=False, float_format='{:,.2%}'.format))
        print("="*80)
        
        # Plot comparison
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Total returns comparison
        strategies = list(results.keys())
        returns = [results[s].total_return for s in strategies]
        
        axes[0, 0].bar(strategies, returns, color='skyblue', alpha=0.7)
        axes[0, 0].set_title('Total Returns Comparison')
        axes[0, 0].set_ylabel('Return')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Sharpe ratio comparison
        sharpe_ratios = [results[s].sharpe_ratio for s in strategies]
        axes[0, 1].bar(strategies, sharpe_ratios, color='lightgreen', alpha=0.7)
        axes[0, 1].set_title('Sharpe Ratio Comparison')
        axes[0, 1].set_ylabel('Sharpe Ratio')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Max drawdown comparison
        drawdowns = [results[s].max_drawdown for s in strategies]
        axes[1, 0].bar(strategies, drawdowns, color='lightcoral', alpha=0.7)
        axes[1, 0].set_title('Max Drawdown Comparison')
        axes[1, 0].set_ylabel('Drawdown')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Portfolio value trajectories
        for strategy_name, result in results.items():
            normalized_values = np.array(result.portfolio_values) / result.initial_capital
            axes[1, 1].plot(normalized_values, label=strategy_name, linewidth=2)
        
        axes[1, 1].set_title('Normalized Portfolio Value')
        axes[1, 1].set_xlabel('Trading Days')
        axes[1, 1].set_ylabel('Normalized Value')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()