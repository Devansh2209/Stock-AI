"""
Performance Analyzer - Comprehensive trading performance analysis
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass
import logging
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

@dataclass
class TradingMetrics:
    """Comprehensive trading performance metrics"""
    # Returns
    total_return: float
    annual_return: float
    daily_return_mean: float
    daily_return_std: float
    
    # Risk-adjusted returns
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    
    # Risk metrics
    max_drawdown: float
    volatility: float
    downside_volatility: float
    var_95: float  # Value at Risk 95%
    cvar_95: float  # Conditional VaR 95%
    
    # Trade statistics
    total_trades: int
    profitable_trades: int
    win_rate: float
    avg_trade_return: float
    avg_winning_trade: float
    avg_losing_trade: float
    profit_factor: float
    
    # Consistency
    best_day: float
    worst_day: float
    positive_days: float
    negative_days: float
    
    # Advanced metrics
    alpha: float  # Excess return over benchmark
    beta: float   # Market correlation
    information_ratio: float
    treynor_ratio: float

class PerformanceAnalyzer:
    """
    Comprehensive performance analysis for trading strategies
    Calculates risk-adjusted returns and advanced performance metrics
    """
    
    def __init__(self, trading_days_per_year: int = 252):
        self.trading_days_per_year = trading_days_per_year
        self.logger = logging.getLogger(__name__)
    
    def calculate_metrics(self,
                        initial_capital: float,
                        final_capital: float,
                        daily_returns: List[float],
                        trade_history: List[Dict[str, Any]],
                        risk_free_rate: float = 0.02,
                        benchmark_returns: List[float] = None) -> TradingMetrics:
        """
        Calculate comprehensive trading performance metrics
        
        Args:
            initial_capital: Starting portfolio value
            final_capital: Ending portfolio value  
            daily_returns: List of daily returns
            trade_history: List of trade records
            risk_free_rate: Annual risk-free rate
            benchmark_returns: Benchmark returns for comparison
            
        Returns:
            TradingMetrics object with all calculated metrics
        """
        if not daily_returns:
            return self._create_empty_metrics()
        
        returns_array = np.array(daily_returns)
        
        # Basic return calculations
        total_return = (final_capital - initial_capital) / initial_capital
        annual_return = self._annualize_return(total_return, len(daily_returns))
        
        # Risk metrics
        volatility = np.std(returns_array) * np.sqrt(self.trading_days_per_year)
        max_drawdown = self._calculate_max_drawdown(returns_array)
        
        # Risk-adjusted returns
        sharpe_ratio = self._calculate_sharpe_ratio(returns_array, risk_free_rate)
        sortino_ratio = self._calculate_sortino_ratio(returns_array, risk_free_rate)
        calmar_ratio = annual_return / max_drawdown if max_drawdown > 0 else 0
        
        # Trade statistics
        trade_metrics = self._analyze_trades(trade_history)
        
        # Advanced metrics
        alpha, beta = self._calculate_alpha_beta(returns_array, benchmark_returns, risk_free_rate)
        information_ratio = self._calculate_information_ratio(returns_array, benchmark_returns)
        treynor_ratio = annual_return / beta if beta != 0 else 0
        
        # Risk measures
        var_95, cvar_95 = self._calculate_var_cvar(returns_array)
        
        return TradingMetrics(
            total_return=total_return,
            annual_return=annual_return,
            daily_return_mean=np.mean(returns_array),
            daily_return_std=np.std(returns_array),
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            calmar_ratio=calmar_ratio,
            max_drawdown=max_drawdown,
            volatility=volatility,
            downside_volatility=self._calculate_downside_volatility(returns_array),
            var_95=var_95,
            cvar_95=cvar_95,
            total_trades=trade_metrics['total_trades'],
            profitable_trades=trade_metrics['profitable_trades'],
            win_rate=trade_metrics['win_rate'],
            avg_trade_return=trade_metrics['avg_trade_return'],
            avg_winning_trade=trade_metrics['avg_winning_trade'],
            avg_losing_trade=trade_metrics['avg_losing_trade'],
            profit_factor=trade_metrics['profit_factor'],
            best_day=np.max(returns_array),
            worst_day=np.min(returns_array),
            positive_days=np.sum(returns_array > 0) / len(returns_array),
            negative_days=np.sum(returns_array < 0) / len(returns_array),
            alpha=alpha,
            beta=beta,
            information_ratio=information_ratio,
            treynor_ratio=treynor_ratio
        )
    
    def _create_empty_metrics(self) -> TradingMetrics:
        """Create empty metrics object for edge cases"""
        return TradingMetrics(
            total_return=0.0, annual_return=0.0, daily_return_mean=0.0, daily_return_std=0.0,
            sharpe_ratio=0.0, sortino_ratio=0.0, calmar_ratio=0.0, max_drawdown=0.0,
            volatility=0.0, downside_volatility=0.0, var_95=0.0, cvar_95=0.0,
            total_trades=0, profitable_trades=0, win_rate=0.0, avg_trade_return=0.0,
            avg_winning_trade=0.0, avg_losing_trade=0.0, profit_factor=0.0,
            best_day=0.0, worst_day=0.0, positive_days=0.0, negative_days=0.0,
            alpha=0.0, beta=0.0, information_ratio=0.0, treynor_ratio=0.0
        )
    
    def _annualize_return(self, total_return: float, periods: int) -> float:
        """Annualize return based on number of periods"""
        if periods == 0:
            return 0.0
        return (1 + total_return) ** (self.trading_days_per_year / periods) - 1
    
    def _calculate_max_drawdown(self, returns: np.ndarray) -> float:
        """Calculate maximum drawdown from returns"""
        cumulative_returns = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdowns = (cumulative_returns - running_max) / running_max
        return np.min(drawdowns)
    
    def _calculate_sharpe_ratio(self, returns: np.ndarray, risk_free_rate: float) -> float:
        """Calculate Sharpe ratio"""
        excess_returns = returns - (risk_free_rate / self.trading_days_per_year)
        if np.std(excess_returns) == 0:
            return 0.0
        return np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(self.trading_days_per_year)
    
    def _calculate_sortino_ratio(self, returns: np.ndarray, risk_free_rate: float) -> float:
        """Calculate Sortino ratio (downside risk only)"""
        excess_returns = returns - (risk_free_rate / self.trading_days_per_year)
        downside_returns = excess_returns[excess_returns < 0]
        
        if len(downside_returns) == 0 or np.std(downside_returns) == 0:
            return 0.0
        
        return np.mean(excess_returns) / np.std(downside_returns) * np.sqrt(self.trading_days_per_year)
    
    def _calculate_downside_volatility(self, returns: np.ndarray) -> float:
        """Calculate downside volatility"""
        downside_returns = returns[returns < 0]
        if len(downside_returns) == 0:
            return 0.0
        return np.std(downside_returns) * np.sqrt(self.trading_days_per_year)
    
    def _calculate_var_cvar(self, returns: np.ndarray, confidence: float = 0.95) -> Tuple[float, float]:
        """Calculate Value at Risk and Conditional VaR"""
        if len(returns) == 0:
            return 0.0, 0.0
        
        var = np.percentile(returns, (1 - confidence) * 100)
        cvar = returns[returns <= var].mean()
        
        return var, cvar
    
    def _analyze_trades(self, trade_history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze trade history for performance metrics"""
        if not trade_history:
            return {
                'total_trades': 0,
                'profitable_trades': 0,
                'win_rate': 0.0,
                'avg_trade_return': 0.0,
                'avg_winning_trade': 0.0,
                'avg_losing_trade': 0.0,
                'profit_factor': 0.0
            }
        
        # Extract trade P&L (simplified - would need actual trade P&L calculation)
        # For now, use a placeholder implementation
        trade_returns = []
        profitable_trades = 0
        
        for trade in trade_history:
            # This is a simplified P&L calculation
            # In practice, you'd track entry/exit prices and calculate actual returns
            if 'pnl' in trade:
                trade_return = trade['pnl'] / (trade.get('cost', 1) or 1)
                trade_returns.append(trade_return)
                if trade_return > 0:
                    profitable_trades += 1
            else:
                # Estimate based on action type
                if trade['action'] == 'BUY':
                    trade_returns.append(0.01)  # Placeholder
                else:
                    trade_returns.append(0.02)  # Placeholder
        
        if not trade_returns:
            return {
                'total_trades': len(trade_history),
                'profitable_trades': 0,
                'win_rate': 0.0,
                'avg_trade_return': 0.0,
                'avg_winning_trade': 0.0,
                'avg_losing_trade': 0.0,
                'profit_factor': 0.0
            }
        
        trade_returns = np.array(trade_returns)
        winning_trades = trade_returns[trade_returns > 0]
        losing_trades = trade_returns[trade_returns <= 0]
        
        total_profit = np.sum(winning_trades) if len(winning_trades) > 0 else 0
        total_loss = abs(np.sum(losing_trades)) if len(losing_trades) > 0 else 0
        
        profit_factor = total_profit / total_loss if total_loss > 0 else float('inf')
        
        return {
            'total_trades': len(trade_history),
            'profitable_trades': profitable_trades,
            'win_rate': profitable_trades / len(trade_history),
            'avg_trade_return': np.mean(trade_returns),
            'avg_winning_trade': np.mean(winning_trades) if len(winning_trades) > 0 else 0,
            'avg_losing_trade': np.mean(losing_trades) if len(losing_trades) > 0 else 0,
            'profit_factor': profit_factor
        }
    
    def _calculate_alpha_beta(self, 
                            returns: np.ndarray, 
                            benchmark_returns: List[float],
                            risk_free_rate: float) -> Tuple[float, float]:
        """Calculate alpha and beta relative to benchmark"""
        if benchmark_returns is None or len(benchmark_returns) != len(returns):
            return 0.0, 1.0
        
        benchmark_array = np.array(benchmark_returns)
        
        # Calculate excess returns
        excess_returns = returns - (risk_free_rate / self.trading_days_per_year)
        excess_benchmark = benchmark_array - (risk_free_rate / self.trading_days_per_year)
        
        # Calculate beta (covariance / variance)
        if np.var(excess_benchmark) == 0:
            beta = 1.0
        else:
            beta = np.cov(excess_returns, excess_benchmark)[0, 1] / np.var(excess_benchmark)
        
        # Calculate alpha
        alpha = np.mean(excess_returns) - beta * np.mean(excess_benchmark)
        alpha_annualized = alpha * self.trading_days_per_year
        
        return alpha_annualized, beta
    
    def _calculate_information_ratio(self, 
                                   returns: np.ndarray, 
                                   benchmark_returns: List[float]) -> float:
        """Calculate information ratio"""
        if benchmark_returns is None or len(benchmark_returns) != len(returns):
            return 0.0
        
        active_returns = returns - np.array(benchmark_returns)
        if np.std(active_returns) == 0:
            return 0.0
        
        return np.mean(active_returns) / np.std(active_returns) * np.sqrt(self.trading_days_per_year)
    
    def generate_performance_report(self, metrics: TradingMetrics) -> Dict[str, Any]:
        """Generate comprehensive performance report"""
        return {
            'summary': {
                'total_return': f"{metrics.total_return:.2%}",
                'annual_return': f"{metrics.annual_return:.2%}",
                'sharpe_ratio': f"{metrics.sharpe_ratio:.2f}",
                'max_drawdown': f"{metrics.max_drawdown:.2%}",
                'win_rate': f"{metrics.win_rate:.2%}"
            },
            'risk_metrics': {
                'volatility': f"{metrics.volatility:.2%}",
                'var_95': f"{metrics.var_95:.2%}",
                'cvar_95': f"{metrics.cvar_95:.2%}",
                'sortino_ratio': f"{metrics.sortino_ratio:.2f}",
                'calmar_ratio': f"{metrics.calmar_ratio:.2f}"
            },
            'trade_analysis': {
                'total_trades': metrics.total_trades,
                'profitable_trades': metrics.profitable_trades,
                'profit_factor': f"{metrics.profit_factor:.2f}",
                'avg_trade_return': f"{metrics.avg_trade_return:.2%}",
                'avg_winning_trade': f"{metrics.avg_winning_trade:.2%}",
                'avg_losing_trade': f"{metrics.avg_losing_trade:.2%}"
            },
            'advanced_metrics': {
                'alpha': f"{metrics.alpha:.2%}",
                'beta': f"{metrics.beta:.2f}",
                'information_ratio': f"{metrics.information_ratio:.2f}",
                'treynor_ratio': f"{metrics.treynor_ratio:.2f}"
            }
        }
    
    def plot_performance_analysis(self, 
                                daily_returns: List[float],
                                portfolio_values: List[float],
                                save_path: str = None):
        """Create comprehensive performance analysis plots"""
        if not daily_returns or not portfolio_values:
            self.logger.warning("No data available for performance analysis")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Comprehensive Performance Analysis', fontsize=16, fontweight='bold')
        
        returns_array = np.array(daily_returns)
        portfolio_array = np.array(portfolio_values)
        
        # 1. Cumulative returns
        cumulative_returns = np.cumprod(1 + returns_array) - 1
        axes[0, 0].plot(cumulative_returns, linewidth=2)
        axes[0, 0].set_title('Cumulative Returns')
        axes[0, 0].set_ylabel('Cumulative Return')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Portfolio value
        axes[0, 1].plot(portfolio_array, linewidth=2)
        axes[0, 1].set_title('Portfolio Value')
        axes[0, 1].set_ylabel('Portfolio Value ($)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Returns distribution
        axes[0, 2].hist(returns_array, bins=50, alpha=0.7, edgecolor='black')
        axes[0, 2].set_title('Returns Distribution')
        axes[0, 2].set_xlabel('Daily Return')
        axes[0, 2].set_ylabel('Frequency')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Drawdown
        running_max = np.maximum.accumulate(portfolio_array)
        drawdown = (portfolio_array - running_max) / running_max
        axes[1, 0].fill_between(range(len(drawdown)), drawdown * 100, 0, alpha=0.7, color='red')
        axes[1, 0].set_title('Portfolio Drawdown')
        axes[1, 0].set_xlabel('Trading Days')
        axes[1, 0].set_ylabel('Drawdown (%)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Rolling volatility (21-day)
        rolling_vol = pd.Series(returns_array).rolling(21).std() * np.sqrt(252)
        axes[1, 1].plot(rolling_vol, linewidth=2)
        axes[1, 1].set_title('Rolling Annualized Volatility (21-day)')
        axes[1, 1].set_ylabel('Volatility')
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. QQ plot for normality test
        stats.probplot(returns_array, dist="norm", plot=axes[1, 2])
        axes[1, 2].set_title('Q-Q Plot (Normality Test)')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Performance analysis saved to {save_path}")
        
        plt.show()
        
        return fig