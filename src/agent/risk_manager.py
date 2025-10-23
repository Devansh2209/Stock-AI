"""
Risk Manager - Manages portfolio risk and position sizing
"""

import numpy as np
from typing import Dict, List, Tuple, Any
import logging
from ...knowledge.risk_principles import RiskPrinciples

class RiskManager:
    """
    Manages risk across the portfolio using knowledge-based rules
    Adapts risk based on experience level and market conditions
    """
    
    def __init__(self, initial_capital: float = 10000.0):
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.risk_knowledge = RiskPrinciples()
        
        # Risk state
        self.portfolio = {}
        self.open_positions = {}
        self.daily_pnl = 0.0
        self.total_pnl = 0.0
        self.max_drawdown = 0.0
        self.current_drawdown = 0.0
        self.peak_portfolio_value = initial_capital
        
        # Risk limits
        self.max_position_size = 0.1  # 10% for beginners
        self.max_sector_exposure = 0.25
        self.max_daily_loss = 0.03  # 3% max daily loss
        self.max_total_drawdown = 0.15  # 15% max total drawdown
        
        # Performance tracking
        self.consecutive_losses = 0
        self.win_streak = 0
        self.volatility_adjustment = 1.0
        
        self.logger = logging.getLogger(__name__)
    
    def calculate_position_size(self,
                              symbol: str,
                              entry_price: float,
                              stop_loss: float,
                              portfolio_value: float,
                              experience_level: float,
                              market_volatility: float = 0.15) -> Tuple[int, Dict[str, Any]]:
        """
        Calculate appropriate position size with risk management
        """
        # Adjust risk based on experience and market conditions
        adjusted_risk_tolerance = self._adjust_risk_tolerance(
            experience_level, market_volatility
        )
        
        # Calculate position size using knowledge
        shares, details = self.risk_knowledge.calculate_position_size(
            portfolio_value=portfolio_value,
            entry_price=entry_price,
            stop_loss_price=stop_loss,
            risk_per_trade=adjusted_risk_tolerance,
            experience_level=experience_level
        )
        
        # Apply additional constraints
        shares = self._apply_portfolio_constraints(
            symbol, shares, entry_price, portfolio_value, experience_level
        )
        
        details['adjusted_risk_tolerance'] = adjusted_risk_tolerance
        details['final_shares'] = shares
        
        return shares, details
    
    def _adjust_risk_tolerance(self, experience_level: float, market_volatility: float) -> float:
        """Adjust risk tolerance based on conditions"""
        base_risk = 0.02  # 2% base risk
        
        # Experience adjustment
        if experience_level > 0.7:
            base_risk = 0.05  # 5% for experts
        elif experience_level > 0.4:
            base_risk = 0.03  # 3% for intermediate
        
        # Volatility adjustment
        volatility_multiplier = 1.0
        if market_volatility > 0.25:
            volatility_multiplier = 0.5  # Reduce risk in high volatility
        elif market_volatility < 0.1:
            volatility_multiplier = 1.25  # Increase risk in low volatility
        
        # Drawdown adjustment
        drawdown_multiplier = 1.0
        if self.current_drawdown > 0.1:
            drawdown_multiplier = 0.5  # Further reduce after larger drawdown
        elif self.current_drawdown > 0.05:
            drawdown_multiplier = 0.7  # Reduce risk after drawdown
        
        # Streak adjustment
        streak_multiplier = 1.0
        if self.consecutive_losses >= 3:
            streak_multiplier = 0.6  # Reduce risk after consecutive losses
        elif self.win_streak >= 3:
            streak_multiplier = 1.1  # Slightly increase during win streaks
        
        adjusted_risk = base_risk * volatility_multiplier * drawdown_multiplier * streak_multiplier
        
        # Ensure within reasonable bounds
        return max(0.005, min(0.08, adjusted_risk))
    
    def _apply_portfolio_constraints(self,
                                   symbol: str,
                                   proposed_shares: int,
                                   entry_price: float,
                                   portfolio_value: float,
                                   experience_level: float) -> int:
        """Apply portfolio-level constraints to position size"""
        if proposed_shares <= 0:
            return 0

        position_value = proposed_shares * entry_price
        # avoid division by zero
        if portfolio_value <= 0:
            return 0
        position_percentage = position_value / portfolio_value
        
        # Maximum position size constraint
        max_position_size = self._get_max_position_size(experience_level)
        if position_percentage > max_position_size:
            max_shares = int((portfolio_value * max_position_size) / entry_price)
            max_shares = max(0, max_shares)
            self.logger.info(f"Reducing position from {proposed_shares} to {max_shares} due to size constraint")
            return max_shares
        
        # Sector exposure constraint
        sector = self._get_stock_sector(symbol)
        current_sector_exposure = self._calculate_sector_exposure(sector, portfolio_value)
        max_sector_exposure = self._get_max_sector_exposure(experience_level)
        
        if current_sector_exposure + position_percentage > max_sector_exposure:
            available_sector_capacity = max(0.0, max_sector_exposure - current_sector_exposure)
            max_shares = int((portfolio_value * available_sector_capacity) / entry_price)
            max_shares = max(0, max_shares)
            self.logger.info(f"Reducing position due to sector exposure constraint (sector={sector})")
            return min(proposed_shares, max_shares)
        
        return proposed_shares
    
    def _get_max_position_size(self, experience_level: float) -> float:
        """Get maximum position size based on experience"""
        if experience_level > 0.8:
            return 0.25  # 25% for experts
        elif experience_level > 0.6:
            return 0.20  # 20% for advanced
        elif experience_level > 0.4:
            return 0.15  # 15% for intermediate
        elif experience_level > 0.2:
            return 0.12  # 12% for novices
        else:
            return 0.10  # 10% for beginners
    
    def _get_max_sector_exposure(self, experience_level: float) -> float:
        """Get maximum sector exposure based on experience"""
        if experience_level > 0.8:
            return 0.60  # 60% for experts
        elif experience_level > 0.6:
            return 0.50  # 50% for advanced
        elif experience_level > 0.4:
            return 0.40  # 40% for intermediate
        elif experience_level > 0.2:
            return 0.30  # 30% for novices
        else:
            return 0.25  # 25% for beginners
    
    def _get_stock_sector(self, symbol: str) -> str:
        """Get sector for a stock symbol (simplified)"""
        # This would typically come from a database or API
        sector_map = {
            'AAPL': 'technology', 'MSFT': 'technology', 'GOOGL': 'technology',
            'JPM': 'financial', 'GS': 'financial', 'BAC': 'financial',
            'JNJ': 'healthcare', 'PFE': 'healthcare', 'UNH': 'healthcare',
            'XOM': 'energy', 'CVX': 'energy', 'COP': 'energy'
        }
        return sector_map.get(symbol, 'unknown')
    
    def _calculate_sector_exposure(self, sector: str, portfolio_value: float) -> float:
        """Calculate current exposure to a sector"""
        if portfolio_value == 0:
            return 0.0
        
        sector_value = 0.0
        for symbol, position in self.open_positions.items():
            if self._get_stock_sector(symbol) == sector:
                sector_value += position.get('current_value', 0.0)
        
        return sector_value / portfolio_value
    
    def update_portfolio_state(self, 
                             portfolio_value: float,
                             open_positions: Dict[str, Any],
                             daily_pnl: float):
        """Update portfolio state and risk metrics"""
        self.current_capital = portfolio_value
        self.open_positions = open_positions
        self.daily_pnl = daily_pnl
        self.total_pnl += daily_pnl
        
        # Update drawdown calculations
        if portfolio_value > self.peak_portfolio_value:
            self.peak_portfolio_value = portfolio_value
            self.current_drawdown = 0.0
        else:
            if self.peak_portfolio_value > 0:
                self.current_drawdown = (self.peak_portfolio_value - portfolio_value) / self.peak_portfolio_value
                self.max_drawdown = max(self.max_drawdown, self.current_drawdown)
            else:
                self.current_drawdown = 0.0
        
        # Update streak counters
        if daily_pnl > 0:
            self.win_streak += 1
            self.consecutive_losses = 0
        elif daily_pnl < 0:
            self.consecutive_losses += 1
            self.win_streak = 0
    
    def should_reduce_risk(self) -> bool:
        """Check if risk should be reduced based on current conditions"""
        conditions = [
            self.current_drawdown > 0.08,  # 8% drawdown
            self.consecutive_losses >= 5,   # 5 consecutive losses
            (self.current_capital > 0 and self.daily_pnl / self.current_capital) < -0.05,  # 5% daily loss relative
        ]
        
        return any(conditions)
    
    def get_risk_assessment(self, experience_level: float) -> Dict[str, Any]:
        """Get comprehensive risk assessment"""
        return self.risk_knowledge.get_risk_advice(
            portfolio_state={
                'current_drawdown': self.current_drawdown,
                'concentration': self._calculate_portfolio_concentration(),
                'leverage': 1.0  # Assuming no leverage for now
            },
            market_conditions={
                'volatility': 0.15  # Would come from market data
            },
            experience_level=experience_level
        )
    
    def _calculate_portfolio_concentration(self) -> float:
        """Calculate portfolio concentration (Herfindahl index)"""
        if not self.open_positions or self.current_capital == 0:
            return 0.0
        
        concentrations = []
        for position in self.open_positions.values():
            weight = position.get('current_value', 0.0) / self.current_capital
            concentrations.append(weight ** 2)
        
        return float(sum(concentrations))
    
    def get_trade_risk_assessment(self,
                                symbol: str,
                                entry_price: float,
                                stop_loss: float,
                                target_price: float,
                                experience_level: float) -> Dict[str, Any]:
        """Assess risk for a specific trade"""
        # Basic risk metrics
        risk_per_share = max(0.0, entry_price - stop_loss)
        potential_reward_per_share = max(0.0, target_price - entry_price)
        if entry_price <= 0:
            rr_ratio = 0.0
        else:
            rr_ratio = (potential_reward_per_share / risk_per_share) if risk_per_share > 0 else float('inf')
        
        # Position sizing suggestion
        portfolio_value = max(self.current_capital, self.initial_capital)
        suggested_shares, sizing_details = self.calculate_position_size(
            symbol=symbol,
            entry_price=entry_price,
            stop_loss=stop_loss,
            portfolio_value=portfolio_value,
            experience_level=experience_level,
            market_volatility=0.15
        )
        
        # Quick heuristics for probability of success (very simplified)
        sector = self._get_stock_sector(symbol)
        quality = 'average'  # placeholder - ideally from fundamentals
        prob_success = 0.5
        if quality == 'good':
            prob_success += 0.1
        if sector == 'technology' and experience_level > 0.6:
            prob_success += 0.05
        prob_success = min(0.95, max(0.05, prob_success))
        
        expected_value = self._expected_value_per_share(prob_success, potential_reward_per_share, risk_per_share)
        
        assessment = {
            'symbol': symbol,
            'entry_price': entry_price,
            'stop_loss': stop_loss,
            'target_price': target_price,
            'risk_per_share': risk_per_share,
            'potential_reward_per_share': potential_reward_per_share,
            'reward_risk_ratio': rr_ratio,
            'suggested_shares': suggested_shares,
            'sizing_details': sizing_details,
            'probability_of_success': prob_success,
            'expected_value_per_share': expected_value,
            'notes': self.risk_knowledge.get_trade_notes(symbol) if hasattr(self.risk_knowledge, 'get_trade_notes') else {}
        }
        
        return assessment
    
    def _expected_value_per_share(self, prob_success: float, reward: float, risk: float) -> float:
        """EV = p * reward - (1-p) * risk"""
        return prob_success * reward - (1.0 - prob_success) * risk
