"""
Reward Calculator - Designs learning signals for the trading agent
"""

import numpy as np
from typing import Dict, List, Any, Optional
from datetime import datetime
import logging

class RewardCalculator:
    """
    Calculates sophisticated rewards for reinforcement learning
    Balances short-term profits with long-term learning objectives
    """
    
    def __init__(self):
        self.reward_components = {
            'profit_loss': 1.0,
            'risk_adjusted_return': 0.5,
            'drawdown_penalty': 0.3,
            'consistency_bonus': 0.2,
            'exploration_bonus': 0.1,
            'knowledge_application': 0.4
        }
        
        self.performance_history = []
        self.recent_actions = []
        
        self.logger = logging.getLogger(__name__)
    
    def calculate_reward(self,
                        action: int,
                        action_result: Dict[str, Any],
                        previous_value: float,
                        current_value: float,
                        portfolio_state: Dict[str, Any],
                        market_state: Dict[str, Any],
                        step: int) -> float:
        """
        Calculate comprehensive reward for trading action
        """
        if previous_value == 0:
            return 0.0
        
        reward = 0.0
        component_details = {}
        
        # 1. Profit/Loss component
        pnl_reward = self._calculate_pnl_reward(previous_value, current_value, portfolio_state)
        reward += pnl_reward * self.reward_components['profit_loss']
        component_details['pnl'] = pnl_reward
        
        # 2. Risk-adjusted return
        risk_reward = self._calculate_risk_reward(portfolio_state, market_state)
        reward += risk_reward * self.reward_components['risk_adjusted_return']
        component_details['risk_adjusted'] = risk_reward
        
        # 3. Drawdown penalty
        drawdown_penalty = self._calculate_drawdown_penalty(portfolio_state)
        reward += drawdown_penalty * self.reward_components['drawdown_penalty']
        component_details['drawdown'] = drawdown_penalty
        
        # 4. Consistency bonus
        consistency_bonus = self._calculate_consistency_bonus(action, action_result, portfolio_state)
        reward += consistency_bonus * self.reward_components['consistency_bonus']
        component_details['consistency'] = consistency_bonus
        
        # 5. Exploration bonus (for learning phase)
        exploration_bonus = self._calculate_exploration_bonus(action, step)
        reward += exploration_bonus * self.reward_components['exploration_bonus']
        component_details['exploration'] = exploration_bonus
        
        # 6. Knowledge application bonus
        knowledge_bonus = self._calculate_knowledge_bonus(action, market_state, portfolio_state)
        reward += knowledge_bonus * self.reward_components['knowledge_application']
        component_details['knowledge'] = knowledge_bonus
        
        # Store reward history
        self.performance_history.append({
            'step': step,
            'total_reward': reward,
            'components': component_details,
            'portfolio_value': current_value,
            'action': action
        })
        
        # Keep only recent history
        if len(self.performance_history) > 1000:
            self.performance_history = self.performance_history[-1000:]
        
        self.logger.debug(f"Step {step}: Reward = {reward:.4f} (Components: {component_details})")
        
        return reward
    
    def _calculate_pnl_reward(self, 
                            previous_value: float, 
                            current_value: float,
                            portfolio_state: Dict[str, Any]) -> float:
        """Calculate reward based on profit/loss"""
        if previous_value == 0:
            return 0.0
        
        raw_return = (current_value - previous_value) / previous_value
        
        # Scale returns for meaningful rewards
        # 1% return = 0.1 reward, 10% return = 1.0 reward, etc.
        scaled_reward = raw_return * 10
        
        # Cap extreme returns to maintain stability
        scaled_reward = np.clip(scaled_reward, -2.0, 2.0)
        
        return scaled_reward
    
    def _calculate_risk_reward(self, 
                             portfolio_state: Dict[str, Any],
                             market_state: Dict[str, Any]) -> float:
        """Calculate risk-adjusted return reward"""
        volatility = self._estimate_portfolio_volatility(portfolio_state, market_state)
        
        if volatility == 0:
            return 0.0
        
        # Sharpe ratio-like measure
        recent_returns = self._get_recent_returns()
        if not recent_returns:
            return 0.0
        
        avg_return = np.mean(recent_returns)
        risk_adjusted_return = avg_return / volatility if volatility > 0 else 0.0
        
        # Scale for reward
        return risk_adjusted_return * 5
    
    def _calculate_drawdown_penalty(self, portfolio_state: Dict[str, Any]) -> float:
        """Penalize large drawdowns"""
        drawdown = portfolio_state.get('drawdown', 0) / 100  # Convert from percentage
        
        if drawdown > 0.05:  # 5% drawdown
            penalty = -drawdown * 10  # Scale penalty
        else:
            penalty = 0.0
        
        return penalty
    
    def _calculate_consistency_bonus(self,
                                   action: int,
                                   action_result: Dict[str, Any],
                                   portfolio_state: Dict[str, Any]) -> float:
        """Reward consistent profitable behavior"""
        win_rate = portfolio_state.get('win_rate', 0) / 100  # Convert from percentage
        
        if win_rate > 0.6:  # 60% win rate
            consistency_bonus = (win_rate - 0.6) * 5  # Bonus for high consistency
        else:
            consistency_bonus = 0.0
        
        # Bonus for successful actions
        if action_result.get('success', False) and len(action_result.get('trades_executed', [])) > 0:
            consistency_bonus += 0.1
        
        return consistency_bonus
    
    def _calculate_exploration_bonus(self, action: int, step: int) -> float:
        """Encourage exploration in early learning phases"""
        if step < 100:  # Early exploration phase
            # Small bonus for trying different actions
            action_counts = {}
            for past_action in self.recent_actions[-50:]:
                action_counts[past_action] = action_counts.get(past_action, 0) + 1
            
            current_count = action_counts.get(action, 0)
            exploration_bonus = max(0, 0.1 - (current_count * 0.02))
            
            # Update recent actions
            self.recent_actions.append(action)
            if len(self.recent_actions) > 100:
                self.recent_actions = self.recent_actions[-100:]
            
            return exploration_bonus
        else:
            return 0.0
    
    def _calculate_knowledge_bonus(self,
                                 action: int,
                                 market_state: Dict[str, Any],
                                 portfolio_state: Dict[str, Any]) -> float:
        """Reward actions that demonstrate learned knowledge"""
        bonus = 0.0
        
        # Check if action aligns with market conditions
        market_volatility = self._get_market_volatility(market_state)
        
        if market_volatility > 0.25 and action == 0:  # Hold during high volatility
            bonus += 0.2
        
        # Check portfolio concentration
        position_count = portfolio_state.get('position_count', 0)
        if position_count > 5 and action == 2:  # Sell when over-diversified
            bonus += 0.1
        
        # Check if following risk management principles
        cash_ratio = portfolio_state.get('cash', 0) / portfolio_state.get('total_value', 1)
        if cash_ratio < 0.1 and action == 0:  # Hold when low on cash
            bonus += 0.1
        
        return bonus
    
    def _estimate_portfolio_volatility(self, 
                                     portfolio_state: Dict[str, Any],
                                     market_state: Dict[str, Any]) -> float:
        """Estimate portfolio volatility based on positions and market conditions"""
        # Simplified volatility estimation
        positions = portfolio_state.get('positions', {})
        
        if not positions:
            return 0.15  # Default market volatility
        
        # Weighted average of position volatilities
        total_value = portfolio_state.get('total_value', 1)
        weighted_vol = 0.0
        
        for symbol, position in positions.items():
            position_value = position.get('current_value', 0)
            weight = position_value / total_value
            
            # Get volatility from market state
            symbol_vol = market_state.get(symbol, {}).get('technicals', {}).get('volatility_20d', 0.15)
            weighted_vol += weight * symbol_vol
        
        return weighted_vol if weighted_vol > 0 else 0.15
    
    def _get_recent_returns(self) -> List[float]:
        """Get recent portfolio returns from performance history"""
        if len(self.performance_history) < 2:
            return []
        
        returns = []
        for i in range(1, min(21, len(self.performance_history))):  # Last 20 steps
            current_val = self.performance_history[-i]['portfolio_value']
            previous_val = self.performance_history[-i-1]['portfolio_value'] if i < len(self.performance_history) else current_val
            
            if previous_val > 0:
                returns.append((current_val - previous_val) / previous_val)
        
        return returns
    
    def _get_market_volatility(self, market_state: Dict[str, Any]) -> float:
        """Get overall market volatility from market state"""
        volatilities = []
        
        for symbol, data in market_state.items():
            if symbol != '_market_summary':
                vol = data.get('technicals', {}).get('volatility_20d', 0.15)
                volatilities.append(vol)
        
        return np.mean(volatilities) if volatilities else 0.15
    
    def get_reward_statistics(self) -> Dict[str, Any]:
        """Get statistics about recent rewards"""
        if not self.performance_history:
            return {}
        
        recent_rewards = [entry['total_reward'] for entry in self.performance_history[-100:]]
        recent_components = [entry['components'] for entry in self.performance_history[-100:]]
        
        # Calculate component averages
        component_avgs = {}
        if recent_components:
            for component in recent_components[0].keys():
                component_avgs[component] = np.mean([comp[component] for comp in recent_components])
        
        return {
            'avg_reward': np.mean(recent_rewards),
            'std_reward': np.std(recent_rewards),
            'min_reward': np.min(recent_rewards),
            'max_reward': np.max(recent_rewards),
            'component_averages': component_avgs,
            'total_episodes': len(self.performance_history)
        }
    
    def adjust_reward_weights(self, learning_progress: float):
        """Adjust reward component weights based on learning progress"""
        # Early learning: emphasize exploration and basic profits
        if learning_progress < 0.3:
            self.reward_components.update({
                'profit_loss': 0.8,
                'exploration_bonus': 0.3,
                'risk_adjusted_return': 0.2,
                'knowledge_application': 0.1
            })
        # Intermediate: balance risk and returns
        elif learning_progress < 0.7:
            self.reward_components.update({
                'profit_loss': 1.0,
                'risk_adjusted_return': 0.6,
                'drawdown_penalty': 0.4,
                'knowledge_application': 0.3
            })
        # Advanced: emphasize risk-adjusted performance
        else:
            self.reward_components.update({
                'profit_loss': 0.8,
                'risk_adjusted_return': 1.0,
                'drawdown_penalty': 0.6,
                'consistency_bonus': 0.4,
                'knowledge_application': 0.5
            })