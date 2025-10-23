"""
Risk Management Principles - Money management and risk control for the AI investor
"""

from typing import Dict, List, Any, Tuple
import numpy as np
from enum import Enum

class RiskLevel(Enum):
    VERY_LOW = "very_low"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"

class RiskPrinciples:
    """
    Teaches the AI risk management and money management principles
    """
    
    def __init__(self):
        self.position_sizing_rules = self._initialize_position_sizing()
        self.stop_loss_strategies = self._initialize_stop_loss_strategies()
        self.portfolio_risk_rules = self._initialize_portfolio_risk_rules()
        self.risk_assessment_framework = self._initialize_risk_assessment()
        
    def _initialize_position_sizing(self) -> Dict[str, Any]:
        """Position sizing rules based on experience and risk tolerance"""
        return {
            "beginner_rules": {
                "max_portfolio_risk": 0.02,  # 2% max risk per trade
                "max_position_size": 0.10,   # 10% of portfolio per stock
                "max_sector_exposure": 0.25,  # 25% max per sector
                "diversification_min": 5,     # Minimum 5 different stocks
                "confidence_required": 0.0
            },
            "intermediate_rules": {
                "max_portfolio_risk": 0.03,  # 3% max risk per trade
                "max_position_size": 0.15,   # 15% of portfolio per stock
                "max_sector_exposure": 0.35,  # 35% max per sector
                "concentration_opportunity": 0.25,  # Can concentrate up to 25% on high-conviction ideas
                "confidence_required": 0.4
            },
            "advanced_rules": {
                "max_portfolio_risk": 0.05,  # 5% max risk per trade
                "max_position_size": 0.20,   # 20% of portfolio per stock
                "max_sector_exposure": 0.50,  # 50% max per sector
                "concentration_opportunity": 0.35,  # Can concentrate up to 35% on high-conviction ideas
                "hedging_allowed": True,     # Can use options for hedging
                "confidence_required": 0.7
            },
            "expert_rules": {
                "max_portfolio_risk": 0.08,  # 8% max risk per trade (for experts only)
                "max_position_size": 0.25,   # 25% of portfolio per stock
                "max_sector_exposure": 0.60,  # 60% max per sector
                "concentration_opportunity": 0.50,  # Can concentrate up to 50% on high-conviction ideas
                "hedging_allowed": True,
                "leverage_allowed": True,    # Can use margin (with caution)
                "confidence_required": 0.9
            }
        }
    
    def _initialize_stop_loss_strategies(self) -> Dict[str, Any]:
        """Various stop-loss strategies for different market conditions"""
        return {
            "fixed_percentage": {
                "description": "Fixed percentage stop loss",
                "calculation": "Entry price * (1 - stop_loss_percentage)",
                "beginner_percentage": 0.08,   # 8% stop for beginners
                "intermediate_percentage": 0.06,  # 6% stop for intermediate
                "advanced_percentage": 0.04,   # 4% stop for advanced
                "advantages": ["simple", "easy_to_implement"],
                "disadvantages": ["doesn't_account_for_volatility"],
                "confidence_required": 0.0
            },
            "atr_based": {
                "description": "Stop based on Average True Range (volatility)",
                "calculation": "Entry price - (ATR * multiplier)",
                "typical_multiplier": 2.0,
                "advantages": ["adapts_to_volatility", "more_scientific"],
                "disadvantages": ["requires_ATR_calculation", "more_complex"],
                "confidence_required": 0.3
            },
            "support_based": {
                "description": "Stop below technical support levels",
                "calculation": "Recent support level - buffer",
                "buffer_percentage": 0.02,  # 2% buffer below support
                "advantages": ["technically_sound", "respects_market_structure"],
                "disadvantages": ["requires_technical_analysis", "subjective"],
                "confidence_required": 0.5
            },
            "trailing_stop": {
                "description": "Stop moves up as price increases",
                "types": {
                    "percentage": "Fixed percentage below highest price",
                    "atr": "ATR-based below highest price", 
                    "parabolic": "Accelerating stop for strong trends"
                },
                "advantages": ["locks_in_profits", "lets_winners_run"],
                "disadvantages": ["can_be_stopped_out_prematurely"],
                "confidence_required": 0.6
            },
            "time_based": {
                "description": "Exit if trade doesn't work within expected time",
                "typical_periods": {
                    "swing_trading": "5-20 days",
                    "position_trading": "1-6 months"
                },
                "advantages": ["prevents_dead_capital", "time_discipline"],
                "disadvantages": ["may_exit_before_trade_works"],
                "confidence_required": 0.7
            }
        }
    
    def _initialize_portfolio_risk_rules(self) -> Dict[str, Any]:
        """Portfolio-level risk management rules"""
        return {
            "correlation_management": {
                "description": "Manage correlation between positions",
                "max_correlation": 0.7,  # Don't add positions with >70% correlation
                "diversification_benefits": "Uncorrelated assets reduce portfolio volatility",
                "confidence_required": 0.4
            },
            "drawdown_control": {
                "description": "Rules to control portfolio drawdowns",
                "max_daily_drawdown": 0.03,  # 3% max daily loss
                "max_weekly_drawdown": 0.08,  # 8% max weekly loss
                "max_total_drawdown": 0.15,   # 15% max total drawdown
                "response_to_drawdown": "Reduce position sizes after significant drawdown",
                "confidence_required": 0.5
            },
            "market_regime_adaptation": {
                "description": "Adjust risk based on market conditions",
                "high_volatility_periods": "Reduce position sizes by 50%",
                "low_volatility_periods": "Can increase position sizes by 25%",
                "trending_markets": "Favor trend-following strategies",
                "ranging_markets": "Favor mean-reversion strategies",
                "confidence_required": 0.6
            },
            "liquidity_considerations": {
                "description": "Consider trading liquidity in position sizing",
                "min_daily_volume": 1000000,  # 1M shares minimum
                "max_daily_volume_usage": 0.10,  # Don't trade more than 10% of average daily volume
                "slippage_estimation": "Factor in expected slippage for large positions",
                "confidence_required": 0.7
            }
        }
    
    def _initialize_risk_assessment(self) -> Dict[str, Any]:
        """Framework for assessing risk of individual trades and overall portfolio"""
        return {
            "risk_factors": {
                "market_risk": {
                    "description": "Overall market direction risk",
                    "indicators": ["market_trend", "volatility_index", "economic_indicators"],
                    "weight": 0.3
                },
                "company_specific_risk": {
                    "description": "Risks specific to the company",
                    "indicators": ["earnings_volatility", "debt_levels", "competitive_position"],
                    "weight": 0.25
                },
                "sector_risk": {
                    "description": "Risks affecting the entire sector",
                    "indicators": ["sector_rotation", "regulatory_environment", "technological_disruption"],
                    "weight": 0.2
                },
                "liquidity_risk": {
                    "description": "Risk of not being able to exit position easily",
                    "indicators": ["average_volume", "bid_ask_spread", "market_cap"],
                    "weight": 0.15
                },
                "position_size_risk": {
                    "description": "Risk from size of position relative to portfolio",
                    "indicators": ["position_size_percentage", "portfolio_concentration"],
                    "weight": 0.1
                }
            },
            "risk_scoring": {
                "low_risk": "Score 0-2.9 - Suitable for large positions",
                "medium_risk": "Score 3-5.9 - Normal position sizing",
                "high_risk": "Score 6-7.9 - Reduced position sizing", 
                "very_high_risk": "Score 8-10 - Avoid or very small positions"
            }
        }
    
    def calculate_position_size(self, 
                              portfolio_value: float,
                              entry_price: float,
                              stop_loss_price: float,
                              risk_per_trade: float,
                              experience_level: float) -> Tuple[int, Dict[str, Any]]:
        """
        Calculate appropriate position size based on risk parameters
        Returns: (shares_to_buy, calculation_details)
        """
        # Get appropriate risk rules for experience level
        rules = self._get_rules_for_experience(experience_level)
        max_risk_per_trade = rules.get("max_portfolio_risk", 0.02)
        
        # Use the smaller of desired risk and max allowed risk
        actual_risk_per_trade = min(risk_per_trade, max_risk_per_trade)
        
        # Calculate risk per share
        risk_per_share = entry_price - stop_loss_price
        if risk_per_share <= 0:
            return 0, {"error": "Stop loss must be below entry price"}
        
        # Calculate position size
        total_risk_amount = portfolio_value * actual_risk_per_trade
        shares = int(total_risk_amount / risk_per_share)
        
        # Calculate position value
        position_value = shares * entry_price
        position_percentage = position_value / portfolio_value
        
        # Check against maximum position size
        max_position_size = rules.get("max_position_size", 0.1)
        if position_percentage > max_position_size:
            # Recalculate based on maximum position size
            max_position_value = portfolio_value * max_position_size
            shares = int(max_position_value / entry_price)
            position_value = shares * entry_price
            position_percentage = position_value / portfolio_value
        
        calculation_details = {
            "shares": shares,
            "position_value": position_value,
            "position_percentage": position_percentage,
            "risk_per_trade": actual_risk_per_trade,
            "risk_amount": total_risk_amount,
            "risk_per_share": risk_per_share,
            "risk_reward_ratio": self._calculate_risk_reward_ratio(
                entry_price, stop_loss_price, self._estimate_target_price(entry_price)
            )
        }
        
        return shares, calculation_details
    
    def _get_rules_for_experience(self, experience_level: float) -> Dict[str, Any]:
        """Get appropriate risk rules for current experience level"""
        if experience_level >= 0.9:
            return self.position_sizing_rules["expert_rules"]
        elif experience_level >= 0.7:
            return self.position_sizing_rules["advanced_rules"]
        elif experience_level >= 0.4:
            return self.position_sizing_rules["intermediate_rules"]
        else:
            return self.position_sizing_rules["beginner_rules"]
    
    def _calculate_risk_reward_ratio(self, entry: float, stop_loss: float, target: float) -> float:
        """Calculate risk/reward ratio for a trade"""
        risk = entry - stop_loss
        reward = target - entry
        if risk > 0:
            return reward / risk
        return 0.0
    
    def _estimate_target_price(self, entry_price: float) -> float:
        """Simple target price estimation (can be enhanced with technical analysis)"""
        # For simplicity, use 2:1 reward:risk ratio
        return entry_price * 1.16  # 8% stop loss would give 16% target for 2:1 ratio
    
    def assess_trade_risk(self, 
                         trade_data: Dict[str, Any],
                         market_conditions: Dict[str, float],
                         experience_level: float) -> Dict[str, Any]:
        """
        Comprehensive risk assessment for a potential trade
        """
        risk_score = 0
        max_score = 10
        risk_factors = {}
        
        # Market Risk (30%)
        market_volatility = market_conditions.get('volatility', 0.15)
        if market_volatility > 0.25:
            risk_score += 3
            risk_factors['market_risk'] = 'high'
        elif market_volatility > 0.15:
            risk_score += 2
            risk_factors['market_risk'] = 'medium'
        else:
            risk_factors['market_risk'] = 'low'
        
        # Company Risk (25%)
        company_quality = trade_data.get('company_quality', 'average')
        if company_quality == 'poor':
            risk_score += 2.5
            risk_factors['company_risk'] = 'high'
        elif company_quality == 'average':
            risk_score += 1.25
            risk_factors['company_risk'] = 'medium'
        else:
            risk_factors['company_risk'] = 'low'
        
        # Sector Risk (20%)
        sector_volatility = trade_data.get('sector_volatility', 'medium')
        if sector_volatility == 'high':
            risk_score += 2
            risk_factors['sector_risk'] = 'high'
        elif sector_volatility == 'medium':
            risk_score += 1
            risk_factors['sector_risk'] = 'medium'
        else:
            risk_factors['sector_risk'] = 'low'
        
        # Liquidity Risk (15%)
        daily_volume = trade_data.get('average_volume', 0)
        if daily_volume < 1000000:  # Less than 1M shares
            risk_score += 1.5
            risk_factors['liquidity_risk'] = 'high'
        elif daily_volume < 5000000:  # Less than 5M shares
            risk_score += 0.75
            risk_factors['liquidity_risk'] = 'medium'
        else:
            risk_factors['liquidity_risk'] = 'low'
        
        # Position Size Risk (10%)
        position_size = trade_data.get('position_size_percentage', 0)
        rules = self._get_rules_for_experience(experience_level)
        max_position_size = rules.get('max_position_size', 0.1)
        
        if position_size > max_position_size * 0.8:  # 80% of max
            risk_score += 1
            risk_factors['position_size_risk'] = 'high'
        elif position_size > max_position_size * 0.5:  # 50% of max
            risk_score += 0.5
            risk_factors['position_size_risk'] = 'medium'
        else:
            risk_factors['position_size_risk'] = 'low'
        
        # Overall Risk Assessment
        if risk_score >= 8:
            risk_level = RiskLevel.VERY_HIGH
            recommendation = "avoid"
        elif risk_score >= 6:
            risk_level = RiskLevel.HIGH
            recommendation = "very_small_position"
        elif risk_score >= 4:
            risk_level = RiskLevel.MEDIUM
            recommendation = "normal_position"
        elif risk_score >= 2:
            risk_level = RiskLevel.LOW
            recommendation = "can_increase_position"
        else:
            risk_level = RiskLevel.VERY_LOW
            recommendation = "good_opportunity"
        
        return {
            "risk_score": risk_score,
            "risk_level": risk_level.value,
            "recommendation": recommendation,
            "risk_factors": risk_factors,
            "max_position_adjustment": self._get_position_adjustment(risk_level)
        }
    
    def _get_position_adjustment(self, risk_level: RiskLevel) -> float:
        """Get position size adjustment factor based on risk level"""
        adjustments = {
            RiskLevel.VERY_LOW: 1.5,    # Can increase size
            RiskLevel.LOW: 1.25,        # Slightly increase size
            RiskLevel.MEDIUM: 1.0,      # Normal size
            RiskLevel.HIGH: 0.5,        # Reduce size
            RiskLevel.VERY_HIGH: 0.1    # Very small size
        }
        return adjustments.get(risk_level, 1.0)
    
    def get_risk_advice(self, 
                       portfolio_state: Dict[str, Any],
                       market_conditions: Dict[str, float],
                       experience_level: float) -> Dict[str, Any]:
        """
        Generate risk management advice for current situation
        """
        advice = {
            "portfolio_risk_assessment": {},
            "recommended_actions": [],
            "warnings": [],
            "overall_risk_level": "medium"
        }
        
        # Assess current portfolio risk
        current_drawdown = portfolio_state.get('current_drawdown', 0)
        portfolio_concentration = portfolio_state.get('concentration', 0)
        leverage = portfolio_state.get('leverage', 1.0)
        
        # Drawdown analysis
        if current_drawdown > 0.1:  # 10% drawdown
            advice["warnings"].append(f"Significant drawdown of {current_drawdown:.1%} - consider reducing risk")
            advice["recommended_actions"].append("Reduce position sizes until drawdown recovers")
        elif current_drawdown > 0.05:  # 5% drawdown
            advice["recommended_actions"].append("Be cautious - portfolio in drawdown")
        
        # Concentration analysis
        max_concentration = self._get_rules_for_experience(experience_level).get('max_sector_exposure', 0.25)
        if portfolio_concentration > max_concentration:
            advice["warnings"].append(f"Portfolio too concentrated: {portfolio_concentration:.1%}")
            advice["recommended_actions"].append("Diversify across more sectors")
        
        # Leverage analysis
        if leverage > 1.0 and experience_level < 0.7:
            advice["warnings"].append("Leverage used by inexperienced investor - high risk")
            advice["recommended_actions"].append("Reduce or eliminate leverage")
        
        # Market condition adjustments
        market_volatility = market_conditions.get('volatility', 0.15)
        if market_volatility > 0.2:
            advice["recommended_actions"].append("High market volatility - reduce position sizes by 50%")
            advice["overall_risk_level"] = "high"
        elif market_volatility < 0.1:
            advice["recommended_actions"].append("Low market volatility - can use normal position sizes")
            advice["overall_risk_level"] = "low"
        else:
            advice["overall_risk_level"] = "medium"
        
        # Beginner-specific advice
        if experience_level < 0.3:
            advice["recommended_actions"].extend([
                "Start with very small positions to learn",
                "Practice with paper trading before using real money",
                "Focus on risk management over profits in early stages",
                "Use fixed percentage stop losses (8%)",
                "Diversify across at least 5 different stocks"
            ])
        
        return advice