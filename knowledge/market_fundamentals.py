"""
Market Fundamentals - Basic investing principles for beginner AI investor
"""

from typing import Dict, List, Any
import numpy as np

class MarketFundamentals:
    """
    Teaches the AI basic market principles and investing fundamentals
    """
    
    def __init__(self):
        self.fundamental_rules = self._initialize_fundamental_rules()
        self.sector_knowledge = self._initialize_sector_knowledge()
        self.economic_cycles = self._initialize_economic_cycles()
        
    def _initialize_fundamental_rules(self) -> Dict[str, Any]:
        """Core investing principles every beginner should know"""
        return {
            # Basic Principles
            "buy_low_sell_high": {
                "description": "The most fundamental rule of investing",
                "application": "Look for undervalued assets and sell when overvalued",
                "confidence_required": 0.0
            },
            "diversification": {
                "description": "Don't put all eggs in one basket",
                "application": "Spread investments across different sectors and assets",
                "max_sector_allocation": 0.3,
                "confidence_required": 0.1
            },
            "time_in_market": {
                "description": "Time in the market beats timing the market",
                "application": "Long-term holding often outperforms frequent trading",
                "min_hold_period": 5,  # days for beginner
                "confidence_required": 0.2
            },
            "risk_reward_ratio": {
                "description": "Only take risks that offer sufficient potential reward",
                "application": "Look for opportunities with at least 2:1 reward:risk ratio",
                "min_reward_ratio": 2.0,
                "confidence_required": 0.3
            },
            
            # Market Psychology
            "fear_greed_cycle": {
                "description": "Markets move between fear and greed extremes",
                "application": "Buy when others are fearful, sell when others are greedy",
                "indicators": ["high_volume_selloffs", "extreme_bullish_sentiment"],
                "confidence_required": 0.4
            },
            "herd_mentality": {
                "description": "Investors tend to follow the crowd",
                "application": "Be contrarian when crowd behavior becomes extreme",
                "warning_signs": ["everyone_is_buying", "nobody_sees_risks"],
                "confidence_required": 0.5
            },
            
            # Company Fundamentals
            "quality_companies": {
                "description": "Invest in companies with strong fundamentals",
                "criteria": {
                    "consistent_earnings_growth": True,
                    "low_debt": "debt_to_equity < 0.5",
                    "competitive_advantage": True,
                    "good_management": True
                },
                "confidence_required": 0.6
            },
            "valuation_matters": {
                "description": "Price paid determines future returns",
                "metrics": ["pe_ratio", "price_to_sales", "price_to_book"],
                "reasonable_ranges": {
                    "pe_ratio": (15, 25),
                    "price_to_sales": (1, 5),
                    "price_to_book": (1, 3)
                },
                "confidence_required": 0.7
            }
        }
    
    def _initialize_sector_knowledge(self) -> Dict[str, Any]:
        """Basic knowledge about different market sectors"""
        return {
            "technology": {
                "characteristics": ["high_growth", "high_volatility", "innovation_driven"],
                "key_metrics": ["revenue_growth", "user_growth", "profit_margins"],
                "risks": ["competition", "regulation", "obsolescence"],
                "typical_pe_range": [20, 40],
                "beginner_friendly": False  # Too volatile for beginners
            },
            "consumer_staples": {
                "characteristics": ["stable", "defensive", "consistent_dividends"],
                "key_metrics": ["dividend_yield", "free_cash_flow", "market_share"],
                "risks": ["slow_growth", "inflation", "consumer_trends"],
                "typical_pe_range": [15, 25],
                "beginner_friendly": True  # Good for beginners
            },
            "healthcare": {
                "characteristics": ["defensive", "regulated", "demographic_trends"],
                "key_metrics": ["drug_pipeline", "fda_approvals", "research_spending"],
                "risks": ["regulation", "patent_expiration", "clinical_trials"],
                "typical_pe_range": [18, 30],
                "beginner_friendly": True
            },
            "financials": {
                "characteristics": ["cyclical", "interest_rate_sensitive", "regulated"],
                "key_metrics": ["book_value", "return_on_equity", "net_interest_margin"],
                "risks": ["interest_rates", "regulation", "economic_cycles"],
                "typical_pe_range": [10, 20],
                "beginner_friendly": False  # Complex for beginners
            },
            "energy": {
                "characteristics": ["commodity_driven", "cyclical", "geopolitical"],
                "key_metrics": ["reserves", "production_costs", "oil_prices"],
                "risks": ["commodity_prices", "geopolitics", "environmental_regs"],
                "typical_pe_range": [8, 18],
                "beginner_friendly": False
            }
        }
    
    def _initialize_economic_cycles(self) -> Dict[str, Any]:
        """Knowledge about economic cycles and market phases"""
        return {
            "expansion": {
                "characteristics": ["growing_economy", "rising_earnings", "optimism"],
                "best_sectors": ["technology", "consumer_discretionary", "industrials"],
                "trading_approach": "growth_orientation",
                "risk_appetite": "moderate_to_high"
            },
            "peak": {
                "characteristics": ["slowing_growth", "high_valuations", "euphoria"],
                "best_sectors": ["energy", "materials", "defensive_staples"],
                "trading_approach": "caution_required",
                "risk_appetite": "low"
            },
            "recession": {
                "characteristics": ["falling_earnings", "pessimism", "low_valuations"],
                "best_sectors": ["consumer_staples", "utilities", "healthcare"],
                "trading_approach": "value_hunting",
                "risk_appetite": "very_low"
            },
            "recovery": {
                "characteristics": ["improving_economy", "bargain_prices", "hope"],
                "best_sectors": ["financials", "consumer_discretionary", "technology"],
                "trading_approach": "early_cycle_opportunities",
                "risk_appetite": "moderate"
            }
        }
    
    def get_beginner_advice(self, market_conditions: Dict[str, float]) -> Dict[str, Any]:
        """
        Provide beginner-appropriate investing advice based on current market
        """
        advice = {
            "recommended_actions": [],
            "avoid_actions": [],
            "sector_allocation": {},
            "risk_level": "low",
            "max_position_size": 0.1  # 10% for beginners
        }
        
        # Market volatility assessment
        volatility = market_conditions.get('volatility', 0.15)
        if volatility > 0.2:
            advice["recommended_actions"].append("Reduce position sizes due to high volatility")
            advice["max_position_size"] = 0.05
        elif volatility < 0.1:
            advice["recommended_actions"].append("Consider slightly larger positions in stable market")
            advice["max_position_size"] = 0.15
        
        # Sector recommendations for beginners
        for sector, info in self.sector_knowledge.items():
            if info.get('beginner_friendly', False):
                advice["sector_allocation"][sector] = {
                    "max_allocation": 0.25,
                    "rationale": f"Stable sector suitable for beginners"
                }
        
        # Basic risk management for beginners
        advice["recommended_actions"].extend([
            "Start with small positions to learn",
            "Focus on companies you understand", 
            "Diversify across 3-5 different stocks",
            "Set stop-loss orders to limit losses",
            "Take profits when you have 10-20% gains"
        ])
        
        advice["avoid_actions"].extend([
            "Don't invest more than you can afford to lose",
            "Avoid highly volatile stocks and sectors",
            "Don't try to time the market perfectly",
            "Avoid emotional trading decisions",
            "Don't chase stocks that have already risen dramatically"
        ])
        
        return advice
    
    def assess_company_fundamentals(self, company_data: Dict[str, float]) -> Dict[str, Any]:
        """
        Evaluate a company based on fundamental metrics
        Returns a score and analysis for the AI investor
        """
        score = 0
        max_score = 100
        analysis = {}
        
        # Earnings growth (20 points)
        earnings_growth = company_data.get('earnings_growth_5y', 0)
        if earnings_growth > 0.15:
            score += 20
            analysis['earnings_growth'] = 'excellent'
        elif earnings_growth > 0.08:
            score += 15
            analysis['earnings_growth'] = 'good'
        elif earnings_growth > 0:
            score += 10
            analysis['earnings_growth'] = 'adequate'
        else:
            analysis['earnings_growth'] = 'poor'
        
        # Profitability (20 points)
        profit_margin = company_data.get('profit_margin', 0)
        if profit_margin > 0.2:
            score += 20
            analysis['profitability'] = 'excellent'
        elif profit_margin > 0.1:
            score += 15
            analysis['profitability'] = 'good'
        elif profit_margin > 0.05:
            score += 10
            analysis['profitability'] = 'adequate'
        else:
            analysis['profitability'] = 'poor'
        
        # Debt levels (20 points)
        debt_equity = company_data.get('debt_to_equity', 1.0)
        if debt_equity < 0.3:
            score += 20
            analysis['debt_health'] = 'excellent'
        elif debt_equity < 0.6:
            score += 15
            analysis['debt_health'] = 'good'
        elif debt_equity < 1.0:
            score += 10
            analysis['debt_health'] = 'adequate'
        else:
            analysis['debt_health'] = 'poor'
        
        # Valuation (20 points)
        pe_ratio = company_data.get('pe_ratio', 25)
        sector = company_data.get('sector', 'technology')
        typical_range = self.sector_knowledge.get(sector, {}).get('typical_pe_range', [15, 25])
        
        if typical_range[0] <= pe_ratio <= typical_range[1]:
            score += 20
            analysis['valuation'] = 'fair'
        elif pe_ratio < typical_range[0]:
            score += 25  # Bonus for undervaluation
            analysis['valuation'] = 'undervalued'
        else:
            score += 10
            analysis['valuation'] = 'overvalued'
        
        # Dividend consistency (20 points) - if applicable
        if company_data.get('dividend_yield', 0) > 0.02:
            dividend_growth = company_data.get('dividend_growth_5y', 0)
            if dividend_growth > 0.05:
                score += 20
                analysis['dividend'] = 'excellent'
            elif dividend_growth > 0:
                score += 15
                analysis['dividend'] = 'good'
            else:
                score += 10
                analysis['dividend'] = 'stable'
        else:
            analysis['dividend'] = 'none'
        
        # Overall assessment
        analysis['fundamental_score'] = score
        analysis['quality_rating'] = self._get_quality_rating(score)
        analysis['suitability'] = self._get_suitability(analysis, company_data)
        
        return analysis
    
    def _get_quality_rating(self, score: float) -> str:
        """Convert numerical score to quality rating"""
        if score >= 80:
            return "excellent"
        elif score >= 60:
            return "good"
        elif score >= 40:
            return "average"
        else:
            return "poor"
    
    def _get_suitability(self, analysis: Dict, company_data: Dict) -> str:
        """Determine if company is suitable for beginner investors"""
        if analysis['quality_rating'] in ['excellent', 'good']:
            sector = company_data.get('sector', '')
            sector_info = self.sector_knowledge.get(sector, {})
            if sector_info.get('beginner_friendly', False):
                return "highly_suitable"
            else:
                return "suitable_with_caution"
        else:
            return "not_recommended"
    
    def get_rule_for_experience_level(self, experience_level: float, rule_type: str) -> Dict[str, Any]:
        """
        Get appropriate rules based on AI's current experience level
        """
        applicable_rules = {}
        
        for rule_name, rule_info in self.fundamental_rules.items():
            if rule_info['confidence_required'] <= experience_level:
                if rule_type in rule_info.get('types', ['general']):
                    applicable_rules[rule_name] = rule_info
        
        return applicable_rules