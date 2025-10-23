"""
Technical Analysis Rules - Pattern recognition and technical indicators for the AI investor
"""

from typing import Dict, List, Tuple, Any
import numpy as np
from enum import Enum

class TrendDirection(Enum):
    UPTREND = "uptrend"
    DOWNTREND = "downtrend"
    SIDEWAYS = "sideways"

class TechnicalAnalysisRules:
    """
    Teaches the AI technical analysis patterns and indicators
    """
    
    def __init__(self):
        self.patterns = self._initialize_chart_patterns()
        self.indicators = self._initialize_technical_indicators()
        self.support_resistance_rules = self._initialize_support_resistance()
        self.candlestick_patterns = self._initialize_candlestick_patterns()
        
    def _initialize_chart_patterns(self) -> Dict[str, Any]:
        """Common chart patterns for technical analysis"""
        return {
            # Trend Patterns
            "higher_highs_higher_lows": {
                "description": "Classic uptrend pattern",
                "recognition": "Each peak higher than previous, each trough higher than previous",
                "reliability": "high",
                "trading_signal": "bullish",
                "confidence_required": 0.1,
                "timeframe": "all"
            },
            "lower_highs_lower_lows": {
                "description": "Classic downtrend pattern", 
                "recognition": "Each peak lower than previous, each trough lower than previous",
                "reliability": "high",
                "trading_signal": "bearish",
                "confidence_required": 0.1,
                "timeframe": "all"
            },
            
            # Reversal Patterns
            "head_shoulders": {
                "description": "Major reversal pattern from uptrend to downtrend",
                "recognition": "Three peaks, middle highest, neckline break confirms",
                "reliability": "very_high",
                "trading_signal": "bearish_reversal",
                "confidence_required": 0.4,
                "price_target": "distance from head to neckline projected down"
            },
            "inverse_head_shoulders": {
                "description": "Major reversal pattern from downtrend to uptrend",
                "recognition": "Three troughs, middle lowest, neckline break confirms", 
                "reliability": "very_high",
                "trading_signal": "bullish_reversal",
                "confidence_required": 0.4,
                "price_target": "distance from head to neckline projected up"
            },
            "double_top": {
                "description": "Reversal pattern after strong uptrend",
                "recognition": "Two similar peaks with trough in between, break below trough confirms",
                "reliability": "medium",
                "trading_signal": "bearish_reversal", 
                "confidence_required": 0.3
            },
            "double_bottom": {
                "description": "Reversal pattern after strong downtrend",
                "recognition": "Two similar troughs with peak in between, break above peak confirms",
                "reliability": "medium",
                "trading_signal": "bullish_reversal",
                "confidence_required": 0.3
            },
            
            # Continuation Patterns
            "flags_pennants": {
                "description": "Short-term consolidation in strong trend",
                "recognition": "Small parallelogram or triangle after sharp move",
                "reliability": "high",
                "trading_signal": "continuation",
                "confidence_required": 0.5
            },
            "triangles": {
                "description": "Consolidation pattern with converging trendlines",
                "types": ["ascending", "descending", "symmetrical"],
                "reliability": "medium",
                "trading_signal": "breakout_direction",
                "confidence_required": 0.6
            }
        }
    
    def _initialize_technical_indicators(self) -> Dict[str, Any]:
        """Technical indicators and their interpretations"""
        return {
            # Trend Indicators
            "moving_averages": {
                "description": "Smoothed price averages showing trend direction",
                "types": {
                    "sma": "Simple Moving Average",
                    "ema": "Exponential Moving Average (more responsive)"
                },
                "common_periods": [20, 50, 200],
                "signals": {
                    "golden_cross": "Short-term MA crosses above long-term MA - bullish",
                    "death_cross": "Short-term MA crosses below long-term MA - bearish", 
                    "support_resistance": "Price often respects moving averages"
                },
                "confidence_required": 0.0
            },
            
            # Momentum Indicators
            "rsi": {
                "description": "Relative Strength Index - measures momentum",
                "range": "0 to 100",
                "interpretation": {
                    "overbought": "RSI > 70 - potential pullback",
                    "oversold": "RSI < 30 - potential bounce", 
                    "divergence": "Price makes new high/low but RSI doesn't - reversal signal"
                },
                "reliability": "medium",
                "confidence_required": 0.2
            },
            "macd": {
                "description": "Moving Average Convergence Divergence - trend and momentum",
                "components": ["MACD line", "Signal line", "Histogram"],
                "signals": {
                    "crossover": "MACD crosses signal line - momentum shift",
                    "zero_line": "MACD crosses zero - trend change",
                    "divergence": "Similar to RSI divergence"
                },
                "reliability": "medium",
                "confidence_required": 0.3
            },
            "stochastic": {
                "description": "Measures closing price relative to recent range",
                "interpretation": "Similar to RSI but more sensitive",
                "overbought": "> 80",
                "oversold": "< 20", 
                "confidence_required": 0.4
            },
            
            # Volume Indicators
            "volume_analysis": {
                "description": "Price movement with volume confirmation",
                "principles": {
                    "volume_confirmation": "Strong moves should have high volume",
                    "volume_divergence": "Price move with declining volume - weak move",
                    "climax_volume": "Extremely high volume often marks turning points"
                },
                "confidence_required": 0.5
            },
            "obv": {
                "description": "On Balance Volume - cumulative volume indicator",
                "interpretation": "OBV trend should confirm price trend",
                "divergence": "Price and OBV moving opposite - warning sign",
                "confidence_required": 0.6
            },
            
            # Volatility Indicators
            "bollinger_bands": {
                "description": "Volatility bands around moving average",
                "interpretation": {
                    "squeeze": "Narrow bands indicate low volatility - often precedes big move",
                    "breakouts": "Price touching bands can continue or reverse",
                    "walking_the_bands": "Strong trends see price riding the bands"
                },
                "confidence_required": 0.4
            },
            "atr": {
                "description": "Average True Range - measures volatility",
                "application": "Use for setting stop-loss distances",
                "confidence_required": 0.5
            }
        }
    
    def _initialize_support_resistance(self) -> Dict[str, Any]:
        """Support and resistance level rules"""
        return {
            "identification": {
                "previous_highs_lows": "Price levels where reversals occurred before",
                "round_numbers": "Psychological levels like $100, $50",
                "volume_nodes": "Price levels with historically high volume",
                "moving_averages": "Dynamic support/resistance"
            },
            "trading_rules": {
                "bounce_trading": "Buy at support, sell at resistance",
                "breakout_trading": "Buy break above resistance, sell break below support",
                "retest_confirmation": "Wait for retest of broken level for confirmation",
                "role_reversal": "Broken support becomes resistance, broken resistance becomes support"
            },
            "strength_factors": {
                "multiple_touches": "More touches make level stronger",
                "time_respected": "Longer time respected makes level stronger", 
                "volume_at_level": "High volume at level increases significance",
                "alignment": "Level aligns with other technical factors"
            }
        }
    
    def _initialize_candlestick_patterns(self) -> Dict[str, Any]:
        """Japanese candlestick patterns for short-term trading"""
        return {
            # Single Candlestick Patterns
            "doji": {
                "description": "Indecision - open and close nearly equal",
                "significance": "Potential reversal when after strong move",
                "reliability": "low",
                "confidence_required": 0.2
            },
            "hammer": {
                "description": "Bullish reversal after downtrend - small body, long lower wick",
                "significance": "Sellers pushed price down but buyers recovered",
                "reliability": "medium",
                "confidence_required": 0.3
            },
            "hanging_man": {
                "description": "Bearish reversal after uptrend - similar to hammer but at top",
                "significance": "Buyers losing control after uptrend",
                "reliability": "medium", 
                "confidence_required": 0.3
            },
            
            # Two Candlestick Patterns  
            "engulfing": {
                "bullish": "Large green candle completely engulfs previous red candle",
                "bearish": "Large red candle completely engulfs previous green candle", 
                "reliability": "medium",
                "confidence_required": 0.4
            },
            "harami": {
                "description": "Small candle contained within previous large candle",
                "significance": "Indecision and potential reversal",
                "reliability": "low",
                "confidence_required": 0.5
            },
            
            # Three Candlestick Patterns
            "morning_star": {
                "description": "Bullish reversal - long red, doji/small candle, long green",
                "reliability": "high",
                "confidence_required": 0.6
            },
            "evening_star": {
                "description": "Bearish reversal - long green, doji/small candle, long red",
                "reliability": "high", 
                "confidence_required": 0.6
            },
            "three_white_soldiers": {
                "description": "Three consecutive long green candles - strong bullish momentum",
                "reliability": "medium",
                "confidence_required": 0.5
            },
            "three_black_crows": {
                "description": "Three consecutive long red candles - strong bearish momentum", 
                "reliability": "medium",
                "confidence_required": 0.5
            }
        }
    
    def analyze_trend(self, prices: np.ndarray, period: int = 20) -> Dict[str, Any]:
        """
        Analyze current trend direction and strength
        """
        if len(prices) < period:
            return {"trend": "insufficient_data", "strength": 0}
        
        recent_prices = prices[-period:]
        
        # Calculate linear regression to determine trend
        x = np.arange(len(recent_prices))
        slope, intercept = np.polyfit(x, recent_prices, 1)
        
        # Calculate R-squared for trend strength
        y_pred = slope * x + intercept
        ss_res = np.sum((recent_prices - y_pred) ** 2)
        ss_tot = np.sum((recent_prices - np.mean(recent_prices)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        # Determine trend direction
        if slope > 0.001:  # Positive slope
            trend = TrendDirection.UPTREND
        elif slope < -0.001:  # Negative slope
            trend = TrendDirection.DOWNTREND
        else:
            trend = TrendDirection.SIDEWAYS
        
        return {
            "trend": trend.value,
            "strength": min(r_squared * 100, 100),  # 0-100 scale
            "slope": slope,
            "angle_degrees": np.degrees(np.arctan(slope))
        }
    
    def calculate_support_resistance(self, prices: np.ndarray, 
                                   window: int = 20) -> Dict[str, List[float]]:
        """
        Identify potential support and resistance levels
        """
        if len(prices) < window * 2:
            return {"support": [], "resistance": []}
        
        support_levels = []
        resistance_levels = []
        
        # Find local minima and maxima
        for i in range(window, len(prices) - window):
            # Check for local minimum (support)
            if all(prices[i] <= prices[i-j] for j in range(1, window+1)) and \
               all(prices[i] <= prices[i+j] for j in range(1, window+1)):
                support_levels.append(prices[i])
            
            # Check for local maximum (resistance)  
            if all(prices[i] >= prices[i-j] for j in range(1, window+1)) and \
               all(prices[i] >= prices[i+j] for j in range(1, window+1)):
                resistance_levels.append(prices[i])
        
        # Cluster nearby levels and take strongest ones
        support_levels = self._cluster_levels(support_levels, tolerance=0.02)
        resistance_levels = self._cluster_levels(resistance_levels, tolerance=0.02)
        
        return {
            "support": sorted(support_levels)[-3:],  # Top 3 support levels
            "resistance": sorted(resistance_levels)[-3:]  # Top 3 resistance levels
        }
    
    def _cluster_levels(self, levels: List[float], tolerance: float = 0.02) -> List[float]:
        """Cluster nearby price levels together"""
        if not levels:
            return []
        
        levels.sort()
        clusters = []
        current_cluster = [levels[0]]
        
        for level in levels[1:]:
            if abs(level - current_cluster[-1]) / current_cluster[-1] <= tolerance:
                current_cluster.append(level)
            else:
                # Use average of cluster
                clusters.append(sum(current_cluster) / len(current_cluster))
                current_cluster = [level]
        
        if current_cluster:
            clusters.append(sum(current_cluster) / len(current_cluster))
        
        return clusters
    
    def generate_technical_signals(self, stock_data: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """
        Generate comprehensive technical analysis signals
        """
        signals = {
            "trend_analysis": {},
            "momentum_signals": {},
            "pattern_recognition": {},
            "support_resistance": {},
            "overall_bias": "neutral",
            "confidence": 0.0
        }
        
        prices = stock_data.get('close', np.array([]))
        if len(prices) < 50:
            return signals
        
        # Trend Analysis
        signals["trend_analysis"] = self.analyze_trend(prices)
        
        # Support and Resistance
        signals["support_resistance"] = self.calculate_support_resistance(prices)
        
        # Momentum Analysis (simplified)
        current_price = prices[-1]
        ma_20 = np.mean(prices[-20:])
        ma_50 = np.mean(prices[-50:])
        
        signals["momentum_signals"] = {
            "price_vs_ma20": "above" if current_price > ma_20 else "below",
            "ma20_vs_ma50": "above" if ma_20 > ma_50 else "below",
            "trend_strength": signals["trend_analysis"]["strength"]
        }
        
        # Determine overall bias
        bullish_signals = 0
        bearish_signals = 0
        
        if signals["trend_analysis"]["trend"] == "uptrend":
            bullish_signals += 1
        elif signals["trend_analysis"]["trend"] == "downtrend":
            bearish_signals += 1
            
        if signals["momentum_signals"]["price_vs_ma20"] == "above":
            bullish_signals += 1
        else:
            bearish_signals += 1
            
        if signals["momentum_signals"]["ma20_vs_ma50"] == "above":
            bullish_signals += 1
        else:
            bearish_signals += 1
        
        if bullish_signals > bearish_signals:
            signals["overall_bias"] = "bullish"
            signals["confidence"] = min(bullish_signals / 3.0, 1.0)
        elif bearish_signals > bullish_signals:
            signals["overall_bias"] = "bearish" 
            signals["confidence"] = min(bearish_signals / 3.0, 1.0)
        else:
            signals["overall_bias"] = "neutral"
            signals["confidence"] = 0.5
        
        return signals
    
    def get_technical_advice(self, signals: Dict[str, Any], 
                           experience_level: float) -> Dict[str, Any]:
        """
        Generate trading advice based on technical signals and experience level
        """
        advice = {
            "recommended_action": "hold",
            "confidence": signals.get("confidence", 0),
            "reasoning": [],
            "risk_level": "medium",
            "position_sizing": "normal"
        }
        
        trend = signals.get("trend_analysis", {}).get("trend", "sideways")
        bias = signals.get("overall_bias", "neutral")
        strength = signals.get("trend_analysis", {}).get("strength", 0)
        
        # Beginner-friendly technical advice
        if experience_level < 0.3:
            # Simple rules for beginners
            if trend == "uptrend" and strength > 60:
                advice["recommended_action"] = "buy"
                advice["reasoning"].append("Strong uptrend detected")
                advice["risk_level"] = "low"
            elif trend == "downtrend" and strength > 60:
                advice["recommended_action"] = "sell"
                advice["reasoning"].append("Strong downtrend detected")
                advice["risk_level"] = "medium"
            else:
                advice["recommended_action"] = "hold"
                advice["reasoning"].append("Market direction unclear - good for beginners to wait")
                advice["risk_level"] = "low"
                
        else:
            # More sophisticated analysis for experienced AI
            if bias == "bullish" and strength > 70:
                advice["recommended_action"] = "buy"
                advice["reasoning"].append("Strong bullish technical setup")
            elif bias == "bearish" and strength > 70:
                advice["recommended_action"] = "sell" 
                advice["reasoning"].append("Strong bearish technical setup")
            else:
                advice["recommended_action"] = "hold"
                advice["reasoning"].append("Mixed technical signals")
        
        # Adjust position sizing based on confidence
        if advice["confidence"] > 0.8:
            advice["position_sizing"] = "aggressive"
        elif advice["confidence"] > 0.6:
            advice["position_sizing"] = "normal" 
        else:
            advice["position_sizing"] = "conservative"
        
        return advice