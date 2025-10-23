"""
Core Trading Agent - Reinforcement learning agent that learns to trade
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque, defaultdict
from typing import Dict, List, Tuple, Any, Optional
import logging
from knowledge.market_fundamentals import MarketFundamentals
from knowledge.technical_analysis_rules import TechnicalAnalysisRules
from knowledge.risk_principles import RiskPrinciples

class TradingAgent:
    """
    Reinforcement Learning agent that learns trading through experience
    Progresses from beginner to expert investor
    """
    
    def __init__(self, 
                 state_dim: int,
                 action_dim: int = 3,  # 0=Hold, 1=Buy, 2=Sell
                 initial_capital: float = 10000.0,
                 learning_rate: float = 0.001,
                 experience_memory_size: int = 10000):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.initial_capital = initial_capital
        self.learning_rate = learning_rate
        
        # Knowledge modules
        self.market_knowledge = MarketFundamentals()
        self.technical_knowledge = TechnicalAnalysisRules()
        self.risk_knowledge = RiskPrinciples()
        
        # Learning state
        self.experience_level = 0.0  # 0.0 (beginner) to 1.0 (expert)
        self.total_trades = 0
        self.successful_trades = 0
        self.learning_progress = []
        self.trading_history = []
        
        # Neural network (starts simple, grows with experience)
        self.model = self._create_beginner_model()
        self.target_model = self._create_beginner_model()
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        
        # Experience memory
        self.memory = ExperienceMemory(experience_memory_size)
        
        # Exploration vs exploitation
        self.epsilon = 1.0  # Start with high exploration
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        
        # Risk management
        self.risk_tolerance = 0.02  # 2% risk per trade for beginners
        self.max_drawdown = 0.0
        self.consecutive_losses = 0
        
        # Performance tracking
        self.portfolio_value = initial_capital
        self.daily_returns = []
        self.win_rate_history = []
        
        self.logger = logging.getLogger(__name__)
        
    def _create_beginner_model(self) -> nn.Module:
        """Create a simple neural network for beginner phase"""
        return nn.Sequential(
            nn.Linear(self.state_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, self.action_dim)
        )
    
    def _create_intermediate_model(self) -> nn.Module:
        """Create more complex model for intermediate phase"""
        return nn.Sequential(
            nn.Linear(self.state_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, self.action_dim)
        )
    
    def _create_advanced_model(self) -> nn.Module:
        """Create sophisticated model for advanced phase"""
        class AdvancedTradingModel(nn.Module):
            def __init__(self, state_dim, action_dim):
                super().__init__()
                self.attention = nn.MultiheadAttention(state_dim, 4, batch_first=True)
                self.fc1 = nn.Linear(state_dim, 256)
                self.fc2 = nn.Linear(256, 128)
                self.fc3 = nn.Linear(128, 64)
                self.fc4 = nn.Linear(64, action_dim)
                self.dropout = nn.Dropout(0.3)
                
            def forward(self, x):
                # Add sequence dimension for attention
                x_seq = x.unsqueeze(1)
                attended, _ = self.attention(x_seq, x_seq, x_seq)
                x = attended.squeeze(1)
                
                x = torch.relu(self.fc1(x))
                x = self.dropout(x)
                x = torch.relu(self.fc2(x))
                x = self.dropout(x)
                x = torch.relu(self.fc3(x))
                x = self.fc4(x)
                return x
        
        return AdvancedTradingModel(self.state_dim, self.action_dim)
    
    def act(self, state: np.ndarray, training: bool = True) -> int:
        """
        Choose trading action based on current state and knowledge
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        
        # Exploration for beginners and learning phases
        if training and random.random() <= self.epsilon:
            action = self._exploratory_action(state)
        else:
            # Model prediction with knowledge integration
            with torch.no_grad():
                q_values = self.model(state_tensor)
                action = self._apply_knowledge_constraints(state, q_values)
        
        return action
    
    def _exploratory_action(self, state: np.ndarray) -> int:
        """Generate exploratory action with basic knowledge constraints"""
        # Beginners explore more randomly but with basic safety
        if self.experience_level < 0.3:
            # Simple exploration for beginners
            return random.randint(0, self.action_dim - 1)
        else:
            # More guided exploration for experienced agents
            market_volatility = state[0] if len(state) > 0 else 0.15
            if market_volatility > 0.2:
                # High volatility - be cautious
                return 0  # Hold
            else:
                return random.randint(0, self.action_dim - 1)
    
    def _apply_knowledge_constraints(self, state: np.ndarray, q_values: torch.Tensor) -> int:
        """Apply investing knowledge constraints to model predictions"""
        proposed_action = q_values.argmax().item()
        
        # Get market conditions from state
        market_volatility = state[0] if len(state) > 0 else 0.15
        portfolio_value = state[1] if len(state) > 1 else self.initial_capital
        
        # Beginner constraints
        if self.experience_level < 0.2:
            # Very conservative for complete beginners
            if market_volatility > 0.25:
                return 0  # Hold during high volatility
            if portfolio_value < self.initial_capital * 0.9:
                return 0  # Hold if in drawdown
        
        # Risk management constraints
        if self.consecutive_losses >= 3:
            # After consecutive losses, be more conservative
            if proposed_action != 0 and random.random() < 0.7:
                return 0  # Force hold
        
        return proposed_action
    
    def remember(self, 
                 state: np.ndarray, 
                 action: int, 
                 reward: float, 
                 next_state: np.ndarray, 
                 done: bool,
                 trade_info: Dict[str, Any] = None):
        """Store experience in memory with additional context"""
        experience = {
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'done': done,
            'trade_info': trade_info or {},
            'experience_level': self.experience_level
        }
        
        self.memory.add(experience)
        
        # Update experience level based on learning progress
        self._update_experience_level()
    
    def replay(self, batch_size: int = 32) -> float:
        """Learn from past experiences with curriculum learning"""
        if len(self.memory) < batch_size:
            return 0.0
        
        batch = self.memory.sample(batch_size)
        loss = self._learn_from_batch(batch)
        
        # Decay exploration rate
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        # Update target network periodically
        if self.total_trades % 100 == 0:
            self.target_model.load_state_dict(self.model.state_dict())
        
        return loss
    
    def _learn_from_batch(self, batch: List[Dict]) -> float:
        """Learn from a batch of experiences"""
        states = torch.FloatTensor([exp['state'] for exp in batch])
        actions = torch.LongTensor([exp['action'] for exp in batch])
        rewards = torch.FloatTensor([exp['reward'] for exp in batch])
        next_states = torch.FloatTensor([exp['next_state'] for exp in batch])
        dones = torch.BoolTensor([exp['done'] for exp in batch])
        
        # Current Q values
        current_q_values = self.model(states).gather(1, actions.unsqueeze(1))
        
        # Next Q values from target network
        next_q_values = self.target_model(next_states).max(1)[0].detach()
        target_q_values = rewards + (0.95 * next_q_values * ~dones)
        
        # Calculate loss
        loss = self.criterion(current_q_values.squeeze(), target_q_values)
        
        # Learn from mistakes specifically
        mistake_loss = self._learn_from_mistakes(batch)
        total_loss = loss + mistake_loss * 0.3  # Weight mistake learning
        
        # Optimize
        self.optimizer.zero_grad()
        total_loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        
        return total_loss.item()
    
    def _learn_from_mistakes(self, batch: List[Dict]) -> torch.Tensor:
        """Extra learning from losing trades"""
        losing_trades = [exp for exp in batch if exp.get('trade_info', {}).get('pnl', 0) < 0]
        
        if not losing_trades:
            return torch.tensor(0.0)
        
        # Create stronger negative signals for mistakes
        mistake_states = torch.FloatTensor([exp['state'] for exp in losing_trades])
        mistake_actions = torch.LongTensor([exp['action'] for exp in losing_trades])
        
        # Predict Q values for mistake states
        mistake_q_values = self.model(mistake_states)
        current_mistake_values = mistake_q_values.gather(1, mistake_actions.unsqueeze(1))
        
        # Strong negative target for mistakes
        mistake_targets = torch.full_like(current_mistake_values, -1.0)
        
        return self.criterion(current_mistake_values.squeeze(), mistake_targets.squeeze())
    
    def _update_experience_level(self):
        """Update agent's experience level based on performance and learning"""
        base_experience = min(len(self.memory) / self.memory.capacity, 1.0)
        
        # Performance-based experience adjustment
        performance_bonus = 0.0
        if self.total_trades > 0:
            win_rate = self.successful_trades / self.total_trades
            if win_rate > 0.6:
                performance_bonus = 0.2
            elif win_rate > 0.55:
                performance_bonus = 0.1
        
        # Consistency bonus
        if len(self.win_rate_history) > 10:
            recent_consistency = np.std(self.win_rate_history[-10:])
            if recent_consistency < 0.1:  # Consistent performance
                performance_bonus += 0.1
        
        # Risk management bonus
        if self.max_drawdown < 0.1:  # Good drawdown control
            performance_bonus += 0.1
        
        new_experience = min(base_experience + performance_bonus, 1.0)
        
        # Smooth experience progression
        self.experience_level = 0.9 * self.experience_level + 0.1 * new_experience
        
        # Upgrade model if experience level crosses thresholds
        self._upgrade_model_if_needed()
    
    def _upgrade_model_if_needed(self):
        """Upgrade neural network model when experience level increases"""
        old_model = self.model
        
        if self.experience_level >= 0.7 and not isinstance(self.model, self._create_advanced_model()):
            self.logger.info("Upgrading to advanced trading model")
            self.model = self._create_advanced_model()
            self.target_model = self._create_advanced_model()
            self._transfer_learning(old_model, self.model)
            
        elif self.experience_level >= 0.4 and isinstance(self.model, self._create_beginner_model()):
            self.logger.info("Upgrading to intermediate trading model")
            self.model = self._create_intermediate_model()
            self.target_model = self._create_intermediate_model()
            self._transfer_learning(old_model, self.model)
    
    def _transfer_learning(self, old_model: nn.Module, new_model: nn.Module):
        """Transfer knowledge from old model to new model"""
        try:
            # Try to transfer compatible weights
            old_state_dict = old_model.state_dict()
            new_state_dict = new_model.state_dict()
            
            # Transfer matching parameters
            for name, param in old_state_dict.items():
                if name in new_state_dict and new_state_dict[name].shape == param.shape:
                    new_state_dict[name] = param
            
            new_model.load_state_dict(new_state_dict)
            self.optimizer = optim.Adam(new_model.parameters(), lr=self.learning_rate)
            
        except Exception as e:
            self.logger.warning(f"Model transfer failed: {e}. Starting with fresh model.")
    
    def get_investor_profile(self) -> Dict[str, Any]:
        """Get comprehensive profile of the AI investor"""
        win_rate = (self.successful_trades / self.total_trades * 100) if self.total_trades > 0 else 0
        
        # Get knowledge-based assessment
        market_advice = self.market_knowledge.get_beginner_advice({'volatility': 0.15})
        risk_advice = self.risk_knowledge.get_risk_advice(
            {'current_drawdown': self.max_drawdown, 'concentration': 0.0},
            {'volatility': 0.15},
            self.experience_level
        )
        
        return {
            'experience_level': float(self.experience_level),
            'total_trades': self.total_trades,
            'successful_trades': self.successful_trades,
            'win_rate': win_rate,
            'portfolio_value': float(self.portfolio_value),
            'max_drawdown': float(self.max_drawdown),
            'exploration_rate': float(self.epsilon),
            'risk_tolerance': float(self.risk_tolerance),
            'learning_stage': self._get_learning_stage(),
            'knowledge_applied': {
                'market_fundamentals': len(self.market_knowledge.get_rule_for_experience_level(self.experience_level, 'general')),
                'technical_analysis': len(self.technical_knowledge.patterns),
                'risk_rules': len(self.risk_knowledge.position_sizing_rules)
            },
            'recent_performance': self.win_rate_history[-10:] if self.win_rate_history else [],
            'recommendations': market_advice.get('recommended_actions', [])[:3] + risk_advice.get('recommended_actions', [])[:2]
        }
    
    def _get_learning_stage(self) -> str:
        """Get current learning stage based on experience level"""
        if self.experience_level >= 0.8:
            return "Expert Trader"
        elif self.experience_level >= 0.6:
            return "Advanced Investor"
        elif self.experience_level >= 0.4:
            return "Intermediate Trader"
        elif self.experience_level >= 0.2:
            return "Novice Investor"
        else:
            return "Complete Beginner"
    
    def save_checkpoint(self, filepath: str):
        """Save agent state to checkpoint file"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'target_model_state_dict': self.target_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'experience_level': self.experience_level,
            'total_trades': self.total_trades,
            'successful_trades': self.successful_trades,
            'epsilon': self.epsilon,
            'portfolio_value': self.portfolio_value,
            'learning_progress': self.learning_progress,
            'trading_history': self.trading_history
        }
        torch.save(checkpoint, filepath)
        self.logger.info(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """Load agent state from checkpoint file"""
        try:
            checkpoint = torch.load(filepath)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.target_model.load_state_dict(checkpoint['target_model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.experience_level = checkpoint['experience_level']
            self.total_trades = checkpoint['total_trades']
            self.successful_trades = checkpoint['successful_trades']
            self.epsilon = checkpoint['epsilon']
            self.portfolio_value = checkpoint['portfolio_value']
            self.learning_progress = checkpoint['learning_progress']
            self.trading_history = checkpoint['trading_history']
            self.logger.info(f"Checkpoint loaded from {filepath}")
        except Exception as e:
            self.logger.error(f"Failed to load checkpoint: {e}")