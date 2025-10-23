"""
Experience Memory - Stores and manages trading experiences for learning
"""

import numpy as np
import random
from typing import List, Dict, Any
from collections import deque
import logging

class ExperienceMemory:
    """
    Manages storage and sampling of trading experiences
    Implements prioritized experience replay for important lessons
    """
    
    def __init__(self, capacity: int = 10000):
        self.capacity = capacity
        self.memory = deque(maxlen=capacity)
        self.priorities = deque(maxlen=capacity)
        self.td_errors = deque(maxlen=capacity)  # Temporal Difference errors
        
        # Sampling parameters
        self.alpha = 0.6  # Priority exponent
        self.beta = 0.4   # Importance sampling exponent
        self.beta_increment = 0.001
        self.epsilon = 1e-6  # Small constant to avoid zero priority
        
        self.logger = logging.getLogger(__name__)
    
    def add(self, experience: Dict[str, Any]):
        """Add new experience with initial priority"""
        self.memory.append(experience)
        
        # Initial priority based on experience value
        initial_priority = self._calculate_initial_priority(experience)
        self.priorities.append(initial_priority)
        self.td_errors.append(0.0)  # Initialize TD error
    
    def _calculate_initial_priority(self, experience: Dict[str, Any]) -> float:
        """Calculate initial priority for new experience"""
        reward = abs(experience.get('reward', 0))
        done = experience.get('done', False)
        
        # Higher priority for significant events
        if done:
            return 1.0  # Terminal states are important
        elif abs(reward) > 0.5:
            return 0.8  # Large rewards/punishments
        elif experience.get('trade_info', {}).get('pnl', 0) < -0.1:
            return 0.7  # Significant losses
        else:
            return 0.5  # Normal experience
    
    def sample(self, batch_size: int) -> List[Dict[str, Any]]:
        """Sample batch of experiences with prioritization"""
        if len(self.memory) < batch_size:
            return random.sample(self.memory, len(self.memory))
        
        # Calculate sampling probabilities
        priorities = np.array(self.priorities)
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        # Sample indices
        indices = np.random.choice(len(self.memory), batch_size, p=probabilities)
        samples = [self.memory[i] for i in indices]
        
        # Calculate importance sampling weights
        weights = (len(self.memory) * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()  # Normalize
        
        # Add weights to samples
        for i, sample in enumerate(samples):
            sample['weight'] = weights[i]
            sample['index'] = indices[i]
        
        # Increase beta for next time
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        return samples
    
    def update_priorities(self, indices: List[int], td_errors: List[float]):
        """Update priorities based on TD errors"""
        for idx, td_error in zip(indices, td_errors):
            if 0 <= idx < len(self.priorities):
                priority = (abs(td_error) + self.epsilon) ** self.alpha
                self.priorities[idx] = priority
                self.td_errors[idx] = td_error
    
    def get_learning_insights(self) -> Dict[str, Any]:
        """Get insights about what the agent is learning"""
        if not self.memory:
            return {}
        
        # Analyze recent experiences
        recent_experiences = list(self.memory)[-100:] if len(self.memory) > 100 else list(self.memory)
        
        winning_trades = [exp for exp in recent_experiences 
                         if exp.get('trade_info', {}).get('pnl', 0) > 0]
        losing_trades = [exp for exp in recent_experiences 
                        if exp.get('trade_info', {}).get('pnl', 0) < 0]
        
        # Calculate average metrics
        avg_reward = np.mean([exp.get('reward', 0) for exp in recent_experiences])
        avg_td_error = np.mean(list(self.td_errors))
        
        # Most common successful actions
        successful_actions = []
        if winning_trades:
            action_counts = {}
            for exp in winning_trades:
                action = exp.get('action', 0)
                action_counts[action] = action_counts.get(action, 0) + 1
            successful_actions = sorted(action_counts.items(), key=lambda x: x[1], reverse=True)
        
        return {
            'total_experiences': len(self.memory),
            'recent_win_rate': len(winning_trades) / len(recent_experiences) if recent_experiences else 0,
            'avg_reward': avg_reward,
            'avg_td_error': avg_td_error,
            'memory_utilization': len(self.memory) / self.capacity,
            'successful_actions': successful_actions[:3],
            'high_priority_count': sum(1 for p in self.priorities if p > 0.7)
        }
    
    def get_mistakes_to_learn_from(self, count: int = 10) -> List[Dict[str, Any]]:
        """Get most costly mistakes for focused learning"""
        if not self.memory:
            return []
        
        # Find experiences with large negative rewards
        mistake_experiences = []
        for exp in self.memory:
            reward = exp.get('reward', 0)
            pnl = exp.get('trade_info', {}).get('pnl', 0)
            if reward < -0.5 or pnl < -0.1:
                mistake_experiences.append(exp)
        
        # Sort by severity
        mistake_experiences.sort(key=lambda x: x.get('reward', 0))
        return mistake_experiences[:count]
    
    def __len__(self):
        return len(self.memory)
    
    def clear(self):
        """Clear all experiences (for debugging or reset)"""
        self.memory.clear()
        self.priorities.clear()
        self.td_errors.clear()