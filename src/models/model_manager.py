"""
Model Manager - Handles model training, saving, loading, and progression
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import json
import logging
from typing import Dict, List, Tuple, Optional, Any, Callable
from datetime import datetime
from collections import OrderedDict, defaultdict

from .lightweight_nn import LightweightNN, ProgressiveNN
from .attention_model import AttentionTradingModel

class ModelRegistry:
    """
    Registry for managing different model architectures
    """
    
    MODEL_CLASSES = {
        'lightweight': LightweightNN,
        'progressive': ProgressiveNN, 
        'attention': AttentionTradingModel
    }
    
    @classmethod
    def create_model(cls, 
                    model_type: str,
                    input_dim: int,
                    output_dim: int = 3,
                    **kwargs) -> nn.Module:
        """
        Create a model instance by type
        
        Args:
            model_type: Type of model to create
            input_dim: Input dimension
            output_dim: Output dimension
            **kwargs: Additional model parameters
            
        Returns:
            Initialized model instance
        """
        if model_type not in cls.MODEL_CLASSES:
            raise ValueError(f"Unknown model type: {model_type}. "
                           f"Available: {list(cls.MODEL_CLASSES.keys())}")
        
        model_class = cls.MODEL_CLASSES[model_type]
        return model_class(input_dim=input_dim, output_dim=output_dim, **kwargs)
    
    @classmethod
    def get_available_models(cls) -> List[str]:
        """Get list of available model types"""
        return list(cls.MODEL_CLASSES.keys())
    
    @classmethod
    def get_model_complexity(cls, model_type: str, input_dim: int, **kwargs) -> Dict[str, Any]:
        """Estimate model complexity before creation"""
        model = cls.create_model(model_type, input_dim, **kwargs)
        info = model.get_model_info() if hasattr(model, 'get_model_info') else {}
        
        # Clean up
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return info


class ModelManager:
    """
    Comprehensive model management system
    Handles training, evaluation, saving, loading, and model progression
    """
    
    def __init__(self, 
                 model_dir: str = "saved_models",
                 device: str = "auto"):
        """
        Initialize model manager
        
        Args:
            model_dir: Directory for saving/loading models
            device: Device for model training ('auto', 'mps', 'cuda', 'cpu')
        """
        self.model_dir = model_dir
        self.device = self._setup_device(device)
        
        # Model registry
        self.current_model = None
        self.model_history = []
        self.optimizer = None
        self.scheduler = None
        
        # Training state
        self.training_history = defaultdict(list)
        self.best_performance = -float('inf')
        self.patience_counter = 0
        
        # Create model directory
        os.makedirs(model_dir, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"ModelManager initialized on device: {self.device}")
    
    def _setup_device(self, device: str) -> torch.device:
        """Setup computation device"""
        if device == "auto":
            if torch.backends.mps.is_available():
                return torch.device("mps")
            elif torch.cuda.is_available():
                return torch.device("cuda")
            else:
                return torch.device("cpu")
        else:
            return torch.device(device)
    
    def create_model(self,
                    model_type: str,
                    input_dim: int,
                    output_dim: int = 3,
                    learning_rate: float = 0.001,
                    **model_kwargs) -> nn.Module:
        """
        Create and initialize a new model
        
        Args:
            model_type: Type of model to create
            input_dim: Input dimension
            output_dim: Output dimension  
            learning_rate: Learning rate for optimizer
            **model_kwargs: Additional model parameters
            
        Returns:
            Created model instance
        """
        # Create model
        self.current_model = ModelRegistry.create_model(
            model_type, input_dim, output_dim, **model_kwargs
        )
        
        # Move to device
        self.current_model.to(self.device)
        
        # Setup optimizer
        self.optimizer = optim.AdamW(
            self.current_model.parameters(),
            lr=learning_rate,
            weight_decay=0.01
        )
        
        # Setup learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 
            mode='max', 
            patience=10, 
            factor=0.5, 
            verbose=True
        )
        
        # Record model creation
        model_info = {
            'timestamp': datetime.now().isoformat(),
            'model_type': model_type,
            'input_dim': input_dim,
            'output_dim': output_dim,
            'learning_rate': learning_rate,
            'model_kwargs': model_kwargs
        }
        self.model_history.append(model_info)
        
        self.logger.info(f"Created {model_type} model with {input_dim} inputs, {output_dim} outputs")
        
        return self.current_model
    
    def train_step(self, 
                   states: torch.Tensor,
                   actions: torch.Tensor,
                   rewards: torch.Tensor,
                   next_states: torch.Tensor,
                   dones: torch.Tensor,
                   weights: Optional[torch.Tensor] = None) -> Dict[str, float]:
        """
        Perform a single training step
        
        Args:
            states: Current states
            actions: Actions taken
            rewards: Rewards received  
            next_states: Next states
            dones: Episode done flags
            weights: Importance sampling weights
            
        Returns:
            Training metrics
        """
        if self.current_model is None:
            raise ValueError("No model created. Call create_model() first.")
        
        self.current_model.train()
        
        # Move data to device
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        if weights is not None:
            weights = weights.to(self.device)
        
        # Clear gradients
        self.optimizer.zero_grad()
        
        # Current Q values
        current_outputs = self.current_model(states)
        current_q_values = current_outputs['action_logits'].gather(1, actions.unsqueeze(1))
        
        # Target Q values
        with torch.no_grad():
            next_outputs = self.current_model(next_states)
            next_q_values = next_outputs['action_logits'].max(1)[0]
            target_q_values = rewards + (0.99 * next_q_values * ~dones)
        
        # Calculate loss
        if weights is not None:
            # Weighted loss for prioritized experience replay
            td_errors = (current_q_values.squeeze() - target_q_values).abs()
            loss = (weights * (current_q_values.squeeze() - target_q_values).pow(2)).mean()
        else:
            td_errors = (current_q_values.squeeze() - target_q_values).abs()
            loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.current_model.parameters(), 1.0)
        
        # Optimizer step
        self.optimizer.step()
        
        # Calculate metrics
        metrics = {
            'loss': loss.item(),
            'avg_q_value': current_q_values.mean().item(),
            'max_q_value': current_q_values.max().item(),
            'td_error_mean': td_errors.mean().item(),
            'td_error_std': td_errors.std().item(),
            'learning_rate': self.optimizer.param_groups[0]['lr']
        }
        
        # Update training history
        for key, value in metrics.items():
            self.training_history[key].append(value)
        
        return metrics
    
    def evaluate_model(self, 
                      test_data: Dict[str, torch.Tensor],
                      num_episodes: int = 10) -> Dict[str, float]:
        """
        Evaluate model performance on test data
        
        Args:
            test_data: Dictionary with test data
            num_episodes: Number of evaluation episodes
            
        Returns:
            Evaluation metrics
        """
        if self.current_model is None:
            raise ValueError("No model to evaluate")
        
        self.current_model.eval()
        
        evaluation_metrics = {
            'total_return': 0.0,
            'win_rate': 0.0,
            'avg_reward': 0.0,
            'sharpe_ratio': 0.0,
            'max_drawdown': 0.0
        }
        
        episode_returns = []
        episode_rewards = []
        
        with torch.no_grad():
            # Simplified evaluation - in practice, you'd run full episodes
            states = test_data.get('states', torch.tensor([])).to(self.device)
            if len(states) == 0:
                return evaluation_metrics
            
            # Get model predictions
            outputs = self.current_model(states)
            action_probs = F.softmax(outputs['action_logits'], dim=-1)
            predicted_actions = torch.argmax(action_probs, dim=-1)
            
            # Calculate action accuracy if true actions are provided
            if 'actions' in test_data:
                true_actions = test_data['actions'].to(self.device)
                accuracy = (predicted_actions == true_actions).float().mean().item()
                evaluation_metrics['action_accuracy'] = accuracy
            
            # Calculate confidence metrics
            confidence = outputs['confidence'].mean().item()
            evaluation_metrics['avg_confidence'] = confidence
            
            # Value estimation metrics
            state_values = outputs['state_value'].squeeze()
            evaluation_metrics['avg_state_value'] = state_values.mean().item()
        
        return evaluation_metrics
    
    def save_checkpoint(self, 
                       filename: str,
                       performance: float = None,
                       metadata: Dict[str, Any] = None) -> str:
        """
        Save model checkpoint
        
        Args:
            filename: Checkpoint filename
            performance: Current performance metric
            metadata: Additional metadata to save
            
        Returns:
            Path to saved checkpoint
        """
        if self.current_model is None:
            raise ValueError("No model to save")
        
        checkpoint_path = os.path.join(self.model_dir, filename)
        
        checkpoint = {
            'model_state_dict': self.current_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'training_history': dict(self.training_history),
            'model_history': self.model_history,
            'best_performance': self.best_performance,
            'timestamp': datetime.now().isoformat(),
            'performance': performance,
            'metadata': metadata or {}
        }
        
        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"Checkpoint saved: {checkpoint_path}")
        
        return checkpoint_path
    
    def load_checkpoint(self, filename: str) -> Dict[str, Any]:
        """
        Load model checkpoint
        
        Args:
            filename: Checkpoint filename
            
        Returns:
            Loaded checkpoint metadata
        """
        checkpoint_path = os.path.join(self.model_dir, filename)
        
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load model state
        if self.current_model is not None:
            self.current_model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load optimizer state
        if self.optimizer is not None and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Load scheduler state
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        # Load training history
        self.training_history.update(checkpoint.get('training_history', {}))
        self.best_performance = checkpoint.get('best_performance', -float('inf'))
        
        self.logger.info(f"Checkpoint loaded: {checkpoint_path}")
        
        return checkpoint.get('metadata', {})
    
    def progressive_learning(self,
                           new_experience_level: float,
                           performance_threshold: float = 0.7) -> bool:
        """
        Progress to more complex model if ready
        
        Args:
            new_experience_level: Current experience level (0-1)
            performance_threshold: Performance threshold for progression
            
        Returns:
            Whether model was progressed
        """
        if self.current_model is None:
            return False
        
        # Check if current model supports progressive learning
        if not hasattr(self.current_model, 'grow_network'):
            return False
        
        # Check performance threshold
        recent_performance = np.mean(self.training_history.get('avg_q_value', [0])[-10:])
        if recent_performance < performance_threshold:
            return False
        
        # Grow the network
        old_params = sum(p.numel() for p in self.current_model.parameters())
        self.current_model.grow_network(new_experience_level)
        new_params = sum(p.numel() for p in self.current_model.parameters())
        
        self.logger.info(f"Model progressed: {old_params} -> {new_params} parameters "
                        f"(experience: {new_experience_level:.2f})")
        
        return True
    
    def get_training_summary(self) -> Dict[str, Any]:
        """Get comprehensive training summary"""
        if not self.training_history:
            return {}
        
        summary = {}
        
        for metric, values in self.training_history.items():
            if values:
                summary[f'{metric}_latest'] = values[-1]
                summary[f'{metric}_mean'] = np.mean(values[-100:]) if len(values) >= 100 else np.mean(values)
                summary[f'{metric}_trend'] = self._calculate_trend(values[-50:])
        
        summary['total_training_steps'] = len(next(iter(self.training_history.values()), []))
        summary['best_performance'] = self.best_performance
        summary['current_model_type'] = self.model_history[-1]['model_type'] if self.model_history else 'None'
        
        return summary
    
    def _calculate_trend(self, values: List[float]) -> str:
        """Calculate trend of values (improving, stable, declining)"""
        if len(values) < 2:
            return 'unknown'
        
        # Simple linear regression for trend
        x = np.arange(len(values))
        slope, _ = np.polyfit(x, values, 1)
        
        if slope > 0.001:
            return 'improving'
        elif slope < -0.001:
            return 'declining'
        else:
            return 'stable'
    
    def export_model(self, export_dir: str, format: str = "torch") -> List[str]:
        """
        Export model in specified format
        
        Args:
            export_dir: Directory to export to
            format: Export format ('torch', 'onnx')
            
        Returns:
            List of exported file paths
        """
        if self.current_model is None:
            raise ValueError("No model to export")
        
        os.makedirs(export_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exported_files = []
        
        if format == "torch":
            # Export as PyTorch model
            model_path = os.path.join(export_dir, f"model_{timestamp}.pth")
            torch.save(self.current_model.state_dict(), model_path)
            exported_files.append(model_path)
            
            # Export model info
            info_path = os.path.join(export_dir, f"model_info_{timestamp}.json")
            model_info = {
                'model_type': self.model_history[-1]['model_type'] if self.model_history else 'unknown',
                'input_dim': self.current_model.input_dim,
                'output_dim': self.current_model.output_dim,
                'export_timestamp': timestamp,
                'training_steps': len(self.training_history.get('loss', [])),
                'performance_metrics': self.get_training_summary()
            }
            
            with open(info_path, 'w') as f:
                json.dump(model_info, f, indent=2)
            exported_files.append(info_path)
        
        elif format == "onnx":
            # Export as ONNX (simplified example)
            try:
                onnx_path = os.path.join(export_dir, f"model_{timestamp}.onnx")
                
                # Create dummy input for tracing
                dummy_input = torch.randn(1, self.current_model.input_dim).to(self.device)
                
                # Export to ONNX
                torch.onnx.export(
                    self.current_model,
                    dummy_input,
                    onnx_path,
                    export_params=True,
                    opset_version=11,
                    input_names=['input'],
                    output_names=['action_logits', 'state_value', 'confidence'],
                    dynamic_axes={
                        'input': {0: 'batch_size'},
                        'action_logits': {0: 'batch_size'},
                        'state_value': {0: 'batch_size'},
                        'confidence': {0: 'batch_size'}
                    }
                )
                exported_files.append(onnx_path)
                
            except Exception as e:
                self.logger.error(f"ONNX export failed: {e}")
        
        self.logger.info(f"Model exported to {export_dir} in {format} format")
        return exported_files