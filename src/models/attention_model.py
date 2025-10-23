"""
Attention-based Models - Advanced architectures for pattern recognition
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, List, Tuple, Optional, Any
import logging

class MultiHeadAttentionBlock(nn.Module):
    """
    Multi-head attention block for temporal pattern recognition
    Optimized for financial time series data
    """
    
    def __init__(self, 
                 embed_dim: int, 
                 num_heads: int = 8,
                 dropout: float = 0.1):
        
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        # Linear projections for Q, K, V
        self.q_linear = nn.Linear(embed_dim, embed_dim)
        self.k_linear = nn.Linear(embed_dim, embed_dim)
        self.v_linear = nn.Linear(embed_dim, embed_dim)
        
        self.out_projection = nn.Linear(embed_dim, embed_dim)
        
        # Dropout and normalization
        self.dropout = nn.Dropout(dropout)
        self.layer_norm1 = nn.LayerNorm(embed_dim)
        self.layer_norm2 = nn.LayerNorm(embed_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
        
        # Scale factor for attention
        self.scale = math.sqrt(self.head_dim)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through attention block
        
        Args:
            x: Input tensor [batch_size, seq_len, embed_dim]
            mask: Optional attention mask
            
        Returns:
            Output tensor [batch_size, seq_len, embed_dim]
        """
        batch_size, seq_len, embed_dim = x.size()
        
        # Residual connection
        residual = x
        
        # Layer normalization
        x = self.layer_norm1(x)
        
        # Linear projections
        Q = self.q_linear(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_linear(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_linear(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        attention_output = torch.matmul(attention_weights, V)
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, embed_dim
        )
        
        # Output projection and residual
        attention_output = self.out_projection(attention_output)
        attention_output = self.dropout(attention_output)
        attention_output = residual + attention_output
        
        # Feed-forward with residual
        residual = attention_output
        attention_output = self.layer_norm2(attention_output)
        ffn_output = self.ffn(attention_output)
        output = residual + ffn_output
        
        return output


class AttentionTradingModel(nn.Module):
    """
    Advanced trading model with attention mechanisms
    Suitable for expert-level pattern recognition
    """
    
    def __init__(self,
                 input_dim: int,
                 output_dim: int = 3,
                 hidden_dim: int = 256,
                 num_attention_heads: int = 8,
                 num_attention_layers: int = 3,
                 sequence_length: int = 10,
                 dropout_rate: float = 0.2,
                 use_mps: bool = True):
        
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.sequence_length = sequence_length
        self.num_attention_layers = num_attention_layers
        
        # Input processing
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.input_dropout = nn.Dropout(dropout_rate)
        self.input_norm = nn.LayerNorm(hidden_dim)
        
        # Positional encoding for sequence data
        self.positional_encoding = PositionalEncoding(hidden_dim, sequence_length)
        
        # Attention layers
        self.attention_layers = nn.ModuleList([
            MultiHeadAttentionBlock(hidden_dim, num_attention_heads, dropout_rate)
            for _ in range(num_attention_layers)
        ])
        
        # Feature extraction from attention outputs
        self.feature_extractor = nn.Sequential(
            nn.Linear(hidden_dim * sequence_length, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
        )
        
        # Multiple output heads
        self.action_head = nn.Linear(hidden_dim // 2, output_dim)
        self.value_head = nn.Linear(hidden_dim // 2, 1)
        self.confidence_head = nn.Sequential(
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        self.volatility_head = nn.Linear(hidden_dim // 2, 1)  # Market volatility estimate
        
        # Device setup
        self.device = torch.device('mps' if (use_mps and torch.backends.mps.is_available()) else 'cpu')
        self.to(self.device)
        
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Initialized AttentionTradingModel on {self.device}")
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through attention model
        
        Args:
            x: Input tensor [batch_size, input_dim] or [batch_size, seq_len, input_dim]
            
        Returns:
            Dict with model outputs
        """
        batch_size = x.size(0)
        
        # Handle different input formats
        if x.dim() == 2:
            # [batch_size, input_dim] -> add sequence dimension
            x = x.unsqueeze(1).repeat(1, self.sequence_length, 1)
        elif x.dim() == 3:
            # [batch_size, seq_len, input_dim]
            if x.size(1) != self.sequence_length:
                raise ValueError(f"Expected sequence length {self.sequence_length}, got {x.size(1)}")
        
        # Input projection
        x = self.input_projection(x)
        x = self.input_dropout(x)
        x = self.input_norm(x)
        
        # Add positional encoding
        x = self.positional_encoding(x)
        
        # Apply attention layers
        for attention_layer in self.attention_layers:
            x = attention_layer(x)
        
        # Flatten sequence dimension
        x = x.contiguous().view(batch_size, -1)
        
        # Feature extraction
        features = self.feature_extractor(x)
        
        # Multiple outputs
        action_logits = self.action_head(features)
        state_value = self.value_head(features)
        confidence = self.confidence_head(features)
        volatility_estimate = F.softplus(self.volatility_head(features))  # Positive output
        
        return {
            'action_logits': action_logits,
            'state_value': state_value,
            'confidence': confidence,
            'volatility_estimate': volatility_estimate,
            'attention_features': features
        }
    
    def analyze_patterns(self, state_sequence: np.ndarray) -> Dict[str, Any]:
        """
        Analyze market patterns using attention mechanisms
        
        Args:
            state_sequence: Sequence of states [seq_len, input_dim]
            
        Returns:
            Pattern analysis results
        """
        self.eval()
        
        with torch.no_grad():
            # Convert to tensor
            state_tensor = torch.FloatTensor(state_sequence).unsqueeze(0).to(self.device)
            
            # Forward pass
            outputs = self.forward(state_tensor)
            
            # Calculate pattern strength metrics
            action_probs = F.softmax(outputs['action_logits'], dim=-1)
            action_entropy = -torch.sum(action_probs * torch.log(action_probs + 1e-8), dim=-1)
            
            # Pattern confidence based on multiple factors
            pattern_confidence = (
                outputs['confidence'] * 0.4 +
                (1 - action_entropy) * 0.3 +
                torch.sigmoid(outputs['state_value'].abs()) * 0.3
            )
            
            return {
                'recommended_action': torch.argmax(outputs['action_logits']).item(),
                'action_confidence': outputs['confidence'].item(),
                'pattern_confidence': pattern_confidence.item(),
                'market_volatility': outputs['volatility_estimate'].item(),
                'state_value': outputs['state_value'].item(),
                'action_probabilities': action_probs.cpu().numpy()[0].tolist()
            }
    
    def get_attention_weights(self, x: torch.Tensor, layer_index: int = -1) -> torch.Tensor:
        """
        Extract attention weights for interpretability
        
        Args:
            x: Input tensor
            layer_index: Which attention layer to extract from (-1 for last)
            
        Returns:
            Attention weights [batch_size, num_heads, seq_len, seq_len]
        """
        self.eval()
        
        if x.dim() == 2:
            x = x.unsqueeze(1).repeat(1, self.sequence_length, 1)
        
        # Input processing
        x = self.input_projection(x)
        x = self.input_norm(x)
        x = self.positional_encoding(x)
        
        # Forward through specified attention layer
        target_layer = self.attention_layers[layer_index]
        
        # We need to modify the attention layer to return weights
        # For simplicity, we'll do a manual forward pass for one layer
        batch_size, seq_len, embed_dim = x.size()
        num_heads = target_layer.num_heads
        head_dim = embed_dim // num_heads
        
        # Q, K projections
        Q = target_layer.q_linear(x).view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        K = target_layer.k_linear(x).view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        
        # Attention scores
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(head_dim)
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        return attention_weights
    
    def get_model_complexity(self) -> Dict[str, Any]:
        """Get model complexity metrics"""
        total_params = sum(p.numel() for p in self.parameters())
        attention_params = sum(p.numel() for layer in self.attention_layers for p in layer.parameters())
        
        return {
            'model_type': 'AttentionTradingModel',
            'total_parameters': total_params,
            'attention_parameters': attention_params,
            'attention_layers': self.num_attention_layers,
            'attention_heads': self.attention_layers[0].num_heads if self.attention_layers else 0,
            'sequence_length': self.sequence_length,
            'hidden_dimension': self.hidden_dim,
            'parameter_breakdown': {
                'attention': attention_params,
                'feature_extractor': sum(p.numel() for p in self.feature_extractor.parameters()),
                'output_heads': sum(p.numel() for p in self.action_head.parameters()) +
                               sum(p.numel() for p in self.value_head.parameters()) +
                               sum(p.numel() for p in self.confidence_head.parameters()) +
                               sum(p.numel() for p in self.volatility_head.parameters())
            }
        }


class PositionalEncoding(nn.Module):
    """
    Positional encoding for sequence data
    Adds temporal information to input sequences
    """
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input
        
        Args:
            x: Input tensor [seq_len, batch_size, d_model] or [batch_size, seq_len, d_model]
            
        Returns:
            Tensor with positional encoding added
        """
        if x.dim() == 3 and x.size(1) == self.pe.size(0):  # [batch_size, seq_len, d_model]
            x = x + self.pe.transpose(0, 1)[:, :x.size(1), :]
        else:
            # Assume [seq_len, batch_size, d_model]
            x = x + self.pe[:x.size(0), :]
        
        return x