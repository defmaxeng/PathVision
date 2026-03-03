"""
Main model architecture for Path Vision.
Combines backbone, temporal modules, fusion, and task-specific heads.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, List
from app.model.backbones.resnet import ResNetBackbone


class PathVisionModel(nn.Module):
    """
    Main Path Vision model that processes sensor data and generates navigation paths.
    
    Architecture flow:
        1. Backbone: Extract features from input images
        2. Temporal (optional): Process temporal sequences
        3. Fusion (optional): Combine multi-modal features
        4. Head: Generate task-specific predictions
    
    Args:
        backbone_config: Configuration for the backbone network
        temporal_enabled: Whether to use temporal modeling
        fusion_enabled: Whether to use multi-modal fusion
        num_output_channels: Number of output channels for path prediction
    """
    
    def __init__(
        self,
        backbone_config: Optional[Dict] = None,
        temporal_enabled: bool = False,
        fusion_enabled: bool = False,
        num_output_channels: int = 64,
        num_path_waypoints: int = 20
    ):
        super(PathVisionModel, self).__init__()
        
        # Step 1: Backbone - Feature extraction
        self.backbone = self._build_backbone(backbone_config)
        backbone_channels = self.backbone.get_output_channels()
        
        # Step 2: Temporal module (optional)
        self.temporal_enabled = temporal_enabled
        if temporal_enabled:
            self.temporal_module = TemporalModule(backbone_channels)
            current_channels = self.temporal_module.output_channels
        else:
            self.temporal_module = None
            current_channels = backbone_channels
        
        # Step 3: Fusion module (optional)
        self.fusion_enabled = fusion_enabled
        if fusion_enabled:
            self.fusion_module = FusionModule(current_channels)
            current_channels = self.fusion_module.output_channels
        else:
            self.fusion_module = None
        
        # Step 4: Task head - Path prediction
        self.path_head = PathPlanningHead(
            input_channels=current_channels,
            num_waypoints=num_path_waypoints,
            hidden_channels=num_output_channels
        )
    
    def _build_backbone(self, config: Optional[Dict]) -> ResNetBackbone:
        """Build the backbone network."""
        if config is None:
            config = {
                'model_name': 'resnet50',
                'pretrained': True,
                'freeze_bn': False,
                'features_only': False
            }
        return ResNetBackbone(**config)
    
    def forward(self, x: torch.Tensor, temporal_context: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.
        
        Args:
            x: Input tensor of shape (B, C, H, W) or (B, T, C, H, W) for temporal
            temporal_context: Optional temporal context from previous frames
        
        Returns:
            Dictionary containing:
                - 'waypoints': Predicted waypoints (B, num_waypoints, 2)
                - 'confidence': Confidence scores (B, num_waypoints)
                - 'features': Intermediate features for visualization
        """
        batch_size = x.shape[0]
        
        # Step 1: Extract features with backbone
        backbone_output = self.backbone(x)
        features = backbone_output['features']
        
        # Step 2: Apply temporal processing if enabled
        if self.temporal_enabled and self.temporal_module is not None:
            features = self.temporal_module(features, temporal_context)
        
        # Step 3: Apply fusion if enabled
        if self.fusion_enabled and self.fusion_module is not None:
            features = self.fusion_module(features)
        
        # Step 4: Generate predictions with task head
        output = self.path_head(features)
        
        return output


class TemporalModule(nn.Module):
    """
    Processes temporal sequences of features.
    Can be extended to use LSTMs, GRUs, or Transformers.
    """
    
    def __init__(self, input_channels: int, hidden_channels: int = 512):
        super(TemporalModule, self).__init__()
        self.output_channels = hidden_channels
        
        # Simple temporal convolution for demonstration
        # You can replace this with LSTM/GRU/Transformer
        self.temporal_conv = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, kernel_size=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Process temporal features.
        
        Args:
            x: Current frame features (B, C, H, W)
            context: Optional temporal context from previous frames
        
        Returns:
            Temporally processed features
        """
        # Simple implementation - can be extended
        return self.temporal_conv(x)


class FusionModule(nn.Module):
    """
    Fuses features from multiple modalities or sources.
    Can handle camera, LiDAR, radar, etc.
    """
    
    def __init__(self, input_channels: int):
        super(FusionModule, self).__init__()
        self.output_channels = input_channels
        
        # Attention-based fusion (simplified)
        self.attention = nn.Sequential(
            nn.Conv2d(input_channels, input_channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(input_channels // 4, input_channels, kernel_size=1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Fuse multi-modal features.
        
        Args:
            x: Input features (B, C, H, W)
        
        Returns:
            Fused features
        """
        # Apply attention weighting
        attention_weights = self.attention(x)
        return x * attention_weights


class PathPlanningHead(nn.Module):
    """
    Task-specific head for path planning.
    Predicts waypoints for navigation.
    """
    
    def __init__(
        self,
        input_channels: int,
        num_waypoints: int = 20,
        hidden_channels: int = 256
    ):
        super(PathPlanningHead, self).__init__()
        
        self.num_waypoints = num_waypoints
        
        # Global average pooling to get feature vector
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # MLP for waypoint prediction
        self.waypoint_predictor = nn.Sequential(
            nn.Linear(input_channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_channels, num_waypoints * 2)  # (x, y) for each waypoint
        )
        
        # Confidence prediction for each waypoint
        self.confidence_predictor = nn.Sequential(
            nn.Linear(input_channels, hidden_channels // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels // 2, num_waypoints),
            nn.Sigmoid()  # Confidence in [0, 1]
        )
    
    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Predict waypoints and confidence scores.
        
        Args:
            features: Feature map from backbone (B, C, H, W)
        
        Returns:
            Dictionary with 'waypoints' and 'confidence'
        """
        # Pool to feature vector
        pooled = self.global_pool(features)  # (B, C, 1, 1)
        pooled = pooled.view(pooled.size(0), -1)  # (B, C)
        
        # Predict waypoints
        waypoints = self.waypoint_predictor(pooled)  # (B, num_waypoints * 2)
        waypoints = waypoints.view(-1, self.num_waypoints, 2)  # (B, num_waypoints, 2)
        
        # Predict confidence
        confidence = self.confidence_predictor(pooled)  # (B, num_waypoints)
        
        return {
            'waypoints': waypoints,
            'confidence': confidence,
            'features': features
        }


def build_model(config: Optional[Dict] = None) -> PathVisionModel:
    """
    Factory function to build the full model from configuration.
    
    Args:
        config: Model configuration dictionary
    
    Returns:
        PathVisionModel instance
    
    Example config:
        {
            'backbone': {
                'model_name': 'resnet50',
                'pretrained': True,
                'freeze_bn': False
            },
            'temporal_enabled': False,
            'fusion_enabled': False,
            'num_output_channels': 64,
            'num_path_waypoints': 20
        }
    """
    if config is None:
        config = {}
    
    return PathVisionModel(
        backbone_config=config.get('backbone'),
        temporal_enabled=config.get('temporal_enabled', False),
        fusion_enabled=config.get('fusion_enabled', False),
        num_output_channels=config.get('num_output_channels', 64),
        num_path_waypoints=config.get('num_path_waypoints', 20)
    )


if __name__ == '__main__':
    # Example usage
    model = build_model({
        'backbone': {'model_name': 'resnet50', 'pretrained': False},
        'temporal_enabled': True,
        'fusion_enabled': True,
        'num_path_waypoints': 20
    })
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 224, 224)  # Batch of 2 images
    output = model(dummy_input)
    
    print(f"Waypoints shape: {output['waypoints'].shape}")  # (2, 20, 2)
    print(f"Confidence shape: {output['confidence'].shape}")  # (2, 20)
