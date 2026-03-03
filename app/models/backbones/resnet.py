"""
ResNet backbone for feature extraction.
Supports ResNet-18, ResNet-34, ResNet-50, ResNet-101, and ResNet-152.
"""

import torch
import torch.nn as nn
from torchvision.models import resnet18, resnet34, resnet50, resnet101, resnet152
from typing import Dict, List, Optional


class ResNetBackbone(nn.Module):
    """
    ResNet backbone for extracting multi-scale features from images.
    
    Args:
        model_name: ResNet variant ('resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152')
        pretrained: Whether to use ImageNet pretrained weights
        freeze_bn: Whether to freeze batch normalization layers
        output_stride: Output stride for dilated convolutions (8 or 16)
        features_only: If True, returns multi-scale features; if False, returns final feature map only
    """
    
    def __init__(
        self,
        model_name: str = 'resnet50',
        pretrained: bool = True,
        freeze_bn: bool = False,
        output_stride: int = 16,
        features_only: bool = False
    ):
        super(ResNetBackbone, self).__init__()
        
        self.model_name = model_name
        self.features_only = features_only
        
        # Load the appropriate ResNet model
        resnet_models = {
            'resnet18': resnet18,
            'resnet34': resnet34,
            'resnet50': resnet50,
            'resnet101': resnet101,
            'resnet152': resnet152,
        }
        
        if model_name not in resnet_models:
            raise ValueError(f"Unknown model: {model_name}. Choose from {list(resnet_models.keys())}")
        
        # Load base model
        base_model = resnet_models[model_name](pretrained=pretrained)
        
        # Extract layers
        self.conv1 = base_model.conv1      # 7x7 conv, stride 2
        self.bn1 = base_model.bn1
        self.relu = base_model.relu
        self.maxpool = base_model.maxpool  # 3x3 maxpool, stride 2
        
        self.layer1 = base_model.layer1    # ResNet blocks (no stride)
        self.layer2 = base_model.layer2    # ResNet blocks (stride 2)
        self.layer3 = base_model.layer3    # ResNet blocks (stride 2)
        self.layer4 = base_model.layer4    # ResNet blocks (stride 2)
        
        # Feature dimensions for each layer
        self.feature_channels = self._get_feature_channels(model_name)
        
        # Freeze batch normalization if requested
        if freeze_bn:
            self._freeze_bn()
    
    def _get_feature_channels(self, model_name: str) -> Dict[str, int]:
        """Get the number of channels for each feature level."""
        if model_name in ['resnet18', 'resnet34']:
            return {
                'layer1': 64,
                'layer2': 128,
                'layer3': 256,
                'layer4': 512,
            }
        else:  # resnet50, resnet101, resnet152
            return {
                'layer1': 256,
                'layer2': 512,
                'layer3': 1024,
                'layer4': 2048,
            }
    
    def _freeze_bn(self):
        """Freeze all batch normalization layers."""
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through ResNet backbone.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
        
        Returns:
            If features_only=True: Dictionary with multi-scale features
            If features_only=False: Dictionary with final feature map only
        """
        # Stem
        x = self.conv1(x)       # stride 2
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)     # stride 2
        
        # ResNet blocks
        c1 = self.layer1(x)     # 1/4 resolution
        c2 = self.layer2(c1)    # 1/8 resolution
        c3 = self.layer3(c2)    # 1/16 resolution
        c4 = self.layer4(c3)    # 1/32 resolution
        
        if self.features_only:
            # Return multi-scale features for tasks like FPN
            return {
                'layer1': c1,
                'layer2': c2,
                'layer3': c3,
                'layer4': c4,
            }
        else:
            # Return only the final feature map
            return {
                'features': c4,
                'channels': self.feature_channels['layer4']
            }
    
    def get_output_channels(self) -> int:
        """Get the number of output channels from the backbone."""
        return self.feature_channels['layer4']


def build_resnet_backbone(config: Optional[Dict] = None) -> ResNetBackbone:
    """
    Factory function to build ResNet backbone from config.
    
    Args:
        config: Configuration dictionary with keys:
            - model_name: ResNet variant
            - pretrained: Whether to use pretrained weights
            - freeze_bn: Whether to freeze batch norm
            - features_only: Whether to return multi-scale features
    
    Returns:
        ResNetBackbone instance
    """
    if config is None:
        config = {}
    
    return ResNetBackbone(
        model_name=config.get('model_name', 'resnet50'),
        pretrained=config.get('pretrained', True),
        freeze_bn=config.get('freeze_bn', False),
        features_only=config.get('features_only', False)
    )
