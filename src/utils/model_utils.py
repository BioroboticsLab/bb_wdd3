import torch 
import torch.nn as nn
import math
from copy import deepcopy
from src.models.model_temporal_cls import model_class
import torch.serialization
import numpy as np 

def load_pretrained_model(checkpoint_path, config, 
                          device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")):
    """Load a pretrained model for training or evaluation"""

    model = model_class(config['model'])(n_classes=config['model']['n_classes'],
                                    max_detections_per_cell=config['model']['max_detections_per_cell'], 
                                    grid_size=config['model']['grid_size'],
                                    transformer_heads=config['model']['transformer_heads'],
                                    transformer_layers=config['model']['transformer_layers'],
                                    self_attention=config['model']['self_attention'],
                                    cross_attention=config['model']['cross_attention'],
                                    dropout_rate=config['model']['dropout'],
                                    neck=config['model'].get('neck', False),
                                    neck_type=config['model'].get('neck_type', 'fpn'),
                                    sppelan=config['model'].get('sppelan', False),
                                    temporal_pos_encoding=config['model'].get('temporal_pos_encoding', False),
                                    norm=config['model'].get('norm', 'group')
                                    )
    
    print(f"Loading pretrained weights from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        # Comprehensive checkpoint format
        model.load_state_dict(checkpoint['model_state_dict'])
        print("Loaded model from checkpoint")
    else:
        # Simple model state dict
        model.load_state_dict(checkpoint)
        print("Loaded model from state dict")
    
    model = model.to(device)
    return model, checkpoint 


def de_parallel(model):
    """De-parallelize a model"""
    return model.module if hasattr(model, 'module') else model


def build_param_groups(model, weight_decay):
    """Split model params into two AdamW groups: one with weight decay,
    one without. Biases and norm-layer weights (BatchNorm3d in our R(2+1)D
    backbone, LayerNorm in the cross-attention heads) don't benefit from
    weight decay the way conv/linear weight matrices do -- this is standard
    across the YOLOv5/v9/Ultralytics/Mamba-YOLO lineage, not SGD-specific.

    Returns a list of two param-group dicts, ready to pass straight to an
    optimizer constructor in place of model.parameters().
    """
    norm_classes = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)
    # our BatchNorm (norm: batch) only shares the private base class, without this its weights would be decayed
    norm_classes += (nn.modules.batchnorm._BatchNorm,)

    decay, no_decay = [], []
    for module_name, module in model.named_modules():
        for param_name, param in module.named_parameters(recurse=False):
            if "bias" in param_name or param_name.endswith("_time_pos"):   # position encodings: no decay either
                no_decay.append(param)
            elif isinstance(module, norm_classes):
                no_decay.append(param)
            else:
                decay.append(param)

    return [
        {'params': decay, 'weight_decay': weight_decay},
        {'params': no_decay, 'weight_decay': 0.0},
    ]

class EMA:
    """Memory-efficient in-place EMA that doesn't duplicate the model"""
    def __init__(self, model, decay=0.9999, tau=2000, updates=0, device=None):
        """Initialize EMA with parameter-level shadow values"""
        self.model = model
        self.updates = updates
        self.decay = lambda x: decay * (1 - math.exp(-x / tau))  # decay exponential ramp
        self.device = device
        
        # Store shadow parameters instead of full model copy
        self.shadow = {}
        self.backup = {}
        self._register_shadow_params()
        
    def _register_shadow_params(self):
        """Initialize shadow parameters from current model"""
        model = de_parallel(self.model)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad and param.dtype.is_floating_point:
                    self.shadow[name] = param.data.clone()
        
    def update(self, model=None):
        """Update EMA parameters in-place"""
        if model is None:
            model = self.model
            
        self.updates += 1
        d = self.decay(self.updates)

        model = de_parallel(model)
        msd = model.state_dict()  # model state_dict
        
        with torch.no_grad():
            for k, v in msd.items():
                if k in self.shadow and v.dtype.is_floating_point:
                    self.shadow[k] = self.shadow[k] * d + v.detach() * (1 - d)

    def apply_shadow(self):
        """Swap model parameters with EMA shadow parameters for evaluation"""
        model = de_parallel(self.model)
        self.backup = {}
        
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow and param.requires_grad:
                    self.backup[name] = param.data.clone()
                    param.data.copy_(self.shadow[name])

    def restore(self):
        """Restore original model parameters after evaluation"""
        model = de_parallel(self.model)
        
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.backup and param.requires_grad:
                    param.data.copy_(self.backup[name])
            self.backup = {}

    def state_dict(self):
        return {
            'updates': self.updates,
            'shadow_params': self.shadow,
        }

    def load_state_dict(self, state_dict):
        self.updates = state_dict['updates']
        self.shadow = state_dict['shadow_params']