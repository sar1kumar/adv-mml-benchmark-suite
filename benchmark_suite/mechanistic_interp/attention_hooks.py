"""
PyTorch hooks for extracting and manipulating attention patterns in VLMs.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
import numpy as np


@dataclass
class AttentionInfo:
    """Container for attention information from a single layer."""
    layer_idx: int
    attention_weights: torch.Tensor  # [batch, heads, seq, seq]
    keys: Optional[torch.Tensor] = None
    queries: Optional[torch.Tensor] = None
    values: Optional[torch.Tensor] = None


class AttentionExtractor:
    """
    Extract attention patterns from transformer models using forward hooks.
    
    Compatible with HuggingFace models (PaliGemma, LLaVA, etc.)
    """
    
    def __init__(self, model: nn.Module, model_type: str = "paligemma"):
        self.model = model
        self.model_type = model_type
        self.attention_cache: Dict[int, AttentionInfo] = {}
        self.hooks: List[torch.utils.hooks.RemovableHandle] = []
        
    def _get_attention_layers(self) -> List[Tuple[int, nn.Module]]:
        """Get list of attention layers based on model architecture."""
        layers = []
        
        if self.model_type == "paligemma":
            # PaliGemma uses Gemma architecture for language model
            if hasattr(self.model, 'language_model'):
                lm = self.model.language_model
                if hasattr(lm, 'model') and hasattr(lm.model, 'layers'):
                    for idx, layer in enumerate(lm.model.layers):
                        if hasattr(layer, 'self_attn'):
                            layers.append((idx, layer.self_attn))
            # Also check vision encoder
            if hasattr(self.model, 'vision_tower'):
                vt = self.model.vision_tower
                if hasattr(vt, 'vision_model') and hasattr(vt.vision_model, 'encoder'):
                    for idx, layer in enumerate(vt.vision_model.encoder.layers):
                        if hasattr(layer, 'self_attn'):
                            layers.append((idx + 1000, layer.self_attn))  # Offset for vision
                            
        elif self.model_type == "llava":
            # LLaVA architecture
            if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
                for idx, layer in enumerate(self.model.model.layers):
                    if hasattr(layer, 'self_attn'):
                        layers.append((idx, layer.self_attn))
                        
        elif self.model_type == "generic":
            # Try common patterns
            for name, module in self.model.named_modules():
                if 'self_attn' in name or 'attention' in name:
                    if hasattr(module, 'forward'):
                        idx = len(layers)
                        layers.append((idx, module))
                        
        return layers
    
    def _create_attention_hook(self, layer_idx: int) -> Callable:
        """Create a forward hook that captures attention weights."""
        def hook(module, input, output):
            # Handle different output formats
            if isinstance(output, tuple):
                # Most HF models return (hidden_states, attention_weights, ...)
                if len(output) >= 2 and output[1] is not None:
                    attn_weights = output[1]
                else:
                    # Try to get from module's internal state
                    attn_weights = getattr(module, '_attention_weights', None)
            else:
                attn_weights = getattr(module, '_attention_weights', None)
                
            if attn_weights is not None:
                self.attention_cache[layer_idx] = AttentionInfo(
                    layer_idx=layer_idx,
                    attention_weights=attn_weights.detach().cpu()
                )
        return hook
    
    def register_hooks(self, layer_indices: Optional[List[int]] = None):
        """Register forward hooks on attention layers."""
        self.clear_hooks()
        layers = self._get_attention_layers()
        
        for idx, attn_module in layers:
            if layer_indices is None or idx in layer_indices:
                hook = attn_module.register_forward_hook(
                    self._create_attention_hook(idx)
                )
                self.hooks.append(hook)
                
        print(f"Registered {len(self.hooks)} attention hooks")
        
    def clear_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.attention_cache = {}
        
    def get_attention_patterns(self) -> Dict[int, AttentionInfo]:
        """Return cached attention patterns from last forward pass."""
        return self.attention_cache
    
    def __del__(self):
        self.clear_hooks()


class AttentionAblator:
    """
    Ablate (zero out or mean-replace) specific attention heads during inference.
    
    This is used to test the causal role of specific heads in model behavior.
    """
    
    def __init__(self, model: nn.Module, model_type: str = "paligemma"):
        self.model = model
        self.model_type = model_type
        self.hooks: List[torch.utils.hooks.RemovableHandle] = []
        self.original_weights: Dict[Tuple[int, int], torch.Tensor] = {}
        
    def _get_layer_module(self, layer_idx: int) -> Optional[nn.Module]:
        """Get the attention module for a specific layer."""
        if self.model_type == "paligemma":
            if hasattr(self.model, 'language_model'):
                lm = self.model.language_model
                if hasattr(lm, 'model') and hasattr(lm.model, 'layers'):
                    if layer_idx < len(lm.model.layers):
                        return lm.model.layers[layer_idx].self_attn
        elif self.model_type == "llava":
            if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
                if layer_idx < len(self.model.model.layers):
                    return self.model.model.layers[layer_idx].self_attn
        return None
    
    def _create_ablation_hook(
        self, 
        layer_idx: int, 
        head_idx: int,
        method: str = "zero"
    ) -> Callable:
        """
        Create a hook that ablates a specific attention head.
        
        Methods:
        - "zero": Set head output to zero
        - "mean": Replace with mean activation (requires pre-computed mean)
        """
        def hook(module, input, output):
            if isinstance(output, tuple):
                hidden_states = output[0]
            else:
                hidden_states = output
                
            # Get head dimension
            if hasattr(module, 'num_heads'):
                num_heads = module.num_heads
            elif hasattr(module, 'config'):
                num_heads = module.config.num_attention_heads
            else:
                num_heads = 32  # Default for many models
                
            head_dim = hidden_states.shape[-1] // num_heads
            
            # Zero out the specific head's contribution
            start_idx = head_idx * head_dim
            end_idx = (head_idx + 1) * head_dim
            
            if method == "zero":
                hidden_states[:, :, start_idx:end_idx] = 0
            elif method == "mean":
                # Replace with mean (you'd need to pre-compute this)
                mean_val = hidden_states[:, :, start_idx:end_idx].mean()
                hidden_states[:, :, start_idx:end_idx] = mean_val
                
            if isinstance(output, tuple):
                return (hidden_states,) + output[1:]
            return hidden_states
            
        return hook
    
    def ablate_heads(
        self, 
        heads_to_ablate: List[Tuple[int, int]],
        method: str = "zero"
    ):
        """
        Ablate specific attention heads.
        
        Args:
            heads_to_ablate: List of (layer_idx, head_idx) tuples
            method: "zero" or "mean"
        """
        self.clear_ablations()
        
        for layer_idx, head_idx in heads_to_ablate:
            attn_module = self._get_layer_module(layer_idx)
            if attn_module is not None:
                hook = attn_module.register_forward_hook(
                    self._create_ablation_hook(layer_idx, head_idx, method)
                )
                self.hooks.append(hook)
                print(f"Ablating Layer {layer_idx}, Head {head_idx}")
            else:
                print(f"Warning: Could not find layer {layer_idx}")
                
    def ablate_heads_via_weights(
        self, 
        heads_to_ablate: List[Tuple[int, int]]
    ):
        """
        Ablate heads by directly zeroing their output projection weights.
        
        This is more reliable than hooks for some architectures.
        """
        for layer_idx, head_idx in heads_to_ablate:
            attn_module = self._get_layer_module(layer_idx)
            if attn_module is None:
                continue
                
            # Find output projection
            if hasattr(attn_module, 'o_proj'):
                o_proj = attn_module.o_proj
            elif hasattr(attn_module, 'out_proj'):
                o_proj = attn_module.out_proj
            else:
                print(f"Warning: Cannot find output projection for layer {layer_idx}")
                continue
                
            # Get head dimension
            hidden_size = o_proj.weight.shape[0]
            if hasattr(attn_module, 'num_heads'):
                num_heads = attn_module.num_heads
            else:
                num_heads = 32  # Default
            head_dim = hidden_size // num_heads
            
            # Backup and zero weights
            start_idx = head_idx * head_dim
            end_idx = (head_idx + 1) * head_dim
            
            key = (layer_idx, head_idx)
            self.original_weights[key] = o_proj.weight.data[:, start_idx:end_idx].clone()
            o_proj.weight.data[:, start_idx:end_idx] = 0
            
            print(f"Zeroed weights for Layer {layer_idx}, Head {head_idx}")
            
    def restore_weights(self):
        """Restore original weights after weight-based ablation."""
        for (layer_idx, head_idx), original in self.original_weights.items():
            attn_module = self._get_layer_module(layer_idx)
            if attn_module is None:
                continue
                
            if hasattr(attn_module, 'o_proj'):
                o_proj = attn_module.o_proj
            elif hasattr(attn_module, 'out_proj'):
                o_proj = attn_module.out_proj
            else:
                continue
                
            hidden_size = o_proj.weight.shape[0]
            num_heads = getattr(attn_module, 'num_heads', 32)
            head_dim = hidden_size // num_heads
            
            start_idx = head_idx * head_dim
            end_idx = (head_idx + 1) * head_dim
            o_proj.weight.data[:, start_idx:end_idx] = original
            
        self.original_weights = {}
        print("Restored all weights")
        
    def clear_ablations(self):
        """Remove all ablation hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        
    def __del__(self):
        self.clear_ablations()
        self.restore_weights()