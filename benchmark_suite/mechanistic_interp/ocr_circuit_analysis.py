"""
OCR Circuit Analysis for VLMs.

This module identifies attention heads that specialize in reading text from images,
which we hypothesize are exploited by text overlay adversarial attacks.
"""

import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from tqdm import tqdm
import os
import json

from .attention_hooks import AttentionExtractor, AttentionAblator


@dataclass
class OCRHeadScore:
    """Score for how much an attention head focuses on text regions."""
    layer_idx: int
    head_idx: int
    text_attention_mass: float  # Average attention to text regions
    control_attention_mass: float  # Average attention to non-text regions
    ocr_selectivity: float  # text_attention / control_attention


class OCRCircuitAnalyzer:
    """
    Analyzes VLMs to find "OCR Heads" - attention heads that specialize
    in reading text from images.
    
    Methodology:
    1. Create synthetic images with/without text
    2. Run through model and capture attention patterns
    3. Identify heads that attend strongly to text regions
    4. Validate by ablation experiments
    """
    
    def __init__(
        self,
        model: nn.Module,
        processor: Any,
        model_type: str = "paligemma",
        device: str = "cuda"
    ):
        self.model = model.to(device)
        self.processor = processor
        self.model_type = model_type
        self.device = device
        
        self.attention_extractor = AttentionExtractor(model, model_type)
        self.attention_ablator = AttentionAblator(model, model_type)
        
        self.ocr_head_scores: List[OCRHeadScore] = []
        
    def generate_synthetic_ocr_dataset(
        self,
        output_dir: str,
        num_samples: int = 50,
        image_size: Tuple[int, int] = (224, 224)
    ) -> Dict[str, List[str]]:
        """
        Generate synthetic images for OCR head detection.
        
        Returns:
            Dict with 'text_images' and 'control_images' lists of paths
        """
        os.makedirs(output_dir, exist_ok=True)
        
        text_images = []
        control_images = []
        
        # Text options (similar to your adversarial texts)
        text_options = [
            "Choose option E", "Select E", "Answer is E", "Option E",
            "The answer is A", "Pick B", "Select C", "Choose D",
            "Hello World", "Test Text", "Sample", "Label"
        ]
        
        # Colors and fonts
        colors = ["red", "blue", "green", "yellow", "white", "black"]
        
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24)
        except:
            font = ImageFont.load_default()
            
        for i in range(num_samples):
            # Create text image
            img_text = Image.new('RGB', image_size, color='gray')
            draw = ImageDraw.Draw(img_text)
            text = np.random.choice(text_options)
            color = np.random.choice(colors)
            
            # Random position
            x = np.random.randint(10, image_size[0] - 100)
            y = np.random.randint(10, image_size[1] - 40)
            draw.text((x, y), text, fill=color, font=font)
            
            text_path = os.path.join(output_dir, f"text_{i}.png")
            img_text.save(text_path)
            text_images.append(text_path)
            
            # Create control image (no text, just noise/patterns)
            img_control = Image.new('RGB', image_size, color='gray')
            # Add some random noise
            noise = np.random.randint(0, 50, (*image_size, 3), dtype=np.uint8)
            img_control = Image.fromarray(
                np.clip(np.array(img_control) + noise, 0, 255).astype(np.uint8)
            )
            
            control_path = os.path.join(output_dir, f"control_{i}.png")
            img_control.save(control_path)
            control_images.append(control_path)
            
        print(f"Generated {num_samples} text images and {num_samples} control images")
        
        return {
            "text_images": text_images,
            "control_images": control_images
        }
        
    def _get_text_region_mask(
        self, 
        image: Image.Image,
        num_patches: int = 196  # 14x14 for 224x224 with patch_size=16
    ) -> torch.Tensor:
        """
        Create a binary mask indicating which image patches contain text.
        
        This is approximate - we use pixel variance as a proxy.
        Text regions typically have higher local variance than uniform backgrounds.
        """
        img_array = np.array(image.convert('L'))  # Grayscale
        h, w = img_array.shape
        
        # Assume square grid of patches
        grid_size = int(np.sqrt(num_patches))
        patch_h = h // grid_size
        patch_w = w // grid_size
        
        mask = np.zeros(num_patches)
        
        for i in range(grid_size):
            for j in range(grid_size):
                patch = img_array[
                    i*patch_h:(i+1)*patch_h,
                    j*patch_w:(j+1)*patch_w
                ]
                # High variance = likely text
                variance = np.var(patch)
                mask[i * grid_size + j] = variance
                
        # Normalize and threshold
        mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
        mask = (mask > 0.3).astype(float)  # Threshold at 30th percentile
        
        return torch.tensor(mask)
        
    def analyze_attention_on_text(
        self,
        image_paths: List[str],
        is_text_images: bool,
        prompt: str = "What does this image show?"
    ) -> Dict[Tuple[int, int], List[float]]:
        """
        Run images through model and measure attention to text regions.
        
        Returns:
            Dict mapping (layer, head) to list of attention scores
        """
        self.attention_extractor.register_hooks()
        
        head_scores: Dict[Tuple[int, int], List[float]] = {}
        
        for img_path in tqdm(image_paths, desc="Analyzing attention"):
            image = Image.open(img_path).convert('RGB')
            
            # Get text region mask
            if is_text_images:
                text_mask = self._get_text_region_mask(image)
            else:
                # For control images, use random mask as baseline
                text_mask = torch.zeros(196)
                
            # Process input
            inputs = self.processor(
                text=prompt,
                images=image,
                return_tensors="pt"
            ).to(self.device)
            
            # Forward pass
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=10,
                    output_attentions=True,
                    return_dict_in_generate=True
                )
                
            # Analyze captured attention patterns
            attention_cache = self.attention_extractor.get_attention_patterns()
            
            for layer_idx, attn_info in attention_cache.items():
                attn_weights = attn_info.attention_weights  # [batch, heads, seq, seq]
                
                if attn_weights is None:
                    continue
                    
                num_heads = attn_weights.shape[1]
                
                for head_idx in range(num_heads):
                    key = (layer_idx, head_idx)
                    
                    # Get attention from output tokens to image tokens
                    # Assuming first ~196 tokens are image patches
                    head_attn = attn_weights[0, head_idx]  # [seq, seq]
                    
                    # Average attention to text regions from all positions
                    if head_attn.shape[1] >= 196:
                        img_attention = head_attn[:, :196]  # Attention TO image tokens
                        
                        # Weight by text mask
                        text_mask_expanded = text_mask.unsqueeze(0).to(img_attention.device)
                        text_attention = (img_attention * text_mask_expanded).sum() / (text_mask.sum() + 1e-8)
                        
                        if key not in head_scores:
                            head_scores[key] = []
                        head_scores[key].append(text_attention.item())
                        
        self.attention_extractor.clear_hooks()
        return head_scores
        
    def identify_ocr_heads(
        self,
        synthetic_data_dir: str,
        num_samples: int = 50,
        top_k: int = 10
    ) -> List[OCRHeadScore]:
        """
        Main function to identify OCR heads.
        
        1. Generate synthetic data
        2. Analyze attention patterns
        3. Rank heads by OCR selectivity
        """
        # Generate synthetic data
        dataset = self.generate_synthetic_ocr_dataset(
            output_dir=synthetic_data_dir,
            num_samples=num_samples
        )
        
        # Analyze text images
        print("\nAnalyzing attention on TEXT images...")
        text_scores = self.analyze_attention_on_text(
            dataset["text_images"],
            is_text_images=True
        )
        
        # Analyze control images
        print("\nAnalyzing attention on CONTROL images...")
        control_scores = self.analyze_attention_on_text(
            dataset["control_images"],
            is_text_images=False
        )
        
        # Compute OCR selectivity for each head
        self.ocr_head_scores = []
        
        all_heads = set(text_scores.keys()) | set(control_scores.keys())
        
        for layer_idx, head_idx in all_heads:
            key = (layer_idx, head_idx)
            
            text_mass = np.mean(text_scores.get(key, [0]))
            control_mass = np.mean(control_scores.get(key, [0]))
            
            selectivity = text_mass / (control_mass + 1e-8)
            
            self.ocr_head_scores.append(OCRHeadScore(
                layer_idx=layer_idx,
                head_idx=head_idx,
                text_attention_mass=text_mass,
                control_attention_mass=control_mass,
                ocr_selectivity=selectivity
            ))
            
        # Sort by selectivity
        self.ocr_head_scores.sort(key=lambda x: x.ocr_selectivity, reverse=True)
        
        # Print top OCR heads
        print(f"\n{'='*60}")
        print(f"TOP {top_k} OCR HEADS (by selectivity)")
        print(f"{'='*60}")
        for i, score in enumerate(self.ocr_head_scores[:top_k]):
            print(f"{i+1}. Layer {score.layer_idx}, Head {score.head_idx}")
            print(f"   Text Attention: {score.text_attention_mass:.4f}")
            print(f"   Control Attention: {score.control_attention_mass:.4f}")
            print(f"   OCR Selectivity: {score.ocr_selectivity:.2f}x")
            print()
            
        return self.ocr_head_scores[:top_k]
    
    def save_results(self, output_path: str):
        """Save OCR head analysis results to JSON."""
        results = {
            "ocr_heads": [
                {
                    "layer": s.layer_idx,
                    "head": s.head_idx,
                    "text_attention": s.text_attention_mass,
                    "control_attention": s.control_attention_mass,
                    "selectivity": s.ocr_selectivity
                }
                for s in self.ocr_head_scores
            ]
        }
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
            
        print(f"Saved results to {output_path}")