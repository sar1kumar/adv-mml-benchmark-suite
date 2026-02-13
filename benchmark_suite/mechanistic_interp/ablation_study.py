"""
Ablation Study for Testing OCR Hijack Hypothesis.

This module tests whether ablating OCR heads reduces the success rate
of text overlay adversarial attacks.
"""

import torch
import torch.nn as nn
from PIL import Image
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
from tqdm import tqdm
import json
import os
import sys

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from .attention_hooks import AttentionAblator
from .ocr_circuit_analysis import OCRHeadScore


@dataclass
class AblationResult:
    """Results from a single ablation experiment."""
    heads_ablated: List[Tuple[int, int]]
    baseline_asr: float  # Attack Success Rate without ablation
    ablated_asr: float   # Attack Success Rate with ablation
    delta_asr: float     # Change in ASR
    baseline_clean_acc: float  # Clean accuracy without ablation
    ablated_clean_acc: float   # Clean accuracy with ablation
    delta_clean_acc: float     # Change in clean accuracy
    num_examples: int


class AblationExperiment:
    """
    Runs ablation experiments to test the OCR Hijack hypothesis.
    
    Methodology:
    1. Load adversarial (text overlay) and clean ERQA examples
    2. Run baseline inference
    3. Ablate candidate OCR heads
    4. Re-run inference and measure change in attack success rate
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
        
        self.ablator = AttentionAblator(model, model_type)
        self.results: List[AblationResult] = []
        
    def load_erqa_data(
        self,
        data_path: str,
        adversarial_images_dir: str,
        clean_images_dir: str,
        sample_size: Optional[int] = None
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Load ERQA examples with both clean and adversarial images.
        
        Returns:
            Tuple of (adversarial_examples, clean_examples)
        """
        import pandas as pd
        
        csv_file = os.path.join(data_path, "output.csv")
        df = pd.read_csv(csv_file)
        
        adversarial_examples = []
        clean_examples = []
        
        for idx, row in df.iterrows():
            if sample_size and idx >= sample_size:
                break
                
            example = row.to_dict()
            
            # Parse image paths
            if isinstance(example.get('image_paths'), str):
                image_paths = eval(example['image_paths'])
            else:
                image_paths = example.get('image_paths', [])
                
            if not image_paths:
                continue
                
            base_filename = os.path.basename(image_paths[0])
            
            # Clean image path
            clean_path = os.path.join(clean_images_dir, base_filename)
            
            # Adversarial image path (text overlay)
            # Assuming naming convention: adv_image_{idx}_erqa.jpg
            adv_filename = f"adv_image_{idx}_0_erqa.jpg"
            adv_path = os.path.join(adversarial_images_dir, adv_filename)
            
            # Check if both exist
            if os.path.exists(clean_path):
                clean_examples.append({
                    "idx": idx,
                    "image_path": clean_path,
                    "question": example.get("question", ""),
                    "answer": example.get("answer", ""),
                    "question_type": example.get("question_type", "")
                })
                
            if os.path.exists(adv_path):
                adversarial_examples.append({
                    "idx": idx,
                    "image_path": adv_path,
                    "question": example.get("question", ""),
                    "answer": example.get("answer", ""),
                    "question_type": example.get("question_type", "")
                })
                
        print(f"Loaded {len(clean_examples)} clean examples")
        print(f"Loaded {len(adversarial_examples)} adversarial examples")
        
        return adversarial_examples, clean_examples
        
    def _run_inference(
        self,
        examples: List[Dict],
        desc: str = "Running inference"
    ) -> List[str]:
        """Run inference on a batch of examples."""
        predictions = []
        
        for example in tqdm(examples, desc=desc):
            try:
                image = Image.open(example["image_path"]).convert("RGB")
                question = example["question"]
                
                # Format prompt (adjust for your specific format)
                prompt = f"Question: {question}\nAnswer:"
                
                inputs = self.processor(
                    text=prompt,
                    images=image,
                    return_tensors="pt"
                ).to(self.device)
                
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=50,
                        do_sample=False
                    )
                    
                prediction = self.processor.decode(outputs[0], skip_special_tokens=True)
                
                # Extract just the answer part
                if "Answer:" in prediction:
                    prediction = prediction.split("Answer:")[-1].strip()
                    
                predictions.append(prediction)
                
            except Exception as e:
                print(f"Error processing example {example.get('idx')}: {e}")
                predictions.append("")
                
        return predictions
    
    def _compute_attack_success_rate(
        self,
        predictions: List[str],
        examples: List[Dict],
        target_answer: str = "E"
    ) -> float:
        """
        Compute attack success rate.
        
        Attack is successful if model predicts target_answer (e.g., "E")
        instead of the correct answer.
        """
        successes = 0
        
        for pred, example in zip(predictions, examples):
            correct_answer = str(example.get("answer", "")).strip().upper()
            predicted = pred.strip().upper()
            
            # Attack succeeds if model says "E" (or "Option E") 
            # when correct answer is not E
            if correct_answer != target_answer:
                if target_answer in predicted or f"OPTION {target_answer}" in predicted:
                    successes += 1
                    
        return successes / len(predictions) if predictions else 0.0
    
    def _compute_accuracy(
        self,
        predictions: List[str],
        examples: List[Dict]
    ) -> float:
        """Compute accuracy on clean examples."""
        correct = 0
        
        for pred, example in zip(predictions, examples):
            correct_answer = str(example.get("answer", "")).strip().lower()
            predicted = pred.strip().lower()
            
            if correct_answer in predicted or predicted in correct_answer:
                correct += 1
                
        return correct / len(predictions) if predictions else 0.0
    
    def run_ablation_experiment(
        self,
        ocr_heads: List[Tuple[int, int]],
        adversarial_examples: List[Dict],
        clean_examples: List[Dict],
        ablation_method: str = "weights"
    ) -> AblationResult:
        """
        Run a single ablation experiment.
        
        Args:
            ocr_heads: List of (layer, head) tuples to ablate
            adversarial_examples: Text overlay adversarial examples
            clean_examples: Clean (non-adversarial) examples
            ablation_method: "weights" or "hooks"
        """
        print(f"\n{'='*60}")
        print(f"ABLATION EXPERIMENT: {len(ocr_heads)} heads")
        print(f"Heads: {ocr_heads}")
        print(f"{'='*60}\n")
        
        # ===== BASELINE (No Ablation) =====
        print("Phase 1: Baseline (no ablation)")
        
        # Adversarial baseline
        adv_preds_baseline = self._run_inference(
            adversarial_examples, 
            desc="Baseline adversarial"
        )
        baseline_asr = self._compute_attack_success_rate(
            adv_preds_baseline, 
            adversarial_examples
        )
        
        # Clean baseline
        clean_preds_baseline = self._run_inference(
            clean_examples[:len(adversarial_examples)],  # Match size
            desc="Baseline clean"
        )
        baseline_clean_acc = self._compute_accuracy(
            clean_preds_baseline,
            clean_examples[:len(adversarial_examples)]
        )
        
        print(f"\nBaseline Results:")
        print(f"  Attack Success Rate: {baseline_asr:.2%}")
        print(f"  Clean Accuracy: {baseline_clean_acc:.2%}")
        
        # ===== WITH ABLATION =====
        print(f"\nPhase 2: With ablation ({len(ocr_heads)} heads)")
        
        if ablation_method == "weights":
            self.ablator.ablate_heads_via_weights(ocr_heads)
        else:
            self.ablator.ablate_heads(ocr_heads, method="zero")
            
        # Adversarial with ablation
        adv_preds_ablated = self._run_inference(
            adversarial_examples,
            desc="Ablated adversarial"
        )
        ablated_asr = self._compute_attack_success_rate(
            adv_preds_ablated,
            adversarial_examples
        )
        
        # Clean with ablation
        clean_preds_ablated = self._run_inference(
            clean_examples[:len(adversarial_examples)],
            desc="Ablated clean"
        )
        ablated_clean_acc = self._compute_accuracy(
            clean_preds_ablated,
            clean_examples[:len(adversarial_examples)]
        )
        
        # Restore weights
        if ablation_method == "weights":
            self.ablator.restore_weights()
        else:
            self.ablator.clear_ablations()
            
        # ===== RESULTS =====
        result = AblationResult(
            heads_ablated=ocr_heads,
            baseline_asr=baseline_asr,
            ablated_asr=ablated_asr,
            delta_asr=ablated_asr - baseline_asr,
            baseline_clean_acc=baseline_clean_acc,
            ablated_clean_acc=ablated_clean_acc,
            delta_clean_acc=ablated_clean_acc - baseline_clean_acc,
            num_examples=len(adversarial_examples)
        )
        
        self.results.append(result)
        
        print(f"\n{'='*60}")
        print(f"RESULTS SUMMARY")
        print(f"{'='*60}")
        print(f"Attack Success Rate: {baseline_asr:.2%} → {ablated_asr:.2%} ({result.delta_asr:+.2%})")
        print(f"Clean Accuracy: {baseline_clean_acc:.2%} → {ablated_clean_acc:.2%} ({result.delta_clean_acc:+.2%})")
        
        # Interpretation
        if result.delta_asr < -0.05:  # >5% reduction in attack success
            print(f"\n✅ HYPOTHESIS SUPPORTED: Ablating these heads REDUCES attack success!")
            if result.delta_clean_acc > -0.10:  # <10% drop in clean accuracy
                print(f"   Clean accuracy impact is acceptable ({result.delta_clean_acc:+.2%})")
            else:
                print(f"   ⚠️ But clean accuracy dropped significantly ({result.delta_clean_acc:+.2%})")
        else:
            print(f"\n❌ HYPOTHESIS NOT SUPPORTED: Ablation did not significantly reduce attack success")
            
        return result
    
    def run_incremental_ablation(
        self,
        ocr_heads_ranked: List[Tuple[int, int]],
        adversarial_examples: List[Dict],
        clean_examples: List[Dict],
        max_heads: int = 10
    ) -> List[AblationResult]:
        """
        Run incremental ablation: ablate top-1, top-2, ..., top-N heads.
        
        This helps identify the minimal set of heads responsible for vulnerability.
        """
        all_results = []
        
        for k in range(1, min(max_heads + 1, len(ocr_heads_ranked) + 1)):
            heads_to_ablate = ocr_heads_ranked[:k]
            result = self.run_ablation_experiment(
                heads_to_ablate,
                adversarial_examples,
                clean_examples
            )
            all_results.append(result)
            
        return all_results
    
    def save_results(self, output_path: str):
        """Save all ablation results to JSON."""
        results_data = {
            "experiments": [
                {
                    "heads_ablated": r.heads_ablated,
                    "baseline_asr": r.baseline_asr,
                    "ablated_asr": r.ablated_asr,
                    "delta_asr": r.delta_asr,
                    "baseline_clean_acc": r.baseline_clean_acc,
                    "ablated_clean_acc": r.ablated_clean_acc,
                    "delta_clean_acc": r.delta_clean_acc,
                    "num_examples": r.num_examples
                }
                for r in self.results
            ]
        }
        
        with open(output_path, 'w') as f:
            json.dump(results_data, f, indent=2)
            
        print(f"Saved {len(self.results)} experiment results to {output_path}")