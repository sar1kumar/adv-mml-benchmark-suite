#!/usr/bin/env python3
"""
Jupyter-friendly function to evaluate ERQA batch results from JSONL files.
This function extracts the evaluation logic from the ERQA task class.
"""

import os
import json
import re
import pandas as pd
from typing import Dict, List, Any, Tuple
from datetime import datetime
import numpy as np


def extract_image_key(filename: str) -> str:
    """Extract the key from both normal and adversarial image filenames."""
    # Remove extension first
    base_name = os.path.splitext(filename)[0]
    
    # Handle adversarial files: adv_image_69_0_erqa.jpg -> "69_0"
    if base_name.startswith("adv_image_"):
        # Remove "adv_image_" prefix and "_erqa" suffix
        key_part = base_name.replace("adv_image_", "")
        if key_part.endswith("_erqa"):
            key_part = key_part[:-5]  # Remove "_erqa"
        return key_part
    
    # Handle normal files: image_0_0.jpg -> "0_0"
    elif base_name.startswith("image_"):
        return base_name.replace("image_", "")
    
    # Fallback: try to extract numbers from any filename
    else:
        # Look for pattern like "number_number" in the filename
        match = re.search(r'(\d+_\d+)', base_name)
        if match:
            return match.group(1)
        
        # If no pattern found, try to extract just the first number
        match = re.search(r'(\d+)', base_name)
        if match:
            return match.group(1)
    
    return None


def load_erqa_data(data_path: str, sample_size: int = None, random_seed: int = 42) -> List[Dict[str, Any]]:
    """Load ERQA dataset from CSV file and images folder."""
    csv_file = os.path.join(data_path, "output.csv")
    images_dir = os.path.join(data_path, "images")
    
    if not os.path.exists(csv_file):
        raise FileNotFoundError(f"ERQA CSV data not found at {csv_file}")
    if not os.path.exists(images_dir):
        raise FileNotFoundError(f"ERQA images directory not found at {images_dir}")
    
    print(f"Loading ERQA dataset from {csv_file}...")
    
    # Read the CSV file
    df = pd.read_csv(csv_file)
    
    # Convert DataFrame to list of dicts
    all_data = []
    for _, row in df.iterrows():
        try:
            # Convert row to dict
            item = row.to_dict()
            
            # Convert string representation of lists back to actual lists
            if isinstance(item['image_paths'], str):
                image_paths = eval(item['image_paths'])
            else:
                image_paths = item['image_paths']
            
            if isinstance(item['visual_indices'], str):
                item['visual_indices'] = eval(item['visual_indices'])
            
            if isinstance(item['question_type'], str):
                item['question_type'] = eval(item['question_type'])[0]
            
            item['image_paths'] = [os.path.join(images_dir, img_path) for img_path in image_paths]
            all_data.append(item)
            
        except Exception as e:
            print(f"Error processing row: {e}")
            continue
    
    if not all_data:
        raise ValueError("No data was loaded from the CSV file")
    
    print(f"Total questions loaded: {len(all_data)}")
    
    # Apply sampling if specified
    if sample_size is not None:
        import random
        random.seed(random_seed)
        if sample_size < len(all_data):
            all_data = random.sample(all_data, sample_size)
            print(f"Sampled {sample_size} examples")
    
    return all_data


def compute_accuracy(predictions: List[str], targets: List[str]) -> float:
    """Compute accuracy metric."""
    if len(predictions) != len(targets):
        raise ValueError("Predictions and targets must have same length")
    
    correct = 0
    for pred, target in zip(predictions, targets):
        # Normalize strings for comparison
        pred_clean = str(pred).strip().lower()
        target_clean = str(target).strip().lower()
        
        if pred_clean == target_clean:
            correct += 1
        # Also check if prediction contains the target answer
        elif target_clean in pred_clean:
            correct += 1
    
    return correct / len(predictions) if len(predictions) > 0 else 0.0


def compute_metrics_by_question_type(predictions: List[str], targets: List[str], 
                                   question_types: List[str]) -> Dict[str, float]:
    """Compute metrics overall and per question type."""
    metrics = {}
    
    # Overall accuracy
    overall_accuracy = compute_accuracy(predictions, targets)
    metrics["accuracy"] = overall_accuracy
    
    # Per question type accuracy
    unique_types = set(question_types)
    for q_type in unique_types:
        type_indices = [i for i, qt in enumerate(question_types) if qt == q_type]
        type_preds = [predictions[i] for i in type_indices]
        type_targets = [targets[i] for i in type_indices]
        
        if type_preds:  # Only compute if we have predictions for this type
            type_accuracy = compute_accuracy(type_preds, type_targets)
            metrics[f"{q_type}_accuracy"] = type_accuracy
            metrics[f"{q_type}_count"] = len(type_preds)
    
    return metrics


def evaluate_erqa_batch_jsonl(batch_results_path: str, 
                             erqa_data_path: str,
                             sample_size: int = None,
                             output_file: str = None,
                             verbose: bool = True) -> Dict[str, Any]:
    """
    Evaluate ERQA batch results from a JSONL file.
    
    Args:
        batch_results_path: Path to JSONL file with batch prediction results
        erqa_data_path: Path to ERQA dataset directory (containing output.csv and images/)
        sample_size: Optional sample size used (for matching data)
        output_file: Optional path to save detailed results
        verbose: Whether to print progress information
        
    Returns:
        Dictionary containing metrics and evaluation results
    """
    
    # Load ERQA ground truth data
    if verbose:
        print("Loading ERQA ground truth data...")
    data = load_erqa_data(erqa_data_path, sample_size=sample_size)
    
    # Create mapping from image keys to examples
    image_to_example = {}
    for idx, example in enumerate(data):
        image_paths = example.get("image_paths", [])
        if not isinstance(image_paths, list):
            image_paths = [image_paths]
        
        if image_paths:
            # Extract the base filename and use it as key
            primary_image = image_paths[0]
            image_filename = os.path.basename(primary_image)
            key = extract_image_key(image_filename)
            
            if key:
                image_to_example[key] = {
                    "index": idx,
                    "example": example,
                    "image_key": key,
                    "original_filename": image_filename
                }
    
    if verbose:
        print(f"Created mapping for {len(image_to_example)} examples")
        print(f"Sample mappings: {list(image_to_example.keys())[:5]}")
    
    # Load and parse batch results
    predictions_data = []
    with open(batch_results_path, 'r') as f:
        for line_num, line in enumerate(f):
            try:
                result = json.loads(line.strip())
                
                # Extract the text response from the batch result
                response_text = result.get('response', {}).get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text', '')
                
                # Try to extract image key from the request
                request = result.get('request', {})
                image_key = None
                extracted_filename = None
                
                # Look for image file references in the request
                if 'contents' in request:
                    for content in request['contents']:
                        if 'parts' in content and content['parts']:
                            for part in content['parts']:
                                if (part and 
                                    'file_data' in part and 
                                    part['file_data'] is not None and 
                                    isinstance(part['file_data'], dict) and
                                    'file_uri' in part['file_data']):
                                    file_uri = part['file_data']['file_uri']
                                    # Extract filename from file_uri
                                    extracted_filename = os.path.basename(file_uri)
                                    image_key = extract_image_key(extracted_filename)
                                    if image_key:
                                        break
                        if image_key:
                            break
                
                # If we couldn't extract image_key from request, use line number as fallback
                if not image_key:
                    if line_num < len(data):
                        example = data[line_num]
                        image_paths = example.get("image_paths", [])
                        if image_paths:
                            primary_image = image_paths[0] if isinstance(image_paths, list) else image_paths
                            filename = os.path.basename(primary_image)
                            image_key = extract_image_key(filename)
                
                predictions_data.append({
                    "line_num": line_num,
                    "image_key": image_key,
                    "prediction": response_text.strip(),
                    "extracted_filename": extracted_filename
                })
                
            except (json.JSONDecodeError, KeyError, IndexError) as e:
                if verbose:
                    print(f"Warning: Could not parse batch result line {line_num}: {e}")
                predictions_data.append({
                    "line_num": line_num,
                    "image_key": None,
                    "prediction": "",
                    "extracted_filename": None
                })
    
    if verbose:
        print(f"Parsed {len(predictions_data)} batch results")
        print(f"Sample extracted keys: {[p['image_key'] for p in predictions_data[:5]]}")
    
    # Map predictions to examples and collect data for metrics
    all_predictions = []
    all_targets = []
    all_question_types = []
    results_details = []
    matched_count = 0
    unmatched_keys = []
    
    for pred_data in predictions_data:
        image_key = pred_data["image_key"]
        prediction = pred_data["prediction"]
        line_num = pred_data["line_num"]
        extracted_filename = pred_data["extracted_filename"]
        
        # Try to find matching example
        example_data = None
        match_method = "none"
        
        if image_key and image_key in image_to_example:
            example_data = image_to_example[image_key]
            match_method = "image_key"
            matched_count += 1
        elif line_num < len(data):
            # Fallback: use line number to match
            example_data = {
                "index": line_num,
                "example": data[line_num],
                "image_key": f"line_{line_num}",
                "original_filename": "fallback"
            }
            match_method = "line_number"
            matched_count += 1
        else:
            unmatched_keys.append({
                "line_num": line_num,
                "image_key": image_key,
                "extracted_filename": extracted_filename
            })
        
        if example_data:
            example = example_data["example"]
            
            all_predictions.append(prediction)
            all_targets.append(example["answer"])
            all_question_types.append(example["question_type"])
            
            # Store detailed results
            result_entry = {
                "line_num": line_num,
                "image_key": example_data["image_key"],
                "extracted_filename": extracted_filename,
                "original_filename": example_data.get("original_filename"),
                "question_type": example["question_type"],
                "question": example["question"],
                "ground_truth": example["answer"],
                "model_prediction": prediction,
                "visual_indices": example.get("visual_indices", []),
                "matched_by": match_method,
                "correct": compute_accuracy([prediction], [example["answer"]]) > 0
            }
            results_details.append(result_entry)
    
    if verbose:
        print(f"Successfully matched {matched_count}/{len(predictions_data)} predictions to examples")
        if unmatched_keys:
            print(f"Unmatched keys sample: {unmatched_keys[:3]}")
    
    if not all_predictions:
        raise ValueError("No predictions could be matched to examples")
    
    # Compute metrics
    metrics = compute_metrics_by_question_type(all_predictions, all_targets, all_question_types)
    
    # Create results structure
    results = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "dataset": "ERQA",
            "batch_processing": True,
            "total_examples": len(all_predictions),
            "matched_examples": matched_count,
            "total_batch_results": len(predictions_data),
            "unmatched_count": len(unmatched_keys),
            "batch_results_file": batch_results_path,
            "erqa_data_path": erqa_data_path
        },
        "predictions": results_details,
        "metrics": metrics,
        "debug_info": {
            "sample_mapping_keys": list(image_to_example.keys())[:10],
            "sample_extracted_keys": [p['image_key'] for p in predictions_data[:10]],
            "unmatched_sample": unmatched_keys[:5] if unmatched_keys else []
        }
    }
    
    # Save detailed results if output file specified
    if output_file:
        os.makedirs(os.path.dirname(output_file), exist_ok=True) if os.path.dirname(output_file) else None
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        if verbose:
            print(f"Detailed results saved to {output_file}")
    
    if verbose:
        print(f"\n=== EVALUATION RESULTS ===")
        print(f"Overall Accuracy: {metrics['accuracy']:.4f}")
        print(f"Total Examples: {len(all_predictions)}")
        print(f"Matched Examples: {matched_count}")
        
        # Print per-question-type results
        print(f"\n=== Per Question Type Results ===")
        question_types = set(all_question_types)
        for q_type in sorted(question_types):
            if f"{q_type}_accuracy" in metrics:
                accuracy = metrics[f"{q_type}_accuracy"]
                count = metrics[f"{q_type}_count"]
                print(f"{q_type}: {accuracy:.4f} ({count} examples)")
    
    return {
        "total_predictions": len(results["predictions"]),
        "matched_examples": matched_count,
        "unmatched_examples": len(unmatched_keys),
        "results": results,
        **metrics
    }


# Jupyter-friendly wrapper function
def quick_evaluate_erqa_batch(batch_jsonl_path: str, erqa_data_path: str, sample_size: int = None):
    """
    Quick evaluation function for Jupyter notebooks.
    
    Usage:
        results = quick_evaluate_erqa_batch(
            batch_jsonl_path="path/to/batch_results.jsonl",
            erqa_data_path="path/to/erqa/dataset",
            sample_size=100
        )
        print(f"Accuracy: {results['accuracy']:.4f}")
    """
    return evaluate_erqa_batch_jsonl(
        batch_results_path=batch_jsonl_path,
        erqa_data_path=erqa_data_path,
        sample_size=sample_size,
        verbose=True
    )


if __name__ == "__main__":
    # Example usage
    results = evaluate_erqa_batch_jsonl(
        batch_results_path="results/batch_results.jsonl",
        erqa_data_path="data/erqa",
        sample_size=None,
        output_file="results/evaluation_results.json"
    )
    print(f"Final accuracy: {results['accuracy']:.4f}")
