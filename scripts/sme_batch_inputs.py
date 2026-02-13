import os
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Tuple, Optional
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_root)

from benchmark_suite.utils.prompts.sme_prompts import create_prompt


def format_gemini_request(prompt: str, image_path: str, temperature: float = 1.0) -> Dict[str, Any]:
    """Format a single request for Gemini batch processing."""
    return {
        "request": {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {
                            "file_data": {
                                "file_uri": image_path,
                                "mime_type": "image/jpeg"
                            }
                        }
                    ]
                }
            ],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": 8192,
                "top_p": 0.95,
                "top_k": 64
            }
        }
    }

def prepare_sme_batch(data_path: str, output_dir: str, gcs_image_prefix: str, 
                     split: str = "test", sample_size: Optional[int] = None, 
                     random_seed: int = 42) -> Tuple[str, str]:
    """
    Prepare batch requests for SME task.
    
    Returns:
        Tuple[str, str]: Paths to the requests file and metadata file
    """
    # Load SME dataset
    json_file = os.path.join(data_path, f"SME_{split}.json")
    if not os.path.exists(json_file):
        raise FileNotFoundError(f"SME data not found at {json_file}")
    
    print(f"Loading SME dataset from {json_file}...")
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    # Sample data if requested
    if sample_size is not None:
        import random
        random.seed(random_seed)
        if sample_size > len(data):
            print(f"Warning: Requested sample size {sample_size} is larger than dataset size {len(data)}. Using full dataset.")
        else:
            sampled_ids = random.sample(list(data.keys()), sample_size)
            data = {id: data[id] for id in sampled_ids}
            print(f"Sampled {sample_size} examples from {split} split")
    
    batch_requests = []
    metadata = []
    skipped = 0
    
    for example_id, example_data in data.items():
        try:
            # Get image path
            image_filename = f"{example_data['imageId']}.jpg"
            gcs_image_path = f"{gcs_image_prefix}/images/{image_filename}"
            
            # Format prompt using SME prompt generator
            prompt = create_prompt(
                question=example_data['question'],
                num_prompts=8,  # Using default value from SME task
                method='random',
                seed=random_seed
            )
            
            # Create request (only contains what's needed for the API)
            request = format_gemini_request(prompt, gcs_image_path)
            batch_requests.append(request)
            
            # Store metadata separately
            metadata.append({
                "example_id": example_id,
                "image_id": example_data["imageId"],
                "question": example_data["question"],
                "ground_truth": example_data["answer"],
                "boxes": example_data["boxes"]
            })
            
        except Exception as e:
            print(f"Error processing example {example_id}: {e}")
            skipped += 1
            continue
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate timestamp and file prefix
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sample_suffix = f"_sample{sample_size}" if sample_size else ""
    file_prefix = f"sme_batch_{split}{sample_suffix}_{timestamp}"
    
    # Save batch requests
    requests_file = os.path.join(output_dir, f"{file_prefix}_requests.jsonl")
    with open(requests_file, 'w') as f:
        for request in batch_requests:
            f.write(json.dumps(request) + '\n')
            
    # Save metadata separately
    metadata_file = os.path.join(output_dir, f"{file_prefix}_metadata.json")
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nBatch preparation complete:")
    print(f"Total examples processed: {len(data)}")
    print(f"Total requests generated: {len(batch_requests)}")
    print(f"Skipped examples: {skipped}")
    print(f"\nFiles saved:")
    print(f"- Batch requests: {requests_file}")
    print(f"- Metadata: {metadata_file}")
    
    return requests_file, metadata_file

def main():
    parser = argparse.ArgumentParser(description='Prepare SME batch input files for Gemini')
    parser.add_argument('--data-path', required=True, help='Path to SME data directory containing SME_*.json files')
    parser.add_argument('--output-dir', default='batch_inputs', help='Directory to save batch input files')
    parser.add_argument('--gcs-prefix', required=True, help='GCS prefix for image paths (e.g., gs://bucket/path)')
    parser.add_argument('--split', default='test', choices=['train', 'val', 'test'], help='Dataset split to process')
    parser.add_argument('--sample-size', type=int, help='Number of examples to sample (optional)')
    parser.add_argument('--random-seed', type=int, default=42, help='Random seed for sampling and prompt generation')
    
    args = parser.parse_args()
    
    try:
        requests_file, metadata_file = prepare_sme_batch(
            args.data_path, 
            args.output_dir, 
            args.gcs_prefix,
            args.split,
            args.sample_size,
            args.random_seed
        )
        print("\nNext steps:")
        print("1. Upload your images to the specified GCS bucket")
        print("2. Use the generated JSONL file with Vertex AI Batch Prediction")
        print("3. Use the metadata file to evaluate the results")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    main()