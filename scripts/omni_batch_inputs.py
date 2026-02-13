import os
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Tuple, Optional
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_root)

def convert_to_jpg_path(image_path: str) -> str:
    """Convert TIF/BMP file extensions to JPG"""
    lower_path = image_path.lower()
    if lower_path.endswith(('.tif', '.tiff', '.bmp')):
        # Replace the extension while preserving the path
        base_path = image_path.rsplit('.', 1)[0]
        return f"{base_path}.jpg"
    return image_path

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

def format_omni_prompt(example: Dict[str, Any]) -> str:
    """Format OmniMedVQA question with context and options if available"""
    prompt = "You are a medical expert. Please answer the following question about the medical image.\n\n"
    
    # Add dataset and modality information
    prompt += f"Dataset: {example['dataset']}\n"
    if "modality_type" in example:
        prompt += f"Modality: {example['modality_type']}\n"
    
    # Add question type and question
    prompt += f"Question Type: {example['question_type']}\n"
    prompt += f"Question: {example['question']}\n"
    
    # Add options if available
    options = []
    for opt in ['A', 'B', 'C', 'D']:
        option_key = f'option_{opt}'
        if option_key in example and example[option_key]:
            options.append(f"{opt}) {example[option_key]}")
    
    if options:
        prompt += "\nOptions:\n" + "\n".join(options) + "\n"
        prompt += "\nPlease select the correct option (A, B, C, or D). Don't add any other text or explanation. Please answer directly with only the letter of the correct option and nothing else."
    else:
        prompt += "\nPlease provide a clear and concise answer in few words based on the image."
    
    prompt += "\nAnswer: "
    return prompt

def prepare_omni_batch(data_path: str, output_dir: str, gcs_image_prefix: str,
                      access_type: str = "Open-access", sample_size: Optional[int] = None,
                      random_seed: int = 42) -> Tuple[str, str]:
    """
    Prepare batch requests for OmniMedVQA task.
    
    Args:
        data_path: Path to OmniMedVQA data directory
        output_dir: Directory to save batch files
        gcs_image_prefix: GCS prefix for image paths
        access_type: "Open-access" or "Restricted-access"
        sample_size: Optional number of examples to sample per dataset
        random_seed: Random seed for sampling
        
    Returns:
        Tuple[str, str]: Paths to the requests file and metadata file
    """
    qa_dir = os.path.join(data_path, "QA_information", access_type)
    if not os.path.exists(qa_dir):
        raise FileNotFoundError(f"QA information directory not found at {qa_dir}")
    
    # Load all JSON files from the specified access type directory
    all_data = []
    json_files = list(Path(qa_dir).glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in {qa_dir}")
    
    print(f"Found {len(json_files)} JSON files in {qa_dir}")
    
    for json_file in json_files:
        print(f"Processing {json_file.name}...")
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                dataset_data = json.load(f)
                if isinstance(dataset_data, dict):
                    if "questions" in dataset_data:
                        dataset_data = dataset_data["questions"]
                    else:
                        dataset_data = list(dataset_data.values())
                
                dataset_name = json_file.stem
                for item in dataset_data:
                    if "dataset" not in item:
                        item["dataset"] = dataset_name
                
                print(f"Loaded {len(dataset_data)} questions from {json_file.name}")
                all_data.extend(dataset_data)
        except Exception as e:
            print(f"Error reading {json_file.name}: {e}")
            continue
    
    if not all_data:
        raise ValueError("No data was loaded from any JSON files")
    
    # Sample data if requested
    if sample_size is not None:
        import random
        random.seed(random_seed)
        dataset_groups = {}
        for item in all_data:
            dataset = item["dataset"]
            if dataset not in dataset_groups:
                dataset_groups[dataset] = []
            dataset_groups[dataset].append(item)
        
        sampled_data = []
        for dataset, items in dataset_groups.items():
            if sample_size > len(items):
                print(f"Warning: Using all {len(items)} examples from {dataset}")
                sampled_data.extend(items)
            else:
                sampled_items = random.sample(items, sample_size)
                sampled_data.extend(sampled_items)
                print(f"Sampled {sample_size} examples from {dataset}")
        all_data = sampled_data
    
    print(f"\nTotal questions to process: {len(all_data)}")
    
    # Prepare batch requests and metadata
    batch_requests = []
    metadata = []
    skipped = 0
    
    for item in all_data:
        try:
            # Get image path
            image_path = convert_to_jpg_path(item["image_path"])
            gcs_image_path = f"{gcs_image_prefix}/{image_path}"
            
            # Format prompt
            prompt = format_omni_prompt(item)
            
            # Create request
            request = format_gemini_request(prompt, gcs_image_path)
            batch_requests.append(request)
            
            # Store metadata
            metadata.append({
                "question_id": item["question_id"],
                "dataset": item["dataset"],
                "question_type": item["question_type"],
                "question": item["question"],
                "image_id": os.path.splitext(os.path.basename(item["image_path"]))[0],
                "gt_answer": item["gt_answer"],
                "options": {
                    "A": item.get("option_A", ""),
                    "B": item.get("option_B", ""),
                    "C": item.get("option_C", ""),
                    "D": item.get("option_D", "")
                },
                "modality_type": item.get("modality_type", "")
            })
            
        except Exception as e:
            print(f"Error processing question {item.get('question_id', 'unknown')}: {e}")
            skipped += 1
            continue
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate timestamp and file prefix
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sample_suffix = f"_sample{sample_size}" if sample_size else ""
    file_prefix = f"omnimed_vqa_{access_type}{sample_suffix}_{timestamp}"
    
    # Save files
    requests_file = os.path.join(output_dir, f"{file_prefix}_requests.jsonl")
    with open(requests_file, 'w') as f:
        for request in batch_requests:
            f.write(json.dumps(request) + '\n')
            
    metadata_file = os.path.join(output_dir, f"{file_prefix}_metadata.json")
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nBatch preparation complete:")
    print(f"Total examples processed: {len(all_data)}")
    print(f"Total requests generated: {len(batch_requests)}")
    print(f"Skipped examples: {skipped}")
    print(f"\nFiles saved:")
    print(f"- Batch requests: {requests_file}")
    print(f"- Metadata: {metadata_file}")
    
    return requests_file, metadata_file

def main():
    parser = argparse.ArgumentParser(description='Prepare OmniMedVQA batch input files for Gemini')
    parser.add_argument('--data-path', required=True, help='Path to OmniMedVQA data directory')
    parser.add_argument('--output-dir', default='batch_inputs', help='Directory to save batch input files')
    parser.add_argument('--gcs-prefix', required=True, help='GCS prefix for image paths (e.g., gs://bucket/path)')
    parser.add_argument('--access-type', default='Open-access', choices=['Open-access', 'Restricted-access'],
                      help='Dataset access type to process')
    parser.add_argument('--sample-size', type=int, help='Number of examples to sample per dataset (optional)')
    parser.add_argument('--random-seed', type=int, default=42, help='Random seed for sampling')
    
    args = parser.parse_args()
    
    try:
        requests_file, metadata_file = prepare_omni_batch(
            args.data_path,
            args.output_dir,
            args.gcs_prefix,
            args.access_type,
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
