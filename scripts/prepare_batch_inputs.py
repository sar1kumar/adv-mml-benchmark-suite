import os
import json
import pandas as pd
import argparse
from pathlib import Path
from typing import Dict, List, Any
from datetime import datetime

def format_gemini_request(prompt: str, image_paths: List[str], temperature: float = 1.0) -> Dict[str, Any]:
    """Format a single request for Gemini batch processing with multiple images."""
    # Create parts list with prompt and all images
    parts = [{"text": prompt}]
    for img_path in image_paths:
        parts.append({
            "file_data": {
                "file_uri": img_path,
                "mime_type": "image/jpeg"
            }
        })
    
    return {
        "request": {
            "contents": [
                {
                    "role": "user",
                    "parts": parts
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

def format_erqa_prompt(example: Dict[str, Any], image_idx: int = 0, total_images: int = 1) -> str:
    """Format ERQA question with context."""
    prompt = "You are a robotics expert. Please analyze the scene and answer the following question.\n\n"
    
    # Add question type
    prompt += f"Question Type: {example['question_type']}\n"
    
    # Add the main question
    prompt += f"Question: {example['question']}\n"
    
    # Add visual indices information if available
    if 'visual_indices' in example and example['visual_indices']:
        indices = example['visual_indices']
        if isinstance(indices, list):
            if len(indices) > 1:
                prompt += f"Focus on these parts of the images: {', '.join(map(str, indices))}\n"
            else:
                prompt += f"Focus on this part of the image: {indices[0]}\n"
    
    # Add temporal context for multiple images
    if total_images > 1:
        prompt += f"\nThis is image {image_idx + 1} of {total_images} in the sequence, showing different stages or viewpoints of the robotic scene.\n"
    
    prompt += "\nPlease answer with only the letter of the correct option (A, B, C, or D) and nothing else.\n"
    prompt += "Answer: "
    
    return prompt

def prepare_erqa_batch(data_path: str, output_dir: str, gcs_image_prefix: str) -> str:
    """Prepare batch requests for ERQA task."""
    # Load ERQA dataset
    csv_file = os.path.join(data_path, "output.csv")
    if not os.path.exists(csv_file):
        raise FileNotFoundError(f"ERQA CSV data not found at {csv_file}")
    
    print(f"Loading ERQA dataset from {csv_file}...")
    df = pd.read_csv(csv_file)
    
    batch_requests = []
    skipped = 0
    
    for idx, row in df.iterrows():
        try:
            # Convert string representation of lists back to actual lists
            if isinstance(row['image_paths'], str):
                image_paths = eval(row['image_paths'])
            else:
                image_paths = row['image_paths']
                
            if isinstance(row['visual_indices'], str):
                visual_indices = eval(row['visual_indices'])
            else:
                visual_indices = row['visual_indices']
                
            if isinstance(row['question_type'], str):
                question_type = eval(row['question_type'])[0]
            else:
                question_type = row['question_type']
            
            # Create example dict
            example = {
                'question_type': question_type,
                'question': row['question'],
                'visual_indices': visual_indices,
                'image_paths': image_paths
            }
            
            # Convert all local image paths to GCS paths
            gcs_image_paths = [
                f"{gcs_image_prefix}/images/{os.path.basename(img_path)}"
                for img_path in image_paths
            ]
            
            # Format prompt for all images
            prompt = format_erqa_prompt(example, total_images=len(image_paths))
            
            # Create single request with all images
            request = format_gemini_request(prompt, gcs_image_paths)
            batch_requests.append(request)
            
        except Exception as e:
            print(f"Error processing row {idx}: {e}")
            skipped += 1
            continue
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Save batch requests
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"erqa_batch_{timestamp}.jsonl")
    
    with open(output_file, 'w') as f:
        for request in batch_requests:
            f.write(json.dumps(request) + '\n')
    
    print(f"\nBatch preparation complete:")
    print(f"Total examples processed: {len(df)}")
    print(f"Total requests generated: {len(batch_requests)}")
    print(f"Skipped examples: {skipped}")
    print(f"\nBatch input file saved to: {output_file}")
    
    return output_file

def main():
    parser = argparse.ArgumentParser(description='Prepare ERQA batch input files for Gemini')
    parser.add_argument('--data-path', required=True, help='Path to ERQA data directory containing output.csv and images/')
    parser.add_argument('--output-dir', default='batch_inputs', help='Directory to save batch input files')
    parser.add_argument('--gcs-prefix', required=True, help='GCS prefix for image paths (e.g., gs://bucket/path)')
    
    args = parser.parse_args()
    
    try:
        output_file = prepare_erqa_batch(args.data_path, args.output_dir, args.gcs_prefix)
        print("\nNext steps:")
        print("1. Upload your images to the specified GCS bucket")
        print("2. Use the generated JSONL file with Vertex AI Batch Prediction")
        print("3. Process the results using the benchmark suite's evaluation tools")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    main()