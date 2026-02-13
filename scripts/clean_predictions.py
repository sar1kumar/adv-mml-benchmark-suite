import json
import re
import os
import sys
from pathlib import Path

def extract_letter_answer(text):
    """Extract the letter answer from various formats.
    
    Handles cases like:
    - "A"
    - "A."
    - "A. blue"
    - "$\\boxed{A}$"
    - Long explanations containing "The final answer is $\\boxed{A}$"
    """
    # Try to find boxed answer pattern first
    boxed_match = re.search(r'\$\\boxed{([A-D])}\$', text)
    if boxed_match:
        return boxed_match.group(1)
    
    # Try to find letter at start followed by period or space
    letter_match = re.match(r'^([A-D])[.\s]', text)
    if letter_match:
        return letter_match.group(1)
    
    # Try to find single letter
    if text.strip() in ['A', 'B', 'C', 'D']:
        return text.strip()
    
    # If no match found, return None
    return None

def clean_predictions_file(input_file, output_file=None):
    """Clean and standardize predictions in a results file."""
    # Read input file
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    # Create output filename if not provided
    if output_file is None:
        input_path = Path(input_file)
        output_file = str(input_path.parent / f"{input_path.stem}_cleaned{input_path.suffix}")
    
    # Process predictions
    cleaned_count = 0
    total_count = len(data['predictions'])
    
    for prediction in data['predictions']:
        original_pred = prediction['model_prediction']
        cleaned_pred = extract_letter_answer(original_pred)
        
        if cleaned_pred:
            prediction['model_prediction'] = cleaned_pred
            cleaned_count += 1
        else:
            print(f"Warning: Could not clean prediction: {original_pred}")
    
    # Save cleaned data
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"Processed {total_count} predictions")
    print(f"Successfully cleaned {cleaned_count} predictions")
    print(f"Failed to clean {total_count - cleaned_count} predictions")
    print(f"Saved cleaned predictions to: {output_file}")
    
    return output_file

def main():
    if len(sys.argv) < 2:
        print("Usage: python clean_predictions.py <prediction_file1> [prediction_file2 ...]")
        print("Example: python clean_predictions.py results/erqa_predictions_sample1.json")
        sys.exit(1)
    
    # Process each input file provided as command-line argument
    for file_path in sys.argv[1:]:
        if not os.path.exists(file_path):
            print(f"Error: File not found: {file_path}")
            continue
            
        print(f"\nProcessing: {file_path}")
        clean_predictions_file(file_path)

if __name__ == "__main__":
    main() 