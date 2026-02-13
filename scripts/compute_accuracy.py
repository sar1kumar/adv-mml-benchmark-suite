import json
import sys
from pathlib import Path

def compute_accuracy(predictions_file: str) -> float:
    """
    Compute accuracy for a predictions file.
    
    Args:
        predictions_file: Path to the predictions JSON file
        
    Returns:
        float: Accuracy score
    """
    with open(predictions_file, 'r') as f:
        data = json.load(f)
    
    predictions = []
    references = []
    
    for item in data['predictions']:
        pred = item['model_prediction']
        ref = item['ground_truth']
        predictions.append(pred)
        references.append(ref)
    
    # Compute exact match accuracy
    correct = sum(1 for p, r in zip(predictions, references) 
                 if p.lower().strip() == r.lower().strip())
    accuracy = correct / len(predictions) if predictions else 0
    
    return accuracy, len(predictions), correct

def main():
    if len(sys.argv) < 2:
        print("Usage: python compute_accuracy.py <predictions_file>")
        print("Example: python compute_accuracy.py results/erqa_predictions_sample1_cleaned.json")
        sys.exit(1)
    
    predictions_file = sys.argv[1]
    if not Path(predictions_file).exists():
        print(f"Error: File not found: {predictions_file}")
        sys.exit(1)
    
    accuracy, total, correct = compute_accuracy(predictions_file)
    
    print(f"\nResults for: {predictions_file}")
    print(f"Total predictions: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {accuracy:.2%}")

if __name__ == "__main__":
    main() 