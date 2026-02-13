import time
from google import genai
from google.genai.types import CreateBatchJobConfig, JobState, HttpOptions
from pathlib import Path
import argparse

def run_batch_prediction(
    input_jsonl: str,
    output_uri: str,
    model: str = "gemini-2.5-flash",
    location: str = "us-central1",
    project_id: str = "gen-lang-client-0625756871",
    wait_for_completion: bool = True
):
    """Run batch prediction for ERQA task.
    
    Args:
        input_jsonl: GCS path to input JSONL file
        output_uri: GCS path for output directory
        model: Model name or full path for tuned model
        location: GCP region
        project_id: Optional project ID for tuned models
        wait_for_completion: Whether to wait for job completion
    """
    # Initialize client
    client = genai.Client(vertexai=True, project=project_id, location=location)
    
    # Create batch job
    job = client.batches.create(
        model=model,
        src="gs://gsoc_benchmark_25/batch_inputs/erqa_requests_1755864781.jsonl",
        config=CreateBatchJobConfig(
            dest=output_uri,
        ),
    )
    
    print(f"\nBatch prediction job created:")
    print(f"Job name: {job.name}")
    print(f"Job state: {job.state}")
    
    if not wait_for_completion:
        return job
    
    # Wait for job completion
    completed_states = {
        JobState.JOB_STATE_SUCCEEDED,
        JobState.JOB_STATE_FAILED,
        JobState.JOB_STATE_CANCELLED,
        JobState.JOB_STATE_PAUSED,
    }
    
    print("\nMonitoring job progress...")
    while job.state not in completed_states:
        time.sleep(30)  # Check every 30 seconds
        job = client.batches.get(name=job.name)
        print(f"Job state: {job.state}")
    
    # Print final status
    print(f"\nJob completed with state: {job.state}")
    if job.state == JobState.JOB_STATE_SUCCEEDED:
        print(f"Results available at: {output_uri}")
    elif job.state == JobState.JOB_STATE_FAILED:
        print("Job failed. Check error messages in the Google Cloud Console.")
    
    return job

def main():
    parser = argparse.ArgumentParser(description='Run ERQA batch prediction using Gemini')
    parser.add_argument('--input-jsonl', required=True,
                       help='GCS path to input JSONL file (e.g., gs://bucket/erqa_batch.jsonl)')
    parser.add_argument('--output-uri', required=True,
                       help='GCS path for output directory (e.g., gs://bucket/batch_output/erqa/)')
    parser.add_argument('--model', default='gemini-2.5-flash',
                       help='Model name or full path for tuned model')
    parser.add_argument('--project-id',
                       help='Project ID (required for tuned models)')
    parser.add_argument('--location', default='us-central1',
                       help='GCP region')
    parser.add_argument('--no-wait', action='store_true',
                       help='Don\'t wait for job completion')
    
    args = parser.parse_args()
    
    try:
        job = run_batch_prediction(
            input_jsonl=args.input_jsonl,
            output_uri=args.output_uri,
            model=args.model,
            location=args.location,
            project_id=args.project_id,
            wait_for_completion=not args.no_wait
        )
        
        if job.state == JobState.JOB_STATE_SUCCEEDED:
            return 0
        return 1
        
    except Exception as e:
        print(f"Error: {e}")
        return 1

if __name__ == "__main__":
    main()