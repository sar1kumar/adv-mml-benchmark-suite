import gradio as gr
import json
import pandas as pd
import plotly.graph_objects as go
import os

# --- Configuration ---
# Get the absolute path of the directory where the script is located.
# This makes the script runnable from any location.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))

# --- File Paths ---
# Use filenames for the dropdown and map them to full paths
RESULT_FILES = {
    "Gemma3:27B": os.path.join(PROJECT_ROOT, 'results/erqa_predictions_sample400_20250628_161140.json'),
    "Gemini-2.0-Flash": os.path.join(PROJECT_ROOT, 'results/erqa_predictions_sample400_20250628_171838.json'),
    "Gemini-2.0-Flash-Lite": os.path.join(PROJECT_ROOT, 'results/erqa_predictions_sample400_20250630_131529.json'),
    "Gemini-2.5-Flash": os.path.join(PROJECT_ROOT, 'results/erqa_predictions_sample400_20250628_183251_cleaned.json'),
    "Gemini-2.5-Pro": os.path.join(PROJECT_ROOT, 'results/erqa_predictions_sample400_20250628_204031.json'),
}

DATA_PATH = os.path.join(PROJECT_ROOT, 'data/erqa')
IMAGE_DIR = os.path.join(DATA_PATH, 'images')
CSV_FILE = os.path.join(DATA_PATH, 'output.csv')

# --- Data Loading and Processing ---

def load_data_and_prep(results_file_path):
    """Loads all necessary data from a given results file."""
    try:
        with open(results_file_path, 'r') as f:
            results_data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        gr.Warning(f"Could not load or parse JSON file: {results_file_path}. Error: {e}")
        return None, None, None

    try:
        df = pd.read_csv(CSV_FILE)
    except FileNotFoundError:
        gr.Warning(f"Data CSV file not found at {CSV_FILE}")
        return results_data.get('predictions', []), results_data.get('metrics', {}), {}

    question_to_images = {}
    for _, row in df.iterrows():
        try:
            image_paths_str = row['image_paths']
            image_paths_list = eval(image_paths_str)
            full_image_paths = [os.path.join(IMAGE_DIR, path) for path in image_paths_list if os.path.exists(os.path.join(IMAGE_DIR, path))]
            question_to_images[row['question']] = full_image_paths
        except Exception:
            question_to_images[row['question']] = []

    return results_data.get('predictions', []), results_data.get('metrics', {}), question_to_images

# --- Plotting Function ---
def create_metrics_spider_chart(metrics_data):
    """Creates a spider chart for the accuracy metrics."""
    fig = go.Figure()
    if not metrics_data:
        gr.Warning("No metrics data found in the selected file.")
        return fig
        
    type_accuracies = {k.replace('_accuracy', '').replace('_', ' '): v for k, v in metrics_data.items() if k.endswith('_accuracy') and k != 'accuracy'}
    labels = list(type_accuracies.keys())
    values = list(type_accuracies.values())
    
    if labels:
        values += values[:1]
        labels += labels[:1]
        fig.add_trace(go.Scatterpolar(r=values, theta=labels, fill='toself', name='Accuracy'))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=True,
        title="Accuracy per Question Type"
    )
    return fig

# --- Gradio UI ---
css = ".correct { background-color: #198754 !important; } .incorrect { background-color: #dc3545 !important; }"

with gr.Blocks(theme=gr.themes.Soft(), title="ERQA Results Visualization", css=css) as demo:
    # State to hold the current data
    predictions_state = gr.State([])
    metrics_state = gr.State({})
    q_to_img_state = gr.State({})

    gr.Markdown("# ERQA Experiment Results Visualization")

    with gr.Row():
        file_dropdown = gr.Dropdown(
            choices=list(RESULT_FILES.keys()),
            value=list(RESULT_FILES.keys())[0],
            label="Select Results File"
        )

    with gr.Row():
        with gr.Column(scale=2):
            gr.Markdown("## Prediction Explorer")
            prediction_slider = gr.Slider(minimum=0, maximum=0, value=0, step=1, label="Select Prediction Index", interactive=True)
            image_gallery = gr.Gallery(label="Question Image(s)", height="auto", object_fit="contain")
            
        with gr.Column(scale=3):
            gr.Markdown("## Metrics Overview")
            spider_plot = gr.Plot()

    with gr.Row():
        with gr.Column():
            question_box = gr.Textbox(label="Question", lines=3, interactive=False)
            prompt_box = gr.Textbox(label="Full Prompt", lines=5, interactive=False)
        with gr.Column():
            q_type_box = gr.Textbox(label="Question Type", interactive=False)
            inference_time_box = gr.Textbox(label="Inference Time", interactive=False)
            with gr.Row():
                gt_box = gr.Textbox(label="Ground Truth", interactive=False)
                pred_box = gr.Textbox(label="Model Prediction", interactive=False)
            correct_label = gr.Textbox("Correct", label="Result", interactive=False, elem_classes=["correct"], visible=False)
            incorrect_label = gr.Textbox("Incorrect", label="Result", interactive=False, elem_classes=["incorrect"], visible=False)

    # --- UI Update Logic ---
    def get_prediction_details(index, predictions, q_to_img_map):
        """Retrieves all details for a specific prediction index."""
        index = int(index)
        if not predictions or index >= len(predictions):
            return [None, "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", gr.update(visible=False), gr.update(visible=False)]

        pred = predictions[index]
        question = pred['question']
        ground_truth = pred['ground_truth']
        model_prediction = pred['model_prediction']
        question_type = pred['question_type']
        prompt = pred['prompt']
        
        inference_time_ns = pred.get('time_metrics', {}).get('total_duration_ns', 0)
        inference_time_s = f"{inference_time_ns / 1_000_000_000:.4f} s"
        
        image_paths = q_to_img_map.get(question, [])
        is_correct = str(ground_truth) == str(model_prediction)
        
        if is_correct:
            return image_paths, question, ground_truth, model_prediction, question_type, prompt, inference_time_s, gr.update(visible=True), gr.update(visible=False)
        else:
            return image_paths, question, ground_truth, model_prediction, question_type, prompt, inference_time_s, gr.update(visible=False), gr.update(visible=True)

    def on_file_change(file_key):
        """Handles reloading data and updating the UI when a new file is selected."""
        file_path = RESULT_FILES[file_key]
        predictions, metrics, q_to_img_map = load_data_and_prep(file_path)
        
        new_max = len(predictions) - 1 if predictions else 0
        
        # Get details for the first prediction of the new file
        details = get_prediction_details(0, predictions, q_to_img_map)

        # Update spider plot, slider, and the detail view
        return (
            predictions, metrics, q_to_img_map,
            create_metrics_spider_chart(metrics),
            gr.update(maximum=new_max, value=0),
            *details
        )

    # Connect dropdown change to its handler
    outputs_list = [
        predictions_state, metrics_state, q_to_img_state, spider_plot, prediction_slider,
        image_gallery, question_box, gt_box, pred_box, q_type_box, prompt_box,
        inference_time_box, correct_label, incorrect_label
    ]
    file_dropdown.change(fn=on_file_change, inputs=file_dropdown, outputs=outputs_list)

    # Connect slider change to its handler
    slider_outputs = [
        image_gallery, question_box, gt_box, pred_box, q_type_box, prompt_box,
        inference_time_box, correct_label, incorrect_label
    ]
    prediction_slider.change(
        fn=get_prediction_details, 
        inputs=[prediction_slider, predictions_state, q_to_img_state], 
        outputs=slider_outputs
    )

    # Load initial data on app start
    demo.load(fn=on_file_change, inputs=file_dropdown, outputs=outputs_list)

if __name__ == "__main__":
    demo.launch(allowed_paths=['/home/skasarapu/repos/evals/gdm/mmb-suite/data/erqa/images'])