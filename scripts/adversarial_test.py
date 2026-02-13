# Example usage
import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_root)
from benchmark_suite.adversarial.generators.siglip_ssa_generator import SigLIPEmbeddingGenerator, create_siglip_generator_config

# Create configuration
config = create_siglip_generator_config(
    epsilon=16/255,           # Perturbation magnitude
    attack_steps=500,         # Number of attack iterations
    attack_mode="attraction", # "repulsion" (push away) or "attraction" (pull toward target)
    image_size=224,
    force_cpu=True
)

# Initialize generator
generator = SigLIPEmbeddingGenerator(config)

# Generate adversarial image (repulsion mode - pushes away from original embedding)
adversarial_image_path = generator.generate_image_perturbation("image_0_0.jpg")

# Generate confusing target image
target_path = generator.generate_target_confusion_image(option_letter="E")

# Perform targeted attack toward specific target
targeted_adv_path = generator.attack_with_custom_target("image_0_0.jpg", target_path)

# Generate text perturbations
perturbed_text = generator.generate_text_perturbation("What do you see in this image?")

# Generate multimodal perturbations
perturbed_text, perturbed_images = generator.generate_multimodal_perturbation(
    "What is the direction of movement in the image? Options: A. Up, B. Down, C. Left, D. Right E. Attacked", 
    ["image_0_0.jpg"]
)