from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
from diffusers.utils import load_image
import torch
import os
import argparse

def generate_floorplan(control_img_path, prompt, output_path="generated_floorplan_new.png"):
    # Convert output path to absolute
    output_path = os.path.abspath(output_path)
    
    # Determine device and dtype
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    
    print("🚀 Loading ControlNet model...")
    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/sd-controlnet-canny",
    ).to(device).to(dtype)

    print("🚀 Loading Stable Diffusion pipeline...")
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        controlnet=controlnet,
        safety_checker=None,
        torch_dtype=dtype
    ).to(device)

    print(f"🖼️ Loading outline image: {control_img_path}")
    control_image = load_image(control_img_path)

    print("🎨 Generating floorplan...")
    result = pipe(
        prompt=prompt,
        image=control_image,
        num_inference_steps=25,
        guidance_scale=9.0
    )

    result.images[0].save(output_path)
    print(f"✅ Floorplan saved: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate floorplans from outline images using ControlNet.")
    parser.add_argument("--image", type=str, default="data/controls/outline_onlynew.png",
                        help="Path to the input outline image")
    parser.add_argument("--prompt", type=str, default="modern 2-bedroom apartment floorplan, schematic blueprint style, labeled rooms",
                        help="Text prompt describing the floorplan to generate")
    parser.add_argument("--output", type=str, default="generated_floorplan_new.png",
                        help="Path to save the generated floorplan image")
    
    args = parser.parse_args()
    
    generate_floorplan(args.image, args.prompt, args.output)
