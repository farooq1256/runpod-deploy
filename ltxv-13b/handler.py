import runpod
import torch
import os
import uuid
import requests
import tempfile
from io import BytesIO

t2v_pipe = None
i2v_pipe = None
fp8_enabled = False

MODEL_PATH = os.environ.get("MODEL_PATH", "/runpod-volume/ltxv-13b-distilled")


def load_models():
    global t2v_pipe, i2v_pipe, fp8_enabled

    if t2v_pipe is not None:
        return

    from diffusers import LTXPipeline, LTXImageToVideoPipeline

    print(f"Loading model from {MODEL_PATH}...")

    # Text-to-Video pipeline
    t2v_pipe = LTXPipeline.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    t2v_pipe.to("cuda")
    t2v_pipe.vae.enable_tiling()

    # Image-to-Video pipeline (shares components to save VRAM)
    i2v_pipe = LTXImageToVideoPipeline.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        transformer=t2v_pipe.transformer,
        vae=t2v_pipe.vae,
        text_encoder=t2v_pipe.text_encoder,
        tokenizer=t2v_pipe.tokenizer,
        scheduler=t2v_pipe.scheduler,
    )
    i2v_pipe.to("cuda")

    # Enable FP8 for lower VRAM usage
    try:
        t2v_pipe.transformer.enable_layerwise_casting(
            storage_dtype=torch.float8_e4m3fn,
            compute_dtype=torch.bfloat16,
        )
        fp8_enabled = True
        print("FP8 layerwise casting enabled successfully")
    except Exception as e:
        fp8_enabled = False
        print(f"FP8 casting failed, running in bfloat16 mode: {e}")

    print("Models loaded successfully!")


def download_image(url):
    from PIL import Image

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    content_type = response.headers.get("content-type", "")
    if not content_type.startswith("image/"):
        raise ValueError(f"URL does not point to an image: {content_type}")

    if len(response.content) > 20 * 1024 * 1024:
        raise ValueError("Image too large (max 20MB)")

    return Image.open(BytesIO(response.content)).convert("RGB")


def handler(job):
    try:
        job_input = job["input"]

        prompt = job_input.get("prompt")
        if not prompt:
            return {"error": "Missing required field: prompt"}

        load_models()

        negative_prompt = job_input.get("negative_prompt", "worst quality, blurry, distorted")
        height = job_input.get("height", 576)
        width = job_input.get("width", 1024)
        num_frames = job_input.get("num_frames", 81)
        num_inference_steps = job_input.get("num_inference_steps", 8)
        guidance_scale = job_input.get("guidance_scale", 1.0)
        fps = job_input.get("fps", 24)
        seed = job_input.get("seed", None)

        # Align dimensions (must be divisible by 32)
        height = (height // 32) * 32
        width = (width // 32) * 32

        # Align frames (must be divisible by 8 + 1)
        num_frames = ((num_frames - 1) // 8) * 8 + 1

        generator = None
        if seed is not None and seed >= 0:
            generator = torch.Generator(device="cuda").manual_seed(seed)

        # Check for reference image
        image_url = job_input.get("image_url")
        reference_images = job_input.get("reference_images", [])

        image = None
        if image_url:
            image = download_image(image_url)
        elif reference_images:
            image = download_image(reference_images[0])

        if image is not None:
            output = i2v_pipe(
                image=image,
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=height,
                width=width,
                num_frames=num_frames,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
            ).frames[0]
            inference_type = "image-to-video"
        else:
            output = t2v_pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=height,
                width=width,
                num_frames=num_frames,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
            ).frames[0]
            inference_type = "text-to-video"

        # Save video
        from diffusers.utils import export_to_video

        output_filename = f"{uuid.uuid4().hex}.mp4"
        output_path = os.path.join(tempfile.gettempdir(), output_filename)
        export_to_video(output, output_path, fps=fps)

        # Upload to S3-compatible storage and get public URL
        # Requires env vars: BUCKET_ENDPOINT_URL, BUCKET_ACCESS_KEY_ID, BUCKET_SECRET_ACCESS_KEY
        from runpod.serverless.utils import upload_file_to_bucket

        video_url = upload_file_to_bucket(
            file_name=output_filename,
            file_location=output_path,
        )

        if os.path.exists(output_path):
            os.remove(output_path)

        duration = num_frames / fps

        return {
            "status": "success",
            "output": {
                "url": video_url,
                "duration": round(duration, 2),
                "format": "mp4",
                "resolution": f"{width}x{height}",
                "frames": num_frames,
                "fps": fps,
                "inference_type": inference_type,
                "seed": seed,
                "fp8_enabled": fp8_enabled,
            },
        }

    except Exception as e:
        return {"status": "error", "error": str(e)}


runpod.serverless.start({"handler": handler})
