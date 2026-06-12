import argparse
import asyncio
import importlib
import json
import os
from datetime import datetime

import yaml


DEFAULT_PROMPT = (
    "A single cinematic vertical shot of a paper airplane gliding slowly through warm "
    "sunlight, minimalist composition, gentle motion, clean background."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal Vertex Veo smoke test for ViMax.")
    parser.add_argument(
        "--config",
        default="configs/script2video_vertex.yaml",
        help="Path to the Vertex Veo YAML config.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and print the resolved request without calling Vertex AI.",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Override the default text-to-video prompt.",
    )
    return parser.parse_args()


def instantiate_from_class_path(class_path: str, init_args: dict):
    module_path, class_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    return cls(**init_args)


async def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    video_cfg = config["video_generator"]
    init_args = dict(video_cfg.get("init_args", {}))
    output_dir = config.get("output_dir", ".working_dir/script2video_vertex_minimal")
    os.makedirs(output_dir, exist_ok=True)

    request_preview = {
        "project": init_args.get("project"),
        "location": init_args.get("location"),
        "model": init_args.get("model"),
        "duration_seconds": init_args.get("duration_seconds"),
        "aspect_ratio": init_args.get("aspect_ratio"),
        "resolution": init_args.get("resolution"),
        "output_gcs_uri": init_args.get("output_gcs_uri"),
        "output_dir": output_dir,
        "prompt": args.prompt,
    }

    preview_path = os.path.join(output_dir, "vertex_request_preview.json")
    with open(preview_path, "w", encoding="utf-8") as f:
        json.dump(request_preview, f, ensure_ascii=False, indent=2)

    if args.dry_run:
        print("Dry run complete. No Vertex AI request was made.")
        print(f"Preview written to: {preview_path}")
        return

    generator = instantiate_from_class_path(video_cfg["class_path"], init_args)
    video_output = await generator.generate_single_video(
        prompt=args.prompt,
        reference_image_paths=[],
    )

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    local_video_path = os.path.join(output_dir, f"vertex_veo_minimal_{timestamp}.mp4")
    video_output.save(local_video_path)

    result_path = os.path.join(output_dir, f"vertex_veo_minimal_{timestamp}.json")
    result_payload = {
        "saved_video_path": local_video_path,
        "request_preview_path": preview_path,
        "project": init_args.get("project"),
        "location": init_args.get("location"),
        "model": init_args.get("model"),
        "output_gcs_uri": init_args.get("output_gcs_uri"),
    }
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result_payload, f, ensure_ascii=False, indent=2)

    print(f"Vertex Veo minimal video saved to: {local_video_path}")
    print(f"Result metadata saved to: {result_path}")


if __name__ == "__main__":
    asyncio.run(main())
