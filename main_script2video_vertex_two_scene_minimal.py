import argparse
import asyncio
import importlib
import json
import os
from datetime import datetime

import yaml
from moviepy import VideoFileClip, concatenate_videoclips


DEFAULT_SCENE_PROMPTS = [
    "A minimalist cinematic shot of a paper airplane gliding through warm morning light, clean background, gentle motion.",
    "A minimalist cinematic shot of the same paper airplane landing softly on a wooden desk near a sunlit window, calm atmosphere.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Minimal two-scene Vertex Veo pipeline for ViMax."
    )
    parser.add_argument(
        "--config",
        default="configs/script2video_vertex.yaml",
        help="Path to the Vertex Veo YAML config.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and write a preview without calling Vertex AI.",
    )
    parser.add_argument(
        "--scene-1-prompt",
        default=DEFAULT_SCENE_PROMPTS[0],
        help="Prompt for scene 1.",
    )
    parser.add_argument(
        "--scene-2-prompt",
        default=DEFAULT_SCENE_PROMPTS[1],
        help="Prompt for scene 2.",
    )
    return parser.parse_args()


def instantiate_from_class_path(class_path: str, init_args: dict):
    module_path, class_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    return cls(**init_args)


def build_scene_requests(init_args: dict, output_dir: str, prompts: list[str]) -> list[dict]:
    resolved_duration = init_args.get("duration_seconds", 4) or 4
    return [
        {
            "scene_index": idx,
            "project": init_args.get("project"),
            "location": init_args.get("location"),
            "model": init_args.get("model"),
            "duration_seconds": 4,
            "configured_duration_seconds": resolved_duration,
            "aspect_ratio": init_args.get("aspect_ratio"),
            "resolution": init_args.get("resolution"),
            "output_gcs_uri": init_args.get("output_gcs_uri"),
            "output_dir": output_dir,
            "prompt": prompt,
        }
        for idx, prompt in enumerate(prompts, start=1)
    ]


async def render_scene_videos(generator, prompts: list[str], output_dir: str) -> list[str]:
    scene_paths: list[str] = []
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    for idx, prompt in enumerate(prompts, start=1):
        video_output = await generator.generate_single_video(
            prompt=prompt,
            reference_image_paths=[],
            duration=4,
        )
        scene_path = os.path.join(output_dir, f"scene_{idx}_{timestamp}.mp4")
        video_output.save(scene_path)
        scene_paths.append(scene_path)
    return scene_paths


def merge_scene_videos(scene_paths: list[str], final_video_path: str) -> None:
    clips: list[VideoFileClip] = []
    final_clip = None
    try:
        clips = [VideoFileClip(path) for path in scene_paths]
        final_clip = concatenate_videoclips(clips, method="compose")
        final_clip.write_videofile(
            final_video_path,
            codec="libx264",
            audio_codec="aac",
            logger=None,
        )
    finally:
        if final_clip is not None:
            final_clip.close()
        for clip in clips:
            clip.close()


async def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    prompts = [args.scene_1_prompt, args.scene_2_prompt]
    video_cfg = config["video_generator"]
    init_args = dict(video_cfg.get("init_args", {}))
    output_dir = config.get("output_dir", ".working_dir/script2video_vertex_two_scene_minimal")
    os.makedirs(output_dir, exist_ok=True)

    scene_requests = build_scene_requests(init_args=init_args, output_dir=output_dir, prompts=prompts)
    preview_payload = {
        "mode": "two_scene_vertex_veo_minimal",
        "scene_count": len(scene_requests),
        "merge_output": os.path.join(output_dir, "final_video.mp4"),
        "scenes": scene_requests,
    }

    preview_path = os.path.join(output_dir, "vertex_two_scene_request_preview.json")
    with open(preview_path, "w", encoding="utf-8") as f:
        json.dump(preview_payload, f, ensure_ascii=False, indent=2)

    if args.dry_run:
        print("Dry run complete. No Vertex AI request was made.")
        print(f"Preview written to: {preview_path}")
        return

    generator = instantiate_from_class_path(video_cfg["class_path"], init_args)
    scene_paths = await render_scene_videos(generator=generator, prompts=prompts, output_dir=output_dir)

    final_video_path = os.path.join(output_dir, "final_video.mp4")
    merge_scene_videos(scene_paths=scene_paths, final_video_path=final_video_path)

    result_payload = {
        "final_video_path": final_video_path,
        "scene_video_paths": scene_paths,
        "request_preview_path": preview_path,
        "project": init_args.get("project"),
        "location": init_args.get("location"),
        "model": init_args.get("model"),
        "output_gcs_uri": init_args.get("output_gcs_uri"),
    }
    result_path = os.path.join(output_dir, "vertex_two_scene_result.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result_payload, f, ensure_ascii=False, indent=2)

    print(f"Scene 1 video saved to: {scene_paths[0]}")
    print(f"Scene 2 video saved to: {scene_paths[1]}")
    print(f"Final merged video saved to: {final_video_path}")
    print(f"Result metadata saved to: {result_path}")


if __name__ == "__main__":
    asyncio.run(main())
