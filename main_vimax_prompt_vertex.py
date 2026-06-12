import asyncio
import importlib
import json
import os
from datetime import UTC, datetime

import yaml
from moviepy import VideoFileClip, concatenate_videoclips


SCENE_TEMPLATE_SUFFIXES = [
    "opening wide cinematic composition, minimal visual clutter, gentle natural motion, clean lighting, vertical framing",
    "closer continuation shot, clearer subject focus, subtle cinematic movement, cohesive style, vertical framing",
    "closing payoff shot, visually satisfying ending beat, calm cinematic motion, cohesive style, vertical framing",
]


def instantiate_from_class_path(class_path: str, init_args: dict):
    module_path, class_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    return cls(**init_args)


def prompt_user(question: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    value = input(f"{question}{suffix}: ").strip()
    if value:
        return value
    return default or ""


def parse_scene_count(raw_value: str) -> int:
    if not raw_value:
        return 2
    try:
        scene_count = int(raw_value)
    except ValueError as exc:
        raise ValueError("Sahne sayisi 2 veya 3 olmali.") from exc
    if scene_count not in (2, 3):
        raise ValueError("Sahne sayisi 2 veya 3 olmali.")
    return scene_count


def parse_mode(raw_value: str) -> str:
    normalized = (raw_value or "dry-run").strip().lower()
    if normalized in {"", "dry-run", "dry", "d"}:
        return "dry-run"
    if normalized in {"generate", "real", "gercek", "g"}:
        return "generate"
    raise ValueError("Mod 'dry-run' veya 'generate' olmali.")


def build_scene_prompts(video_idea: str, scene_count: int) -> list[str]:
    prompts: list[str] = []
    for idx in range(scene_count):
        beat_label = f"scene {idx + 1} of {scene_count}"
        suffix = SCENE_TEMPLATE_SUFFIXES[idx]
        prompt = (
            f"Video idea: {video_idea}. "
            f"Create {beat_label}. "
            f"4-second cinematic video, {suffix}."
        )
        prompts.append(prompt)
    return prompts


def build_scene_requests(init_args: dict, prompts: list[str], run_dir: str) -> list[dict]:
    return [
        {
            "scene_index": idx,
            "project": init_args.get("project"),
            "location": init_args.get("location"),
            "model": init_args.get("model"),
            "duration_seconds": 4,
            "aspect_ratio": init_args.get("aspect_ratio"),
            "resolution": init_args.get("resolution"),
            "output_gcs_uri": init_args.get("output_gcs_uri"),
            "output_dir": run_dir,
            "prompt": prompt,
        }
        for idx, prompt in enumerate(prompts, start=1)
    ]


async def render_scene_videos(generator, prompts: list[str], run_dir: str) -> list[str]:
    scene_paths: list[str] = []
    for idx, prompt in enumerate(prompts, start=1):
        print(f"Scene {idx}/{len(prompts)} uretiliyor...")
        video_output = await generator.generate_single_video(
            prompt=prompt,
            reference_image_paths=[],
            duration=4,
        )
        scene_path = os.path.join(run_dir, f"scene_{idx}.mp4")
        video_output.save(scene_path)
        scene_paths.append(scene_path)
        print(f"Scene {idx} kaydedildi: {scene_path}")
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
    config_path = "configs/script2video_vertex.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    video_cfg = config["video_generator"]
    init_args = dict(video_cfg.get("init_args", {}))
    output_dir = config.get("output_dir", ".working_dir/script2video_vertex_minimal")
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(output_dir, f"prompt_vertex_run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    print("ViMax Vertex Prompt Video")
    video_idea = prompt_user("1. Video fikrini yaz")
    if not video_idea:
        raise ValueError("Video fikri bos birakilamaz.")

    scene_count = parse_scene_count(prompt_user("2. Kac sahne olsun?", "2"))
    mode = parse_mode(prompt_user("3. Dry-run mi gercek uretim mi?", "dry-run"))
    prompts = build_scene_prompts(video_idea=video_idea, scene_count=scene_count)

    scene_requests = build_scene_requests(init_args=init_args, prompts=prompts, run_dir=run_dir)
    preview_payload = {
        "mode": mode,
        "video_idea": video_idea,
        "scene_count": scene_count,
        "merge_output": os.path.join(run_dir, "final_video.mp4"),
        "scenes": scene_requests,
    }
    preview_path = os.path.join(run_dir, "vertex_prompt_request_preview.json")
    with open(preview_path, "w", encoding="utf-8") as f:
        json.dump(preview_payload, f, ensure_ascii=False, indent=2)

    print("")
    print("Olusan sahne promptlari:")
    for idx, prompt in enumerate(prompts, start=1):
        print(f"{idx}. {prompt}")
    print(f"Request preview yazildi: {preview_path}")

    if mode == "dry-run":
        print("Dry run tamamlandi. Vertex AI cagrisi yapilmadi.")
        return

    print("")
    print("Bu islem Google Cloud kredisi harcayabilir.")
    approval = input("Devam etmek icin EVET yazin: ").strip()
    if approval != "EVET":
        print("Uretim iptal edildi.")
        return

    generator = instantiate_from_class_path(video_cfg["class_path"], init_args)
    scene_paths = await render_scene_videos(generator=generator, prompts=prompts, run_dir=run_dir)

    final_video_path = os.path.join(run_dir, "final_video.mp4")
    print("Videolar birlestiriliyor...")
    merge_scene_videos(scene_paths=scene_paths, final_video_path=final_video_path)

    result_payload = {
        "config_path": config_path,
        "final_video_path": final_video_path,
        "scene_video_paths": scene_paths,
        "request_preview_path": preview_path,
        "project": init_args.get("project"),
        "location": init_args.get("location"),
        "model": init_args.get("model"),
        "output_gcs_uri": init_args.get("output_gcs_uri"),
    }
    result_path = os.path.join(run_dir, "vertex_prompt_result.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result_payload, f, ensure_ascii=False, indent=2)

    print(f"Final video hazir: {final_video_path}")
    print(f"Result metadata yazildi: {result_path}")


if __name__ == "__main__":
    asyncio.run(main())
