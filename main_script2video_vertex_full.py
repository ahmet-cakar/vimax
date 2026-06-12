import asyncio
import json
import os
from datetime import UTC, datetime

import yaml

from pipelines.idea2video_pipeline import Idea2VideoPipeline
from pipelines.script2video_pipeline import Script2VideoPipeline


DEFAULT_CONFIG_PATH = "configs/script2video_vertex_full.yaml"
DEFAULT_STYLE = "Cinematic realistic"
DEFAULT_USER_REQUIREMENT = "Keep the pacing coherent and cinematic."


def prompt_user(question: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    value = input(f"{question}{suffix}: ").strip()
    if value:
        return value
    return default or ""


def prompt_multiline(question: str) -> str:
    print(question)
    print("Bitirmek icin bos bir satir girin.")
    lines: list[str] = []
    while True:
        line = input()
        if not line.strip():
            break
        lines.append(line)
    return "\n".join(lines).strip()


def parse_input_mode(raw_value: str) -> str:
    normalized = raw_value.strip().lower()
    if normalized in {"script", "s"}:
        return "script"
    if normalized in {"idea", "i", "fikir"}:
        return "idea"
    raise ValueError("Girdi tipi 'script' veya 'idea' olmali.")


def build_run_dir(config_path: str, input_mode: str) -> str:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    base_dir = config["working_dir"]
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    return os.path.join(base_dir, f"{input_mode}_run_{timestamp}")


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_run_dir(run_dir: str) -> str:
    return os.path.normpath(run_dir.strip().strip('"'))


def resolve_run_dir(config_path: str, input_mode: str, requested_run_dir: str) -> str:
    if requested_run_dir:
        return normalize_run_dir(requested_run_dir)
    return build_run_dir(config_path=config_path, input_mode=input_mode)


def load_existing_metadata(run_dir: str) -> dict | None:
    metadata_path = os.path.join(run_dir, "run_metadata.json")
    if not os.path.exists(metadata_path):
        return None
    with open(metadata_path, "r", encoding="utf-8") as f:
        return json.load(f)


def infer_resume_context(run_dir: str) -> dict:
    if not run_dir or not os.path.exists(run_dir):
        return {}

    context: dict = {}
    if os.path.exists(os.path.join(run_dir, "story.txt")) and os.path.exists(os.path.join(run_dir, "script.json")):
        context["input_mode"] = "idea"
        context["source_text"] = "(resume existing idea run)"
    elif os.path.exists(os.path.join(run_dir, "characters.json")) or os.path.exists(os.path.join(run_dir, "storyboard.json")):
        context["input_mode"] = "script"
        context["source_text"] = "(resume existing script run)"
    return context


def write_run_metadata(
    run_dir: str,
    input_mode: str,
    source_text: str,
    user_requirement: str,
    style: str,
    config_path: str,
) -> str:
    metadata_path = os.path.join(run_dir, "run_metadata.json")
    payload = {
        "input_mode": input_mode,
        "source_text": source_text,
        "user_requirement": user_requirement,
        "style": style,
        "config_path": config_path,
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return metadata_path


async def run_script_pipeline(
    config_path: str,
    run_dir: str,
    script: str,
    user_requirement: str,
    style: str,
) -> str:
    pipeline = Script2VideoPipeline.init_from_config(config_path=config_path)
    pipeline.working_dir = run_dir
    os.makedirs(pipeline.working_dir, exist_ok=True)
    return await pipeline(script=script, user_requirement=user_requirement, style=style)


async def run_idea_pipeline(
    config_path: str,
    run_dir: str,
    idea: str,
    user_requirement: str,
    style: str,
) -> str:
    pipeline = Idea2VideoPipeline.init_from_config(config_path=config_path)
    pipeline.working_dir = run_dir
    os.makedirs(pipeline.working_dir, exist_ok=True)
    return await pipeline(idea=idea, user_requirement=user_requirement, style=style)


async def main() -> None:
    config_path = DEFAULT_CONFIG_PATH
    config = load_config(config_path)
    resume_existing_outputs = bool(config.get("resume_existing_outputs", True))

    print("ViMax Vertex Full Pipeline")
    requested_run_dir = ""
    if resume_existing_outputs:
        requested_run_dir = prompt_user(
            "1. Devam etmek icin mevcut run klasoru girin, yeni run icin bos birakin",
            "",
        )

    normalized_requested_run_dir = normalize_run_dir(requested_run_dir) if requested_run_dir else ""
    existing_metadata = load_existing_metadata(normalized_requested_run_dir) if requested_run_dir else None
    inferred_context = infer_resume_context(normalized_requested_run_dir) if requested_run_dir and not existing_metadata else {}

    input_mode_default = (existing_metadata or inferred_context).get("input_mode", "script")
    input_mode = parse_input_mode(prompt_user("2. Girdi tipi secin (script veya idea)", input_mode_default))

    if (existing_metadata or inferred_context).get("source_text"):
        source_text = (existing_metadata or inferred_context)["source_text"]
        print("SKIP existing run_metadata.json")
    else:
        if input_mode == "script":
            source_text = prompt_multiline("3. Script'i girin")
        else:
            source_text = prompt_multiline("3. Video fikrini girin")
        if not source_text:
            raise ValueError("Girdi bos birakilamaz.")

    user_requirement_default = existing_metadata.get("user_requirement", DEFAULT_USER_REQUIREMENT) if existing_metadata else DEFAULT_USER_REQUIREMENT
    style_default = existing_metadata.get("style", DEFAULT_STYLE) if existing_metadata else DEFAULT_STYLE
    user_requirement = prompt_user("4. Ek gereksinim", user_requirement_default)
    style = prompt_user("5. Stil", style_default)

    print("")
    print("Bu islem Google Cloud kredisi harcayabilir.")
    approval = input("Devam etmek icin EVET yazin: ").strip()
    if approval != "EVET":
        print("Uretim iptal edildi.")
        return

    run_dir = resolve_run_dir(config_path=config_path, input_mode=input_mode, requested_run_dir=requested_run_dir)
    os.makedirs(run_dir, exist_ok=True)
    metadata_path = os.path.join(run_dir, "run_metadata.json")
    if os.path.exists(metadata_path) and resume_existing_outputs:
        print("SKIP existing run_metadata.json")
    else:
        metadata_path = write_run_metadata(
            run_dir=run_dir,
            input_mode=input_mode,
            source_text=source_text,
            user_requirement=user_requirement,
            style=style,
            config_path=config_path,
        )

    print(f"Calisma klasoru: {run_dir}")
    print(f"Run metadata yazildi: {metadata_path}")

    if input_mode == "script":
        final_video_path = await run_script_pipeline(
            config_path=config_path,
            run_dir=run_dir,
            script=source_text,
            user_requirement=user_requirement,
            style=style,
        )
    else:
        final_video_path = await run_idea_pipeline(
            config_path=config_path,
            run_dir=run_dir,
            idea=source_text,
            user_requirement=user_requirement,
            style=style,
        )

    print(f"Final video hazir: {final_video_path}")


if __name__ == "__main__":
    asyncio.run(main())
