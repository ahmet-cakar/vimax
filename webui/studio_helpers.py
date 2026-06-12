import json
import os
import re
import traceback
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from moviepy import VideoFileClip, concatenate_videoclips

from webui.studio_models import StudioSceneCard, StudioScenePlan, StudioShotPlan


SHOT_PREFIX_PATTERNS = (
    "SHOT ",
    "EXTREME CLOSE-UP",
    "EXTREME CLOSE UP",
    "CLOSE-UP",
    "CLOSE UP",
    "MEDIUM SHOT",
    "LOW ANGLE",
    "WIDE SHOT",
    "OVER-THE-SHOULDER",
)


def load_yaml_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def deep_merge_dict(base: dict, override: dict) -> dict:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dict(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def slugify(value: str, max_length: int = 48) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower()).strip("-")
    return (cleaned or "studio-run")[:max_length].strip("-") or "studio-run"


def build_run_dir(workspace_root: str, idea: str) -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    slug = slugify(idea)
    return os.path.join(workspace_root, ".working_dir", "cloud_studio", f"{timestamp}_{slug}")


def distribute_duration(total_seconds: int, parts: int) -> list[int]:
    base = total_seconds // parts
    remainder = total_seconds % parts
    values = []
    for idx in range(parts):
        values.append(base + (1 if idx < remainder else 0))
    return values


def ensure_parent_dir(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def write_json(path: str, payload: Any) -> None:
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def detect_camera_style(visual_descriptions: list[str], camera_indices: list[int]) -> str:
    text = " ".join(visual_descriptions).lower()
    labels: list[str] = []
    if "close-up" in text or "close up" in text:
        labels.append("close-up driven")
    elif "wide shot" in text or "extreme long shot" in text or "aerial" in text:
        labels.append("wide cinematic")
    elif "over-the-shoulder" in text:
        labels.append("over-the-shoulder")
    elif "medium shot" in text:
        labels.append("medium framing")
    else:
        labels.append("cinematic mixed framing")

    unique_cameras = len(set(camera_indices))
    labels.append(f"{unique_cameras} camera setup")
    return ", ".join(labels)


def detect_mood(visual_descriptions: list[str], audio_descriptions: list[str]) -> str:
    text = " ".join(visual_descriptions + audio_descriptions).lower()
    if any(word in text for word in ("warm", "sunlight", "calm", "gentle", "soft")):
        return "warm and calm"
    if any(word in text for word in ("dark", "tense", "shadow", "threat", "ominous")):
        return "tense and moody"
    if any(word in text for word in ("fast", "chase", "impact", "action", "explosive")):
        return "energetic and kinetic"
    if any(word in text for word in ("romantic", "tender", "intimate", "smile")):
        return "intimate and emotional"
    return "cinematic and balanced"


def build_scene_title(scene_number: int, scene_script: str) -> str:
    first_line = next((line.strip() for line in scene_script.splitlines() if line.strip()), "")
    compact = first_line[:72].strip()
    return compact or f"Scene {scene_number}"


def build_visual_prompt(visual_descriptions: list[str]) -> str:
    if not visual_descriptions:
        return "No storyboard visual prompt was generated."
    if len(visual_descriptions) == 1:
        return visual_descriptions[0]
    return " ".join(visual_descriptions[:2])


def is_shot_like_text(value: str) -> bool:
    normalized = value.strip().upper()
    return any(normalized.startswith(pattern) for pattern in SHOT_PREFIX_PATTERNS)


def normalize_character_text(value: str, known_names: list[str]) -> str:
    normalized = value
    name_map = {name.lower(): name for name in known_names if name}
    normalized = re.sub(r"<([^>]+)>", lambda match: name_map.get(match.group(1).strip().lower(), match.group(1).strip().title()), normalized)
    if len(known_names) == 1:
        canonical = known_names[0]
        normalized = re.sub(r"\bCharacter\s+\d+\b", canonical, normalized, flags=re.IGNORECASE)
    return normalized


def summarize_scene_visual(visual_descriptions: list[str], known_names: list[str]) -> str:
    for visual in visual_descriptions:
        if is_shot_like_text(visual):
            continue
        compact = normalize_character_text(visual.strip(), known_names)
        if compact:
            if len(compact) > 140:
                compact = compact[:137].rstrip() + "..."
            return compact

    if visual_descriptions:
        compact = normalize_character_text(visual_descriptions[0].strip(), known_names)
        if len(compact) > 140:
            compact = compact[:137].rstrip() + "..."
        return compact

    return "No scene summary available."


def scene_cards_to_html(cards: list[StudioSceneCard]) -> str:
    if not cards:
        return "<div>No scene plan yet.</div>"

    parts = [
        """
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px;">
        """
    ]
    for card in cards:
        parts.append(
            f"""
            <div style="border:1px solid #d4d4d8;border-radius:16px;padding:16px;background:#fafaf9;">
              <div style="font-size:12px;color:#57534e;text-transform:uppercase;letter-spacing:0.08em;">Scene {card.scene_number}</div>
              <div style="font-size:20px;font-weight:700;color:#1c1917;margin-top:4px;">{html_escape(card.title)}</div>
              <div style="margin-top:12px;font-size:14px;color:#292524;line-height:1.5;"><strong style="color:#111827;font-weight:700;">Scene Summary:</strong> {html_escape(card.visual_prompt)}</div>
              <div style="margin-top:10px;font-size:14px;color:#292524;"><strong style="color:#111827;font-weight:700;">Camera Style:</strong> {html_escape(card.camera_style)}</div>
              <div style="margin-top:8px;font-size:14px;color:#292524;"><strong style="color:#111827;font-weight:700;">Mood:</strong> {html_escape(card.mood)}</div>
              <div style="margin-top:8px;font-size:14px;color:#292524;"><strong style="color:#111827;font-weight:700;">Duration:</strong> {card.duration_seconds}s</div>
              <div style="margin-top:8px;font-size:14px;color:#292524;"><strong style="color:#111827;font-weight:700;">Shot Count:</strong> {card.shot_count}</div>
            </div>
            """
        )
    parts.append("</div>")
    return "".join(parts)


def scene_plan_to_html(scene_plan: list[StudioScenePlan], characters: list[str], project_brief: str) -> str:
    char_html = ", ".join(html_escape(item) for item in characters) if characters else "No characters extracted yet."
    parts = [
        f"""
        <div style="border:1px solid #d6d3d1;border-radius:16px;padding:16px;background:#fff;">
          <div style="font-size:18px;font-weight:700;color:#1c1917;">Project Brief</div>
          <div style="margin-top:8px;font-size:14px;line-height:1.6;color:#292524;">{html_escape(project_brief)}</div>
          <div style="margin-top:12px;font-size:14px;color:#292524;"><strong style="color:#111827;font-weight:700;">Characters:</strong> {char_html}</div>
        </div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px;margin-top:16px;">
        """
    ]
    for item in scene_plan:
        parts.append(
            f"""
            <div style="border:1px solid #d4d4d8;border-radius:16px;padding:16px;background:#fafaf9;">
              <div style="font-size:12px;color:#57534e;text-transform:uppercase;letter-spacing:0.08em;">{html_escape(item.scene_id)}</div>
              <div style="font-size:20px;font-weight:700;color:#1c1917;margin-top:4px;">{html_escape(item.title)}</div>
              <div style="margin-top:10px;font-size:14px;color:#292524;line-height:1.5;"><strong style="color:#111827;font-weight:700;">Purpose:</strong> {html_escape(item.purpose)}</div>
              <div style="margin-top:8px;font-size:14px;color:#292524;"><strong style="color:#111827;font-weight:700;">Duration:</strong> {item.duration_seconds}s</div>
              <div style="margin-top:8px;font-size:14px;color:#292524;"><strong style="color:#111827;font-weight:700;">Expected Shots:</strong> {item.expected_shot_count}</div>
              <div style="margin-top:8px;font-size:14px;color:#292524;"><strong style="color:#111827;font-weight:700;">Scene Summary:</strong> {html_escape(item.visual_summary)}</div>
            </div>
            """
        )
    parts.append("</div>")
    return "".join(parts)


def shot_plan_to_html(shot_plan: list[StudioShotPlan]) -> str:
    if not shot_plan:
        return "<div>No shot plan yet.</div>"

    parts = [
        """
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px;">
        """
    ]
    for shot in shot_plan:
        parts.append(
            f"""
            <div style="border:1px solid #cbd5e1;border-radius:16px;padding:16px;background:#f8fafc;">
              <div style="font-size:12px;color:#475569;text-transform:uppercase;letter-spacing:0.08em;">{html_escape(shot.scene_id)} / {html_escape(shot.shot_id)}</div>
              <div style="margin-top:10px;font-size:14px;color:#0f172a;"><strong style="color:#020617;font-weight:700;">Duration:</strong> {shot.duration_seconds}s</div>
              <div style="margin-top:8px;font-size:14px;color:#0f172a;"><strong style="color:#020617;font-weight:700;">Visual Prompt:</strong> {html_escape(shot.visual_prompt)}</div>
              <div style="margin-top:8px;font-size:14px;color:#0f172a;"><strong style="color:#020617;font-weight:700;">Camera Style:</strong> {html_escape(shot.camera_style)}</div>
              <div style="margin-top:8px;font-size:14px;color:#0f172a;"><strong style="color:#020617;font-weight:700;">Character Action:</strong> {html_escape(shot.character_action)}</div>
              <div style="margin-top:8px;font-size:14px;color:#0f172a;"><strong style="color:#020617;font-weight:700;">Voiceover:</strong> {html_escape(shot.voiceover)}</div>
              <div style="margin-top:8px;font-size:14px;color:#0f172a;"><strong style="color:#020617;font-weight:700;">Screen Text:</strong> {html_escape(shot.screen_text)}</div>
              <div style="margin-top:8px;font-size:14px;color:#0f172a;"><strong style="color:#020617;font-weight:700;">Mood:</strong> {html_escape(shot.mood)}</div>
              <div style="margin-top:8px;font-size:14px;color:#0f172a;"><strong style="color:#020617;font-weight:700;">Continuity:</strong> {html_escape(shot.continuity_notes)}</div>
            </div>
            """
        )
    parts.append("</div>")
    return "".join(parts)


def stages_to_markdown(stages: list[dict] | list) -> str:
    if not stages:
        return "Plan stages not started yet."
    lines = []
    for stage in stages:
        label = stage["label"] if isinstance(stage, dict) else stage.label
        status = stage["status"] if isinstance(stage, dict) else stage.status
        lines.append(f"- {label}: {status}")
    return "\n".join(lines)


def html_escape(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def merge_scene_videos(scene_paths: list[str], final_video_path: str) -> None:
    ensure_parent_dir(final_video_path)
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


def format_error_message(exc: Exception) -> str:
    message = str(exc).strip() or exc.__class__.__name__
    tb = traceback.extract_tb(exc.__traceback__) if exc.__traceback__ is not None else []
    if tb:
        last = tb[-1]
        return f"Error: {message} ({last.filename}:{last.lineno})"
    return f"Error: {message}"
