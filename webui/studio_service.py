import logging
import os
import re
from pathlib import Path

from langchain.chat_models import init_chat_model

from agents.character_extractor import CharacterExtractor
from agents.screenwriter import Screenwriter
from interfaces import CharacterInScene, ShotBriefDescription, StructuredScenePlan
from pipelines.script2video_pipeline import Script2VideoPipeline
from tools.render_backend import RenderBackend
from utils.provider_presets import resolve_chat_model_config
from webui.studio_helpers import (
    build_run_dir,
    build_scene_title,
    deep_merge_dict,
    detect_camera_style,
    detect_mood,
    distribute_duration,
    format_error_message,
    is_shot_like_text,
    load_yaml_config,
    merge_scene_videos,
    normalize_character_text,
    read_json,
    write_json,
)
from webui.studio_models import StudioPreview, StudioRenderResult, StudioSceneCard
from webui.studio_models import StudioPlanSettings, StudioPlanningStage, StudioScenePlan, StudioShotPlan


DEFAULT_CONFIG_PATH = "configs/script2video_vertex.yaml"
DEFAULT_FULL_CONFIG_PATH = "configs/script2video_vertex_full.yaml"
DEFAULT_STYLE = "Cinematic realistic vertical short film"
PREVIEW_FILE_NAME = "preview.json"
RESULT_FILE_NAME = "render_result.json"
MAX_SCENE_COUNT = 6
SUPPORTED_PLAN_SCENE_COUNT = {2, 3, 4}
SUPPORTED_SHOTS_PER_SCENE = {1, 2, 3}
SUPPORTED_TARGET_DURATIONS = {60, 75, 90}
PLATFORM_PRESETS = {
    "TikTok 9:16": "vertical 9:16 short-form framing",
    "YouTube 16:9": "cinematic 16:9 widescreen framing",
}
STYLE_PRESETS = {
    "Cinematic Realistic": "cinematic realistic lighting and grounded detail",
    "Anime Style": "anime-inspired stylization with expressive composition",
    "Cartoon": "stylized cartoon look with clear silhouettes",
    "Realistic Warm": "warm realistic palette with soft highlights",
}
TECHNICAL_SCENE_PLAN_PATTERN = re.compile(
    r"\b(?:sound|sfx|music|shot|close[- ]?up|medium shot|wide shot|"
    r"extreme close[- ]?up|camera|lighting|foreground|background)\b",
    flags=re.IGNORECASE,
)

logger = logging.getLogger(__name__)


class StudioUserError(RuntimeError):
    pass


def _build_chat_model_from_config(config: dict):
    chat_model_args = resolve_chat_model_config(config["chat_model"]["init_args"])
    return init_chat_model(**chat_model_args)


class VimaxVertexStudioService:
    def __init__(
        self,
        workspace_root: str | None = None,
        config_path: str = DEFAULT_CONFIG_PATH,
        full_config_path: str = DEFAULT_FULL_CONFIG_PATH,
        pipeline_cls=Script2VideoPipeline,
        screenwriter_cls=Screenwriter,
    ):
        self.workspace_root = workspace_root or os.getcwd()
        self.config_path = config_path
        self.full_config_path = full_config_path
        self.pipeline_cls = pipeline_cls
        self.screenwriter_cls = screenwriter_cls

    def _resolve_path(self, path: str) -> str:
        if os.path.isabs(path):
            return path
        return os.path.join(self.workspace_root, path)

    def _load_merged_config(self, run_dir: str) -> dict:
        base_config = load_yaml_config(self._resolve_path(self.full_config_path))
        video_source_config = load_yaml_config(self._resolve_path(self.config_path))
        merged = deep_merge_dict(base_config, video_source_config)
        merged["working_dir"] = run_dir
        return merged

    def _build_planning_runtime(self, merged_config: dict):
        chat_model = _build_chat_model_from_config(merged_config)
        screenwriter = self.screenwriter_cls(chat_model=chat_model)
        return chat_model, screenwriter

    def _build_render_runtime(self, merged_config: dict):
        chat_model = _build_chat_model_from_config(merged_config)
        backend = RenderBackend.from_config(merged_config)
        return chat_model, backend

    def _build_scene_requirement(
        self,
        mode: str,
        platform: str,
        style_text: str,
        scene_count: int,
        shots_per_scene: int,
        target_duration_seconds: int,
        scene_duration_seconds: int | None = None,
    ) -> str:
        requirement = (
            f"Create a {platform} {style_text} short-video plan in {mode} mode. "
            f"Use exactly {scene_count} scenes in total and target about {target_duration_seconds} seconds overall. "
            f"Create exactly {shots_per_scene} shots per scene. "
            "Do not return more or fewer shots. Keep the pacing coherent and visual-first."
        )
        if scene_duration_seconds is not None:
            requirement += f" This scene should feel like roughly {scene_duration_seconds} seconds."
        return requirement

    def _normalize_scene_scripts(self, scripts: list[str], scene_count: int, source_text: str) -> list[str]:
        cleaned = [script.strip() for script in scripts if script and script.strip()]
        if len(cleaned) >= scene_count:
            return cleaned[:scene_count]

        fallback_scripts = list(cleaned)
        for idx in range(len(cleaned), scene_count):
            beat_name = ["opening", "development", "turn", "payoff"][min(idx, 3)]
            fallback_scripts.append(
                f"SCENE {idx + 1}\n"
                f"This is the {beat_name} beat of the source: {source_text}.\n"
                "Show a cinematic progression with clear action, setting, and emotional direction."
            )
        return fallback_scripts

    def _resolve_style_text(self, style: str, custom_style: str) -> str:
        if style == "Custom":
            return custom_style.strip() or "custom visual direction"
        return STYLE_PRESETS.get(style, style)

    def _build_project_brief(
        self,
        source_text: str,
        mode: str,
        platform: str,
        style: str,
        scene_count: int,
        shots_per_scene: int,
        target_duration_seconds: int,
    ) -> str:
        return (
            f"Mode: {mode}. Platform: {platform}. Style: {style}. "
            f"Target duration: {target_duration_seconds} seconds. "
            f"Scene count: {scene_count}. Shots per scene: {shots_per_scene}. "
            f"Source concept: {source_text.strip()}"
        )

    def _scene_script_path(self, scene_dir: str) -> str:
        return os.path.join(scene_dir, "scene_script.txt")

    def _preview_path(self, run_dir: str) -> str:
        return os.path.join(run_dir, PREVIEW_FILE_NAME)

    def _result_path(self, run_dir: str) -> str:
        return os.path.join(run_dir, RESULT_FILE_NAME)

    def _final_video_path(self, run_dir: str) -> str:
        return os.path.join(run_dir, "final_video.mp4")

    def _validate_inputs(
        self,
        source_text: str,
        mode: str,
        platform: str,
        style: str,
        custom_style: str,
        scene_count: int,
        shots_per_scene: int,
        target_duration_seconds: int,
    ) -> None:
        if not source_text or not source_text.strip():
            raise StudioUserError("Idea2Video icin fikir, Script2Video icin script bos birakilamaz.")
        if mode not in {"Idea2Video", "Script2Video"}:
            raise StudioUserError("Gecersiz mod secimi.")
        if platform not in PLATFORM_PRESETS:
            raise StudioUserError("Gecersiz platform secimi.")
        if style != "Custom" and style not in STYLE_PRESETS:
            raise StudioUserError("Gecersiz stil secimi.")
        if style == "Custom" and not custom_style.strip():
            raise StudioUserError("Custom style secildi; lutfen stil metni girin.")
        if scene_count not in SUPPORTED_PLAN_SCENE_COUNT:
            raise StudioUserError("Sahne sayisi 2, 3 veya 4 olmali.")
        if shots_per_scene not in SUPPORTED_SHOTS_PER_SCENE:
            raise StudioUserError("Sahne basina shot sayisi 1, 2 veya 3 olmali.")
        if target_duration_seconds not in SUPPORTED_TARGET_DURATIONS:
            raise StudioUserError("Hedef sure 60, 75 veya 90 saniye olmali.")

    async def _build_scene_plan(
        self,
        pipeline: Script2VideoPipeline,
        scene_script: str,
        shared_characters: list | None,
        mode: str,
        platform: str,
        style_text: str,
        scene_count: int,
        shots_per_scene: int,
        target_duration_seconds: int,
        scene_duration_seconds: int,
    ) -> dict:
        requirement = self._build_scene_requirement(
            mode=mode,
            platform=platform,
            style_text=style_text,
            scene_count=scene_count,
            shots_per_scene=shots_per_scene,
            target_duration_seconds=target_duration_seconds,
            scene_duration_seconds=scene_duration_seconds,
        )

        if hasattr(pipeline, "design_storyboard"):
            characters = shared_characters
            if characters is None:
                characters = await self._run_text_stage(
                    "Karakter çıkarma",
                    pipeline.extract_characters(script=scene_script, quiet=True),
                )
            storyboard = await self._run_text_stage(
                "Storyboard oluşturma",
                pipeline.design_storyboard(
                    script=scene_script,
                    characters=characters,
                    user_requirement=requirement,
                    quiet=True,
                ),
            )
            if not storyboard:
                raise StudioUserError("AI bu sahne icin bos storyboard dondurdu. Daha somut bir video fikri deneyin.")
            return {
                "characters": characters,
                "storyboard": storyboard,
                "shot_descriptions": [],
                "camera_tree": [],
            }

        try:
            return await pipeline.plan_text_artifacts(
                script=scene_script,
                user_requirement=requirement,
                style=DEFAULT_STYLE,
                characters=shared_characters,
                quiet=True,
            )
        except Exception as exc:
            logger.exception("Legacy text planning failed; trying storyboard-only fallback.")
            characters = shared_characters or await pipeline.extract_characters(script=scene_script, quiet=True)
            storyboard = await pipeline.design_storyboard(
                script=scene_script,
                characters=characters,
                user_requirement=requirement,
                quiet=True,
            )
            if not storyboard:
                raise StudioUserError("AI bu sahne icin bos storyboard dondurdu. Daha somut bir video fikri deneyin.")
            return {
                "characters": characters,
                "storyboard": storyboard,
                "shot_descriptions": [],
                "camera_tree": [],
            }

    async def _run_text_stage(self, stage_label: str, operation):
        try:
            return await operation
        except StudioUserError:
            raise
        except Exception as exc:
            logger.exception("%s failed during Cloud Studio preview.", stage_label)
            message = f"{exc.__class__.__name__}: {exc}".lower()
            if "resourceexhausted" in message or "resource exhausted" in message or "429" in message:
                raise StudioUserError(
                    f"{stage_label} sırasında Vertex metin modeli kotası geçici olarak doldu (429). "
                    "Video/render çağrısı yapılmadı. Birkaç dakika sonra yeniden deneyin veya model kotasını kontrol edin."
                ) from exc
            raise StudioUserError(f"{stage_label} başarısız oldu: {exc}") from exc

    def _raise_render_stage_error(self, exc: Exception, scene_number: int) -> None:
        message = f"{exc.__class__.__name__}: {exc}".lower()
        if "resourceexhausted" in message or "resource exhausted" in message or "429" in message:
            raise StudioUserError(
                f"Scene {scene_number} render hazırlığında Vertex kotası geçici olarak doldu (429). "
                "Tam video üretimi bitmedi. Birkaç dakika sonra yeniden deneyin; mevcut ara dosyalar korunur ve resume mantığıyla devam edilir."
            ) from exc
        raise exc

    def _init_stages(self) -> list[StudioPlanningStage]:
        return [
            StudioPlanningStage(stage="project_brief", label="Fikir analiz ediliyor", status="pending"),
            StudioPlanningStage(stage="characters", label="Karakterler cikariliyor", status="pending"),
            StudioPlanningStage(stage="scene_plan", label="Sahne plani hazirlaniyor", status="pending"),
            StudioPlanningStage(stage="shot_plan", label="Shot plan olusturuluyor", status="pending"),
            StudioPlanningStage(stage="ready", label="Plan hazir", status="pending"),
        ]

    def _set_stage(self, stages: list[StudioPlanningStage], stage_name: str, status: str) -> None:
        for stage in stages:
            if stage.stage == stage_name:
                stage.status = status
                return

    def _build_script_mode_scene_scripts(self, source_text: str, scene_count: int) -> list[str]:
        raw_blocks = [block.strip() for block in source_text.split("\n\n") if block.strip()]
        if not raw_blocks:
            raw_blocks = [source_text.strip()]
        scripts = raw_blocks[:scene_count]
        if len(scripts) < scene_count:
            scripts = self._normalize_scene_scripts(scripts, scene_count=scene_count, source_text=source_text)
        return scripts

    def _validate_structured_scene_plans(
        self,
        scene_plans: list[StructuredScenePlan],
        expected_scene_count: int,
    ) -> list[StructuredScenePlan]:
        if len(scene_plans) != expected_scene_count:
            raise StudioUserError(
                "Structured scene plan sayisi secimle uyusmuyor: "
                f"beklenen {expected_scene_count}, gelen {len(scene_plans)}."
            )

        validated: list[StructuredScenePlan] = []
        for index, scene in enumerate(scene_plans, start=1):
            purpose = scene.purpose.strip()
            summary = scene.scene_summary.strip()
            script = scene.script.strip()
            if not purpose or TECHNICAL_SCENE_PLAN_PATTERN.search(purpose):
                raise StudioUserError(
                    f"Scene {index} purpose hikaye amaci yerine teknik prodüksiyon metni iceriyor: "
                    f"{purpose or '[bos]'}. Plani yeniden olusturun."
                )
            if not summary or TECHNICAL_SCENE_PLAN_PATTERN.match(summary):
                raise StudioUserError(
                    f"Scene {index} summary hikaye ozeti olarak kullanilamiyor: {summary or '[bos]'}."
                )
            if not script:
                raise StudioUserError(f"Scene {index} icin screenplay script bos dondu.")

            validated.append(
                scene.model_copy(
                    update={
                        "scene_number": index,
                        "title": scene.title.strip() or f"Scene {index}",
                        "purpose": self._truncate_text(purpose, 180),
                        "scene_summary": self._truncate_text(summary, 260),
                        "script": script,
                    }
                )
            )
        return validated

    def _deduplicate_characters(self, characters: list[CharacterInScene]) -> list[CharacterInScene]:
        unique: list[CharacterInScene] = []
        by_name: dict[str, CharacterInScene] = {}
        dynamic_features: dict[str, list[str]] = {}

        for character in characters:
            key = character.identifier_in_scene.strip().casefold()
            if not key:
                key = f"character-{len(unique)}"
            existing = by_name.get(key)
            if existing is None:
                canonical = character.model_copy(
                    update={
                        "idx": len(unique),
                        "identifier_in_scene": character.identifier_in_scene.strip() or f"Character {len(unique) + 1}",
                    }
                )
                unique.append(canonical)
                by_name[key] = canonical
                dynamic_features[key] = [canonical.dynamic_features.strip()] if canonical.dynamic_features.strip() else []
                continue

            dynamic = character.dynamic_features.strip()
            if dynamic and dynamic not in dynamic_features[key]:
                dynamic_features[key].append(dynamic)
            static = existing.static_features.strip() or character.static_features.strip()
            existing.static_features = static
            existing.is_visible = existing.is_visible or character.is_visible

        for key, character in by_name.items():
            variants = dynamic_features[key]
            if len(variants) == 1:
                character.dynamic_features = variants[0]
            elif variants:
                character.dynamic_features = "Scene-specific wardrobe variants: " + " | ".join(variants)
        return unique

    def _normalize_storyboard_shot_count(
        self,
        storyboard: list[ShotBriefDescription],
        expected_shot_count: int,
        scene_number: int,
        scene_dir: str,
    ) -> tuple[list[ShotBriefDescription], str | None]:
        actual = len(storyboard)
        if actual < expected_shot_count:
            raise StudioUserError(
                f"Scene {scene_number} shot sayisi secimle uyusmuyor: "
                f"beklenen {expected_shot_count}, AI storyboard sonucu {actual}. "
                "Eksik shot otomatik uydurulmadı ve render başlatılmadı; planı yeniden oluşturun."
            )
        if actual == expected_shot_count:
            return storyboard, None

        raw_storyboard_path = os.path.join(scene_dir, "storyboard_raw.json")
        if not os.path.exists(raw_storyboard_path):
            write_json(raw_storyboard_path, [shot.model_dump() for shot in storyboard])

        base_size, remainder = divmod(actual, expected_shot_count)
        normalized: list[ShotBriefDescription] = []
        cursor = 0
        for shot_index in range(expected_shot_count):
            group_size = base_size + (1 if shot_index < remainder else 0)
            group = storyboard[cursor:cursor + group_size]
            cursor += group_size

            visual_parts = [shot.visual_desc.strip() for shot in group if shot.visual_desc.strip()]
            audio_parts = [shot.audio_desc.strip() for shot in group if shot.audio_desc.strip()]
            if len(visual_parts) == 1:
                visual_desc = visual_parts[0]
            else:
                visual_desc = (
                    "A continuous visual progression begins with: "
                    + " It then develops to: ".join(visual_parts)
                )
            audio_desc = " Then: ".join(audio_parts)
            normalized.append(
                ShotBriefDescription(
                    idx=shot_index,
                    is_last=shot_index == expected_shot_count - 1,
                    cam_idx=shot_index,
                    visual_desc=visual_desc,
                    audio_desc=audio_desc,
                )
            )

        write_json(
            os.path.join(scene_dir, "storyboard.json"),
            [shot.model_dump() for shot in normalized],
        )
        return (
            normalized,
            f"Scene {scene_number}: AI {actual} mikro shot döndürdü; seçiminize uygun "
            f"{expected_shot_count} shot olarak birleştirildi.",
        )

    def _scene_story_lines(self, scene_script: str, known_names: list[str]) -> list[str]:
        cleaned: list[str] = []
        for raw_line in scene_script.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            upper = line.upper()
            if upper.startswith("SCENE "):
                continue
            if line.startswith("INT.") or line.startswith("EXT.") or line.startswith("INT/EXT."):
                continue
            if is_shot_like_text(line):
                continue
            if self._is_stage_direction_line(line):
                continue

            normalized = normalize_character_text(line.rstrip(), known_names).strip()
            normalized = re.sub(r"\s+", " ", normalized)
            normalized = normalized.rstrip(".:;,- ").strip()
            if normalized:
                cleaned.append(normalized)
        return cleaned

    def _is_stage_direction_line(self, value: str) -> bool:
        compact = value.strip()
        upper = compact.upper()
        if not compact:
            return False

        if compact.startswith("(") and compact.endswith(")"):
            return True

        if upper.startswith(("SOUND ", "SOUND:", "SFX ", "SFX:", "MUSIC ", "MUSIC:")):
            return True

        if upper.startswith("(") and any(
            token in upper
            for token in ("SOUND:", "SFX:", "MUSIC:", "BEAT", "PAUSE", "V.O.", "V/O", "O.S.", "OFFSCREEN")
        ):
            return True

        return False

    def _looks_visual_atmosphere_line(self, value: str) -> bool:
        text = value.lower()
        if any(
            phrase in text
            for phrase in (
                "close-up",
                "close up",
                "medium shot",
                "wide shot",
                "low angle",
                "over-the-shoulder",
                "camera",
                "frame",
                "foreground",
                "background",
                "lighting",
                "sunlight",
                "soft light",
                "natural light",
                "curtain",
                "curtains",
                "dust",
                "beige",
                "pale yellow",
            )
        ):
            return True

        visual_count = sum(
            keyword in text
            for keyword in ("light", "shadow", "window", "kitchen", "apartment", "room", "wall", "table", "phone")
        )
        action_count = sum(
            keyword in text
            for keyword in (
                "realizes",
                "decides",
                "notices",
                "reacts",
                "believes",
                "dismisses",
                "wonders",
                "starts",
                "begins",
                "tries",
                "finds",
                "gets",
                "sees",
                "thinks",
                "becomes",
            )
        )
        return visual_count >= 3 and action_count == 0

    def _truncate_text(self, value: str, max_length: int) -> str:
        compact = value.strip()
        if len(compact) <= max_length:
            return compact
        return compact[: max_length - 3].rstrip() + "..."

    def _derive_scene_purpose(
        self,
        scene_script: str,
        known_names: list[str],
    ) -> str:
        lines = self._scene_story_lines(scene_script, known_names)
        for line in lines:
            if not self._looks_visual_atmosphere_line(line):
                return self._truncate_text(line, 120)
        if lines:
            return self._truncate_text(lines[0], 120)
        return "Advance the narrative."

    def _derive_scene_summary(
        self,
        scene_script: str,
        known_names: list[str],
    ) -> str:
        lines = self._scene_story_lines(scene_script, known_names)
        if not lines:
            return "No scene summary available."

        story_lines = [line for line in lines if not self._looks_visual_atmosphere_line(line)]
        selected = story_lines[:2] or lines[:1]
        summary = ". ".join(line.rstrip(". ") for line in selected if line.strip())
        if summary and not summary.endswith("."):
            summary += "."
        return self._truncate_text(summary, 180)

    def _is_montage_scene(self, scene_script: str) -> bool:
        heading_lines = [line.strip() for line in scene_script.splitlines() if line.strip()]
        for line in heading_lines[:2]:
            upper = line.upper()
            if ("INT." in upper or "EXT." in upper or "INT/EXT." in upper) and "/" in upper:
                return True
        return False

    def _normalize_scene_shots(
        self,
        scene_id: str,
        requested_shots_per_scene: int,
        scene_duration_seconds: int,
        storyboard,
        shot_descriptions,
        known_names: list[str],
    ) -> list[StudioShotPlan]:
        source_items = shot_descriptions or storyboard
        shot_duration = max(1, round(scene_duration_seconds / requested_shots_per_scene))
        results: list[StudioShotPlan] = []

        for idx in range(requested_shots_per_scene):
            source = source_items[idx] if idx < len(source_items) else source_items[-1]
            visual_desc = normalize_character_text(getattr(source, "visual_desc", "No visual prompt generated."), known_names)
            audio_desc = normalize_character_text(getattr(source, "audio_desc", ""), known_names)
            motion_desc = normalize_character_text(getattr(source, "motion_desc", ""), known_names)
            camera_style = detect_camera_style([visual_desc], [getattr(source, "cam_idx", idx)])
            mood = detect_mood([visual_desc], [audio_desc])
            continuity = "Derived from storyboard." if idx < len(source_items) else "Auto-filled because AI returned fewer shots than requested."
            results.append(
                StudioShotPlan(
                    scene_id=scene_id,
                    shot_id=f"shot_{idx + 1}",
                    duration_seconds=shot_duration,
                    visual_prompt=visual_desc,
                    camera_style=camera_style,
                    character_action=(motion_desc or visual_desc)[:220],
                    voiceover=audio_desc or "No voiceover planned yet.",
                    screen_text=f"{scene_id.replace('_', ' ').title()} / Shot {idx + 1}",
                    mood=mood,
                    continuity_notes=continuity,
                )
            )
        return results

    async def build_preview(
        self,
        source_text: str,
        mode: str,
        platform: str,
        style: str,
        custom_style: str,
        scene_count: int,
        shots_per_scene: int,
        target_duration_seconds: int,
        config_path: str | None = None,
    ) -> StudioPreview:
        del config_path
        self._validate_inputs(
            source_text=source_text,
            mode=mode,
            platform=platform,
            style=style,
            custom_style=custom_style,
            scene_count=scene_count,
            shots_per_scene=shots_per_scene,
            target_duration_seconds=target_duration_seconds,
        )

        style_text = self._resolve_style_text(style, custom_style)
        settings = StudioPlanSettings(
            mode=mode,
            platform=platform,
            style=style,
            custom_style=custom_style,
            scene_count=scene_count,
            shots_per_scene=shots_per_scene,
            target_duration_seconds=target_duration_seconds,
        )
        stages = self._init_stages()
        run_dir = build_run_dir(self.workspace_root, source_text)
        os.makedirs(run_dir, exist_ok=True)
        merged_config = self._load_merged_config(run_dir=run_dir)
        write_json(os.path.join(run_dir, "resolved_config.json"), merged_config)

        chat_model, screenwriter = self._build_planning_runtime(merged_config)
        project_brief = self._build_project_brief(
            source_text=source_text,
            mode=mode,
            platform=platform,
            style=style_text,
            scene_count=scene_count,
            shots_per_scene=shots_per_scene,
            target_duration_seconds=target_duration_seconds,
        )
        self._set_stage(stages, "project_brief", "done")

        shared_characters = None
        structured_scene_plans: list[StructuredScenePlan] | None = None
        if mode == "Idea2Video":
            story = await self._run_text_stage(
                "Hikaye geliştirme",
                screenwriter.develop_story(
                    idea=source_text,
                    user_requirement=self._build_scene_requirement(
                        mode=mode,
                        platform=platform,
                        style_text=style_text,
                        scene_count=scene_count,
                        shots_per_scene=shots_per_scene,
                        target_duration_seconds=target_duration_seconds,
                    ),
                ),
            )
            Path(os.path.join(run_dir, "story.txt")).write_text(story, encoding="utf-8")
            extracted = await self._run_text_stage(
                "Karakter çıkarma",
                CharacterExtractor(chat_model=chat_model).extract_characters(story),
            )
            shared_characters = self._deduplicate_characters(extracted)
            write_json(
                os.path.join(run_dir, "characters.json"),
                [character.model_dump() for character in shared_characters],
            )
            self._set_stage(stages, "characters", "done")
            scene_requirement = self._build_scene_requirement(
                mode=mode,
                platform=platform,
                style_text=style_text,
                scene_count=scene_count,
                shots_per_scene=shots_per_scene,
                target_duration_seconds=target_duration_seconds,
            )
            if hasattr(screenwriter, "write_structured_scene_plans"):
                raw_structured_plans = await self._run_text_stage(
                    "Yüksek seviye sahne planı",
                    screenwriter.write_structured_scene_plans(
                        story=story,
                        scene_count=scene_count,
                        user_requirement=scene_requirement,
                        original_idea=source_text,
                    ),
                )
                structured_scene_plans = self._validate_structured_scene_plans(
                    [StructuredScenePlan.model_validate(item) for item in raw_structured_plans],
                    expected_scene_count=scene_count,
                )
                scene_scripts = [scene.script for scene in structured_scene_plans]
            else:
                raw_scene_scripts = await screenwriter.write_script_based_on_story(
                    story=story,
                    user_requirement=scene_requirement,
                )
                scene_scripts = self._normalize_scene_scripts(
                    raw_scene_scripts,
                    scene_count=scene_count,
                    source_text=source_text,
                )
        else:
            story = source_text
            scene_scripts = self._build_script_mode_scene_scripts(source_text=source_text, scene_count=scene_count)
        write_json(os.path.join(run_dir, "script.json"), scene_scripts)
        if structured_scene_plans:
            write_json(
                os.path.join(run_dir, "structured_scene_plan.json"),
                [scene.model_dump() for scene in structured_scene_plans],
            )
        durations = distribute_duration(target_duration_seconds, scene_count)

        scene_cards: list[StudioSceneCard] = []
        scene_plan: list[StudioScenePlan] = []
        shot_plan: list[StudioShotPlan] = []
        normalization_notes: list[str] = []
        extracted_characters: list[str] = []
        if shared_characters:
            extracted_characters = [getattr(char, "identifier_in_scene", str(char)) for char in shared_characters]
        for index, scene_script in enumerate(scene_scripts, start=1):
            scene_dir = os.path.join(run_dir, "scenes", f"scene_{index:02d}")
            os.makedirs(scene_dir, exist_ok=True)
            Path(self._scene_script_path(scene_dir)).write_text(scene_script, encoding="utf-8")

            pipeline = self.pipeline_cls(
                chat_model=chat_model,
                image_generator=None,
                video_generator=None,
                working_dir=scene_dir,
                max_concurrent_shot_decompositions=merged_config.get("max_concurrent_shot_decompositions"),
                max_concurrent_video_generations=merged_config.get("max_concurrent_video_generations"),
                resume_existing_outputs=merged_config.get("resume_existing_outputs", True),
            )
            planning = await self._build_scene_plan(
                pipeline=pipeline,
                scene_script=scene_script,
                shared_characters=shared_characters,
                mode=mode,
                platform=platform,
                style_text=style_text,
                scene_count=scene_count,
                shots_per_scene=shots_per_scene,
                target_duration_seconds=target_duration_seconds,
                scene_duration_seconds=durations[index - 1],
            )

            self._set_stage(stages, "scene_plan", "done")
            storyboard = planning["storyboard"]
            if not storyboard:
                raise StudioUserError(f"Scene {index} icin storyboard olusmadi.")
            storyboard, normalization_note = self._normalize_storyboard_shot_count(
                storyboard=storyboard,
                expected_shot_count=shots_per_scene,
                scene_number=index,
                scene_dir=scene_dir,
            )
            planning["storyboard"] = storyboard
            if normalization_note:
                normalization_notes.append(normalization_note)
            characters = planning.get("characters", [])
            for char in characters:
                label = getattr(char, "identifier_in_scene", str(char))
                if label not in extracted_characters:
                    extracted_characters.append(label)
            visual_descriptions = [shot.visual_desc for shot in storyboard]
            audio_descriptions = [shot.audio_desc for shot in storyboard]
            camera_indices = [shot.cam_idx for shot in storyboard]
            scene_id = f"scene_{index}"
            structured_scene = structured_scene_plans[index - 1] if structured_scene_plans else None
            title = structured_scene.title if structured_scene else build_scene_title(index, scene_script)
            scene_summary = (
                structured_scene.scene_summary
                if structured_scene
                else self._derive_scene_summary(scene_script=scene_script, known_names=extracted_characters)
            )
            purpose = (
                structured_scene.purpose
                if structured_scene
                else self._derive_scene_purpose(scene_script=scene_script, known_names=extracted_characters)
            )
            is_montage = structured_scene.is_montage if structured_scene else self._is_montage_scene(scene_script)
            if is_montage and not purpose.lower().startswith("montage:"):
                purpose = f"Montage: {purpose}"
            if is_montage and not scene_summary.lower().startswith("montage:"):
                scene_summary = f"Montage: {scene_summary}"

            scene_plan.append(
                StudioScenePlan(
                    scene_id=scene_id,
                    title=title,
                    purpose=purpose,
                    duration_seconds=durations[index - 1],
                    expected_shot_count=shots_per_scene,
                    visual_summary=scene_summary,
                )
            )

            scene_shots = self._normalize_scene_shots(
                scene_id=scene_id,
                requested_shots_per_scene=shots_per_scene,
                scene_duration_seconds=durations[index - 1],
                storyboard=storyboard,
                shot_descriptions=planning.get("shot_descriptions", []),
                known_names=extracted_characters,
            )
            shot_plan.extend(scene_shots)
            self._set_stage(stages, "shot_plan", "done")

            scene_cards.append(
                StudioSceneCard(
                    scene_number=index,
                    title=title,
                    visual_prompt=scene_summary,
                    camera_style=detect_camera_style(visual_descriptions, camera_indices),
                    mood=detect_mood(visual_descriptions, audio_descriptions),
                    duration_seconds=durations[index - 1],
                    shot_count=len(storyboard),
                    scene_script=scene_script,
                    scene_working_dir=scene_dir,
                    storyboard_path=os.path.join(scene_dir, "storyboard.json"),
                )
            )

        self._set_stage(stages, "ready", "done")
        write_json(
            os.path.join(run_dir, "scene_plan.json"),
            [item.model_dump() for item in scene_plan],
        )
        status_message = "Plan hazir. Text artifacts uretildi, cloud render henuz baslatilmadi."
        if normalization_notes:
            status_message += " " + " ".join(normalization_notes)
        preview = StudioPreview(
            run_id=os.path.basename(run_dir),
            run_dir=run_dir,
            preview_path=self._preview_path(run_dir),
            source_config_path=self._resolve_path(self.config_path),
            source_text=source_text,
            project_brief=project_brief,
            story=story,
            settings=settings,
            scene_count=scene_count,
            target_duration_seconds=target_duration_seconds,
            expected_total_shots=scene_count * shots_per_scene,
            actual_total_shots=len(shot_plan),
            status_message=status_message,
            planning_stages=stages,
            extracted_characters=extracted_characters,
            scene_plan=scene_plan,
            shot_plan=shot_plan,
            scene_cards=scene_cards,
            ready_for_generation=True,
        )
        write_json(preview.preview_path, preview.model_dump())
        return preview

    def load_preview(self, run_dir: str) -> StudioPreview:
        preview_path = self._preview_path(run_dir)
        if not os.path.exists(preview_path):
            raise StudioUserError("Preview bulunamadi. Once sahne plani olusturun.")
        return StudioPreview.model_validate(read_json(preview_path))

    async def generate_video(
        self,
        preview: StudioPreview | dict | None = None,
        run_dir: str | None = None,
    ) -> StudioRenderResult:
        if preview is None and not run_dir:
            raise StudioUserError("Generate icin once preview state gerekli.")

        if preview is None:
            preview_model = self.load_preview(run_dir or "")
        elif isinstance(preview, dict):
            preview_model = StudioPreview.model_validate(preview)
        else:
            preview_model = preview

        final_video_path = self._final_video_path(preview_model.run_dir)
        if os.path.exists(final_video_path):
            result = StudioRenderResult(
                run_dir=preview_model.run_dir,
                final_video_path=final_video_path,
                scene_video_paths=[
                    os.path.join(card.scene_working_dir, "final_video.mp4")
                    for card in preview_model.scene_cards
                    if os.path.exists(os.path.join(card.scene_working_dir, "final_video.mp4"))
                ],
                result_path=self._result_path(preview_model.run_dir),
                export_folder=preview_model.run_dir,
                status_message="Mevcut final video bulundu. Yeniden cloud render yapilmadi.",
            )
            write_json(result.result_path, result.model_dump())
            return result

        merged_config = self._load_merged_config(run_dir=preview_model.run_dir)
        chat_model, backend = self._build_render_runtime(merged_config)

        scene_video_paths: list[str] = []
        style_text = self._resolve_style_text(preview_model.settings.style, preview_model.settings.custom_style)
        for card in preview_model.scene_cards:
            pipeline = self.pipeline_cls(
                chat_model=chat_model,
                image_generator=backend.image_generator,
                video_generator=backend.video_generator,
                working_dir=card.scene_working_dir,
                max_concurrent_shot_decompositions=merged_config.get("max_concurrent_shot_decompositions"),
                max_concurrent_video_generations=merged_config.get("max_concurrent_video_generations"),
                resume_existing_outputs=merged_config.get("resume_existing_outputs", True),
            )
            try:
                scene_final_video_path = await pipeline(
                    script=card.scene_script,
                    user_requirement=self._build_scene_requirement(
                        mode=preview_model.settings.mode,
                        platform=preview_model.settings.platform,
                        style_text=style_text,
                        scene_count=preview_model.scene_count,
                        shots_per_scene=preview_model.settings.shots_per_scene,
                        target_duration_seconds=preview_model.target_duration_seconds,
                        scene_duration_seconds=card.duration_seconds,
                    ),
                    style=DEFAULT_STYLE,
                    quiet=True,
                )
            except Exception as exc:
                self._raise_render_stage_error(exc, scene_number=card.scene_number)

            scene_video_paths.append(scene_final_video_path)

        merge_scene_videos(scene_video_paths=scene_video_paths, final_video_path=final_video_path)
        result = StudioRenderResult(
            run_dir=preview_model.run_dir,
            final_video_path=final_video_path,
            scene_video_paths=scene_video_paths,
            result_path=self._result_path(preview_model.run_dir),
            export_folder=preview_model.run_dir,
            status_message="Cloud render tamamlandi. Final video hazir.",
        )
        write_json(result.result_path, result.model_dump())
        return result

    def format_error(self, exc: Exception) -> str:
        return format_error_message(exc)
