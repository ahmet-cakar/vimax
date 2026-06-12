import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from interfaces.camera import Camera
from interfaces.character import CharacterInScene
from interfaces.scene_plan import StructuredScenePlan
from interfaces.shot_description import ShotBriefDescription
from pipelines.script2video_pipeline import Script2VideoPipeline
from webui.studio_service import VimaxVertexStudioService


class SparseCameraTreeAgent:
    async def construct_camera_tree(self, cameras, shot_descs):
        del shot_descs
        return cameras


class SparseCamPipelinePlanningTests(unittest.IsolatedAsyncioTestCase):
    async def test_construct_camera_tree_handles_non_contiguous_camera_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = Script2VideoPipeline(
                chat_model=object(),
                image_generator=object(),
                video_generator=object(),
                working_dir=tmp,
            )
            pipeline.camera_image_generator = SparseCameraTreeAgent()
            shot_descriptions = [
                SimpleNamespace(cam_idx=2, idx=0),
                SimpleNamespace(cam_idx=5, idx=1),
                SimpleNamespace(cam_idx=2, idx=2),
            ]

            result = await pipeline.construct_camera_tree(shot_descriptions=shot_descriptions, quiet=True)

            self.assertEqual([camera.idx for camera in result], [2, 5])
            self.assertEqual(result[0].active_shot_idxs, [0, 2])
            self.assertEqual(result[1].active_shot_idxs, [1])


class FakeScreenwriterFourScenes:
    def __init__(self, chat_model):
        self.chat_model = chat_model

    async def develop_story(self, idea, user_requirement=None):
        del user_requirement
        return f"Story for {idea}"

    async def write_script_based_on_story(self, story, user_requirement=None):
        del story, user_requirement
        return [
            "SCENE 1\nOpening beat.",
            "SCENE 2\nDevelopment beat.",
        ]


class FakeStructuredScreenwriter:
    def __init__(self, chat_model):
        self.chat_model = chat_model

    async def develop_story(self, idea, user_requirement=None):
        del idea, user_requirement
        return "A complete story with a clear four-part arc."

    async def write_structured_scene_plans(self, story, scene_count, user_requirement=None):
        del story, user_requirement
        purposes = [
            "Emre dismisses the mysterious lucky-day notification but remains curious.",
            "Small coincidences persuade Emre that the universe has chosen him.",
            "Emre's inflated confidence pushes him into an arrogant gamble.",
            "Emre loses his lucky streak and returns comically to ordinary life.",
        ]
        summaries = [
            "Emre wakes up, reads the notification, and initially refuses to believe it.",
            "An empty bus seat, free coffee, and found money steadily change Emre's mind.",
            "Convinced he cannot lose, Emre confidently buys a lottery ticket.",
            "The ticket fails and a final mundane setback restores Emre's old reality.",
        ]
        return [
            StructuredScenePlan(
                scene_number=index,
                title=f"Beat {index}",
                purpose=purposes[index - 1],
                scene_summary=summaries[index - 1],
                script=f"SCENE {index}\nMEDIUM SHOT - Emre performs story action {index}.",
                is_montage=index == 2,
            )
            for index in range(1, scene_count + 1)
        ]


class FakeInvalidStructuredScreenwriter(FakeStructuredScreenwriter):
    async def write_structured_scene_plans(self, story, scene_count, user_requirement=None):
        scenes = await super().write_structured_scene_plans(story, scene_count, user_requirement)
        scenes[0].purpose = "SOUND of birds and distant traffic"
        return scenes


class FakeScreenwriterAtmosphericScenes:
    def __init__(self, chat_model):
        self.chat_model = chat_model

    async def develop_story(self, idea, user_requirement=None):
        del idea, user_requirement
        return "Story with atmospheric beats"

    async def write_script_based_on_story(self, story, user_requirement=None):
        del story, user_requirement
        return [
            (
                "SCENE 1\n"
                "Soft, natural light filters through slightly parted beige curtains in a cramped apartment.\n"
                "The protagonist wakes up, sees a lucky-day notification, and starts wondering if it might be real.\n"
                "He dismisses it at first, but the message lingers in his mind."
            ),
            (
                "SCENE 2\n"
                "Warm reflections slide across the bus window during a crowded commute.\n"
                "He finds an empty seat and begins treating the tiny coincidence like a sign from the universe."
            ),
        ]


class FakeScreenwriterStageDirectionScenes:
    def __init__(self, chat_model):
        self.chat_model = chat_model

    async def develop_story(self, idea, user_requirement=None):
        del idea, user_requirement
        return "Story with stage directions"

    async def write_script_based_on_story(self, story, user_requirement=None):
        del story, user_requirement
        return [
            (
                "SCENE ONE\n\n"
                "INT. CEM'S BEDROOM - MORNING\n\n"
                "Soft, natural light filters through slightly parted curtains. CEM is stirring in bed.\n\n"
                "(SOUND: Gentle alarm tone, fades)\n\n"
                "Cem unlocks his phone. A prominent notification pops up.\n\n"
                "Cem blinks, rubs his eyes, and becomes curious about whether the day might actually be special."
            ),
            (
                "SCENE TWO\n"
                "Cem finds an empty seat on a crowded bus and starts treating the coincidence like a cosmic sign."
            ),
        ]


class FakeSharedCharacterExtractor:
    async def extract_characters(self, story):
        del story
        return [
            CharacterInScene(
                idx=0,
                identifier_in_scene="Can",
                is_visible=True,
                static_features="early thirties, average build, dark wavy hair",
                dynamic_features="blue overshirt, phone in hand",
            )
        ]


class FakeDuplicateCharacterExtractor:
    async def extract_characters(self, story):
        del story
        return [
            CharacterInScene(
                idx=0,
                identifier_in_scene="Emre",
                is_visible=True,
                static_features="late twenties, short dark hair",
                dynamic_features="grey sleepwear",
            ),
            CharacterInScene(
                idx=1,
                identifier_in_scene="Emre",
                is_visible=True,
                static_features="late twenties, short dark hair",
                dynamic_features="blue denim jacket",
            ),
        ]


class PipelineCapturingSharedCharacters:
    received_character_sets = []

    def __init__(
        self,
        chat_model,
        image_generator,
        video_generator,
        working_dir,
        max_concurrent_shot_decompositions=None,
        max_concurrent_video_generations=None,
        resume_existing_outputs=True,
    ):
        del chat_model, image_generator, video_generator
        del max_concurrent_shot_decompositions, max_concurrent_video_generations, resume_existing_outputs
        self.working_dir = working_dir
        Path(self.working_dir).mkdir(parents=True, exist_ok=True)

    async def plan_text_artifacts(self, script, user_requirement, style, characters=None, progress=None, quiet=False):
        del script, style, progress, quiet
        self.__class__.received_character_sets.append(
            [
                (char.identifier_in_scene, char.static_features, char.dynamic_features)
                for char in (characters or [])
            ]
        )
        match = re.search(r"exactly (\d+) shots per scene", user_requirement)
        requested_shots = int(match.group(1)) if match else 1
        storyboard = [
            ShotBriefDescription(
                idx=index,
                is_last=index == requested_shots - 1,
                cam_idx=index,
                visual_desc=f"SHOT {index + 1}: MEDIUM SHOT of <CAN> reacting to a lucky moment.",
                audio_desc="light comic ambience",
            )
            for index in range(requested_shots)
        ]
        return {
            "characters": characters or [],
            "storyboard": storyboard,
            "shot_descriptions": [],
            "camera_tree": [],
        }


class PipelineWithTechnicalStoryboardPrompts:
    def __init__(
        self,
        chat_model,
        image_generator,
        video_generator,
        working_dir,
        max_concurrent_shot_decompositions=None,
        max_concurrent_video_generations=None,
        resume_existing_outputs=True,
    ):
        del chat_model, image_generator, video_generator
        del max_concurrent_shot_decompositions, max_concurrent_video_generations, resume_existing_outputs
        self.working_dir = working_dir
        Path(self.working_dir).mkdir(parents=True, exist_ok=True)

    async def plan_text_artifacts(self, script, user_requirement, style, characters=None, progress=None, quiet=False):
        del script, user_requirement, style, characters, progress, quiet
        return {
            "characters": [
                CharacterInScene(
                    idx=0,
                    identifier_in_scene="Can",
                    is_visible=True,
                    static_features="dark wavy hair",
                    dynamic_features="rumpled T-shirt, phone in hand",
                )
            ],
            "storyboard": [
                ShotBriefDescription(
                    idx=0,
                    is_last=False,
                    cam_idx=0,
                    visual_desc="A medium shot opens on soft, pale yellow natural light filtering through beige curtains as <CAN> lies half-awake in bed.",
                    audio_desc="quiet room tone",
                ),
                ShotBriefDescription(
                    idx=1,
                    is_last=True,
                    cam_idx=1,
                    visual_desc="A close-up isolates the glowing phone screen with the lucky-day notification while dust floats through the morning light.",
                    audio_desc="a faint phone buzz",
                ),
            ],
            "shot_descriptions": [],
            "camera_tree": [],
        }


class PipelineWithPlanFallback:
    def __init__(
        self,
        chat_model,
        image_generator,
        video_generator,
        working_dir,
        max_concurrent_shot_decompositions=None,
        max_concurrent_video_generations=None,
        resume_existing_outputs=True,
    ):
        del chat_model, image_generator, video_generator
        del max_concurrent_shot_decompositions, max_concurrent_video_generations, resume_existing_outputs
        self.working_dir = working_dir
        Path(self.working_dir).mkdir(parents=True, exist_ok=True)

    async def plan_text_artifacts(self, script, user_requirement, style, characters=None, progress=None, quiet=False):
        del script, user_requirement, style, characters, progress, quiet
        raise IndexError("list index out of range")

    async def extract_characters(self, script, quiet=False):
        del script, quiet
        return [
            CharacterInScene(
                idx=0,
                identifier_in_scene="Hero",
                is_visible=True,
                static_features="clean silhouette",
                dynamic_features="confident stance",
            )
        ]

    async def design_storyboard(self, script, characters, user_requirement, quiet=False):
        del script, characters, quiet
        match = re.search(r"exactly (\d+) shots per scene", user_requirement)
        requested_shots = int(match.group(1)) if match else 1
        return [
            ShotBriefDescription(
                idx=index,
                is_last=index == requested_shots - 1,
                cam_idx=4 + index,
                visual_desc=f"A wide shot {index + 1} of the hero entering a bright corridor.",
                audio_desc="soft ambient hum",
            )
            for index in range(requested_shots)
        ]


class CloudStudioSceneCountTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        PipelineCapturingSharedCharacters.received_character_sets.clear()

    async def test_build_preview_supports_four_scenes_and_fills_missing_scripts(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_configs(tmp)
            service = VimaxVertexStudioService(
                workspace_root=tmp,
                pipeline_cls=PipelineWithPlanFallback,
                screenwriter_cls=FakeScreenwriterFourScenes,
            )

            with patch("webui.studio_service._build_chat_model_from_config", return_value=object()), \
                 patch("webui.studio_service.RenderBackend.from_config", return_value=SimpleNamespace(image_generator=object(), video_generator=object())), \
                 patch("webui.studio_service.CharacterExtractor", return_value=FakeSharedCharacterExtractor()):
                preview = await service.build_preview(
                    source_text="city runner",
                    mode="Idea2Video",
                    platform="TikTok 9:16",
                    style="Cinematic Realistic",
                    custom_style="",
                    scene_count=4,
                    shots_per_scene=2,
                    target_duration_seconds=60,
                )

            self.assertEqual(preview.scene_count, 4)
            self.assertEqual(len(preview.scene_cards), 4)
            self.assertEqual(preview.scene_cards[0].shot_count, 2)
            self.assertEqual(preview.scene_cards[-1].duration_seconds, 15)
            self.assertEqual(len(preview.shot_plan), 8)
            self.assertTrue(all("SHOT" not in item.purpose.upper() for item in preview.scene_plan))
            self.assertTrue(all(len(item.visual_summary) <= 140 for item in preview.scene_plan))

    async def test_build_preview_passes_same_shared_characters_to_all_four_scenes(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_configs(tmp)
            service = VimaxVertexStudioService(
                workspace_root=tmp,
                pipeline_cls=PipelineCapturingSharedCharacters,
                screenwriter_cls=FakeScreenwriterFourScenes,
            )

            with patch("webui.studio_service._build_chat_model_from_config", return_value=object()), \
                 patch("webui.studio_service.RenderBackend.from_config", return_value=SimpleNamespace(image_generator=object(), video_generator=object())), \
                 patch("webui.studio_service.CharacterExtractor", return_value=FakeSharedCharacterExtractor()):
                preview = await service.build_preview(
                    source_text="city runner",
                    mode="Idea2Video",
                    platform="TikTok 9:16",
                    style="Cinematic Realistic",
                    custom_style="",
                    scene_count=4,
                    shots_per_scene=2,
                    target_duration_seconds=60,
                )

            self.assertEqual(preview.scene_count, 4)
            self.assertEqual(len(PipelineCapturingSharedCharacters.received_character_sets), 4)
            expected = [("Can", "early thirties, average build, dark wavy hair", "blue overshirt, phone in hand")]
            self.assertTrue(all(item == expected for item in PipelineCapturingSharedCharacters.received_character_sets))

    async def test_build_preview_generates_non_empty_purpose_when_scene_second_line_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_configs(tmp)
            service = VimaxVertexStudioService(
                workspace_root=tmp,
                pipeline_cls=PipelineCapturingSharedCharacters,
                screenwriter_cls=FakeScreenwriterFourScenes,
            )

            with patch("webui.studio_service._build_chat_model_from_config", return_value=object()), \
                 patch("webui.studio_service.RenderBackend.from_config", return_value=SimpleNamespace(image_generator=object(), video_generator=object())), \
                 patch("webui.studio_service.CharacterExtractor", return_value=FakeSharedCharacterExtractor()):
                preview = await service.build_preview(
                    source_text="lonely elevator moment",
                    mode="Script2Video",
                    platform="TikTok 9:16",
                    style="Cinematic Realistic",
                    custom_style="",
                    scene_count=2,
                    shots_per_scene=1,
                    target_duration_seconds=60,
                )

            self.assertTrue(preview.scene_plan)
            self.assertTrue(preview.scene_plan[0].purpose.strip())
            self.assertNotEqual(preview.scene_plan[0].purpose, "Advance the narrative.")
            self.assertNotIn("SHOT", preview.scene_plan[0].purpose.upper())

    async def test_scene_plan_uses_scene_script_not_storyboard_visual_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_configs(tmp)
            service = VimaxVertexStudioService(
                workspace_root=tmp,
                pipeline_cls=PipelineWithTechnicalStoryboardPrompts,
                screenwriter_cls=FakeScreenwriterAtmosphericScenes,
            )

            with patch("webui.studio_service._build_chat_model_from_config", return_value=object()), \
                 patch("webui.studio_service.RenderBackend.from_config", return_value=SimpleNamespace(image_generator=object(), video_generator=object())), \
                 patch("webui.studio_service.CharacterExtractor", return_value=FakeSharedCharacterExtractor()):
                preview = await service.build_preview(
                    source_text="lucky day message",
                    mode="Idea2Video",
                    platform="TikTok 9:16",
                    style="Cinematic Realistic",
                    custom_style="",
                    scene_count=2,
                    shots_per_scene=2,
                    target_duration_seconds=60,
                )

            self.assertEqual(
                preview.scene_plan[0].purpose,
                "The protagonist wakes up, sees a lucky-day notification, and starts wondering if it might be real",
            )
            self.assertIn("He dismisses it at first", preview.scene_plan[0].visual_summary)
            self.assertNotIn("pale yellow natural light", preview.scene_plan[0].visual_summary.lower())
            self.assertEqual(preview.scene_cards[0].visual_prompt, preview.scene_plan[0].visual_summary)
            self.assertIn("close-up", preview.shot_plan[1].visual_prompt.lower())
            self.assertNotIn("close-up", preview.scene_cards[0].visual_prompt.lower())

    async def test_scene_plan_skips_sound_stage_directions(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_configs(tmp)
            service = VimaxVertexStudioService(
                workspace_root=tmp,
                pipeline_cls=PipelineWithTechnicalStoryboardPrompts,
                screenwriter_cls=FakeScreenwriterStageDirectionScenes,
            )

            with patch("webui.studio_service._build_chat_model_from_config", return_value=object()), \
                 patch("webui.studio_service.RenderBackend.from_config", return_value=SimpleNamespace(image_generator=object(), video_generator=object())), \
                 patch("webui.studio_service.CharacterExtractor", return_value=FakeSharedCharacterExtractor()):
                preview = await service.build_preview(
                    source_text="lucky day message",
                    mode="Idea2Video",
                    platform="TikTok 9:16",
                    style="Cinematic Realistic",
                    custom_style="",
                    scene_count=2,
                    shots_per_scene=2,
                    target_duration_seconds=60,
                )

            self.assertNotIn("sound:", preview.scene_plan[0].purpose.lower())
            self.assertNotIn("sound:", preview.scene_plan[0].visual_summary.lower())
            self.assertEqual(
                preview.scene_plan[0].purpose,
                "Cem unlocks his phone. A prominent notification pops up",
            )
            self.assertIn("becomes curious", preview.scene_plan[0].visual_summary)

    async def test_structured_scene_plan_is_authoritative_for_purpose_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_configs(tmp)
            service = VimaxVertexStudioService(
                workspace_root=tmp,
                pipeline_cls=PipelineCapturingSharedCharacters,
                screenwriter_cls=FakeStructuredScreenwriter,
            )

            with patch("webui.studio_service._build_chat_model_from_config", return_value=object()), \
                 patch("webui.studio_service.RenderBackend.from_config", return_value=SimpleNamespace(image_generator=object(), video_generator=object())), \
                 patch("webui.studio_service.CharacterExtractor", return_value=FakeSharedCharacterExtractor()):
                preview = await service.build_preview(
                    source_text="lucky day",
                    mode="Idea2Video",
                    platform="TikTok 9:16",
                    style="Cinematic Realistic",
                    custom_style="",
                    scene_count=4,
                    shots_per_scene=2,
                    target_duration_seconds=60,
                )

            self.assertEqual(
                preview.scene_plan[0].purpose,
                "Emre dismisses the mysterious lucky-day notification but remains curious.",
            )
            self.assertEqual(
                preview.scene_plan[0].visual_summary,
                "Emre wakes up, reads the notification, and initially refuses to believe it.",
            )
            self.assertTrue(Path(preview.run_dir, "structured_scene_plan.json").exists())
            self.assertTrue(Path(preview.run_dir, "scene_plan.json").exists())
            self.assertTrue(Path(preview.run_dir, "story.txt").exists())
            self.assertTrue(Path(preview.run_dir, "script.json").exists())

    async def test_structured_scene_plan_rejects_technical_purpose(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_configs(tmp)
            service = VimaxVertexStudioService(
                workspace_root=tmp,
                pipeline_cls=PipelineCapturingSharedCharacters,
                screenwriter_cls=FakeInvalidStructuredScreenwriter,
            )

            with patch("webui.studio_service._build_chat_model_from_config", return_value=object()), \
                 patch("webui.studio_service.RenderBackend.from_config", return_value=SimpleNamespace(image_generator=object(), video_generator=object())), \
                 patch("webui.studio_service.CharacterExtractor", return_value=FakeSharedCharacterExtractor()):
                with self.assertRaisesRegex(RuntimeError, "teknik"):
                    await service.build_preview(
                        source_text="lucky day",
                        mode="Idea2Video",
                        platform="TikTok 9:16",
                        style="Cinematic Realistic",
                        custom_style="",
                        scene_count=4,
                        shots_per_scene=2,
                        target_duration_seconds=60,
                    )

    async def test_preview_merges_extra_storyboard_shots_to_requested_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_configs(tmp)
            service = VimaxVertexStudioService(
                workspace_root=tmp,
                pipeline_cls=PipelineWithTechnicalStoryboardPrompts,
                screenwriter_cls=FakeStructuredScreenwriter,
            )

            with patch("webui.studio_service._build_chat_model_from_config", return_value=object()), \
                 patch("webui.studio_service.RenderBackend.from_config", return_value=SimpleNamespace(image_generator=object(), video_generator=object())), \
                 patch("webui.studio_service.CharacterExtractor", return_value=FakeSharedCharacterExtractor()):
                preview = await service.build_preview(
                    source_text="lucky day",
                    mode="Idea2Video",
                    platform="TikTok 9:16",
                    style="Cinematic Realistic",
                    custom_style="",
                    scene_count=4,
                    shots_per_scene=1,
                    target_duration_seconds=60,
                )

            self.assertEqual(preview.actual_total_shots, 4)
            self.assertTrue(all(card.shot_count == 1 for card in preview.scene_cards))
            self.assertIn("2 mikro shot", preview.status_message)
            raw_storyboard = Path(preview.scene_cards[0].scene_working_dir, "storyboard_raw.json")
            normalized_storyboard = Path(preview.scene_cards[0].storyboard_path)
            self.assertTrue(raw_storyboard.exists())
            self.assertEqual(len(json.loads(raw_storyboard.read_text(encoding="utf-8"))), 2)
            self.assertEqual(len(json.loads(normalized_storyboard.read_text(encoding="utf-8"))), 1)

    async def test_duplicate_character_names_are_collapsed_before_scene_planning(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_configs(tmp)
            service = VimaxVertexStudioService(
                workspace_root=tmp,
                pipeline_cls=PipelineCapturingSharedCharacters,
                screenwriter_cls=FakeStructuredScreenwriter,
            )

            with patch("webui.studio_service._build_chat_model_from_config", return_value=object()), \
                 patch("webui.studio_service.RenderBackend.from_config", return_value=SimpleNamespace(image_generator=object(), video_generator=object())), \
                 patch("webui.studio_service.CharacterExtractor", return_value=FakeDuplicateCharacterExtractor()):
                preview = await service.build_preview(
                    source_text="lucky day",
                    mode="Idea2Video",
                    platform="TikTok 9:16",
                    style="Cinematic Realistic",
                    custom_style="",
                    scene_count=4,
                    shots_per_scene=2,
                    target_duration_seconds=60,
                )

            self.assertEqual(preview.extracted_characters, ["Emre"])
            self.assertTrue(
                all(len(character_set) == 1 for character_set in PipelineCapturingSharedCharacters.received_character_sets)
            )
            shared_characters = Path(preview.run_dir, "characters.json").read_text(encoding="utf-8")
            self.assertIn("Scene-specific wardrobe variants", shared_characters)

    def _write_configs(self, tmp: str) -> None:
        configs = Path(tmp) / "configs"
        configs.mkdir(parents=True, exist_ok=True)
        (configs / "script2video_vertex.yaml").write_text(
            """
video_generator:
  class_path: tools.VideoGeneratorVeoVertex
  init_args:
    project: demo-project
    location: global
    model: veo-3.1-lite-generate-001
    duration_seconds: 4
    aspect_ratio: "9:16"
    resolution: "720p"
    output_gcs_uri: "gs://demo/out"
""".strip(),
            encoding="utf-8",
        )
        (configs / "script2video_vertex_full.yaml").write_text(
            """
chat_model:
  init_args:
    model: gemini-2.5-flash
    model_provider: google_vertexai
    project: demo-project
    location: global
    temperature: 0
  max_requests_per_minute: 500
  max_requests_per_day: 2000

image_generator:
  class_path: tools.ImageGeneratorDummy
  init_args:
    width: 1600
    height: 900
    background_color: "#111827"
    accent_color: "#93c5fd"

video_generator:
  class_path: tools.VideoGeneratorVeoVertex
  init_args:
    project: demo-project
    location: global
    model: veo-3.1-lite-generate-001
    duration_seconds: 4
    aspect_ratio: "9:16"
    resolution: "720p"
    output_gcs_uri: "gs://demo/out"
    allow_text_only_fallback: true

working_dir: .working_dir/script2video_vertex_full
resume_existing_outputs: true
max_concurrent_shot_decompositions: 2
max_concurrent_video_generations: 1
""".strip(),
            encoding="utf-8",
        )
