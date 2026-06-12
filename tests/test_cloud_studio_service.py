import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from interfaces.camera import Camera
from interfaces.character import CharacterInScene
from interfaces.shot_description import ShotBriefDescription, ShotDescription
from webui.studio_service import VimaxVertexStudioService


class FakeScreenwriter:
    def __init__(self, chat_model):
        self.chat_model = chat_model

    async def develop_story(self, idea, user_requirement=None):
        return f"Story for {idea} ({user_requirement})"

    async def write_script_based_on_story(self, story, user_requirement=None):
        return [
            "SCENE 1\nA calm opening in a bright studio.",
            "SCENE 2\nA closer emotional continuation with a reveal.",
        ]


class FakeCharacterExtractor:
    async def extract_characters(self, story):
        del story
        return [
            CharacterInScene(
                idx=0,
                identifier_in_scene="Hero",
                is_visible=True,
                static_features="red jacket",
                dynamic_features="confident walk",
            )
        ]


class FakePipeline:
    plan_calls = []
    render_calls = []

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
        del characters, progress, quiet
        self.__class__.plan_calls.append((self.working_dir, script, user_requirement, style))
        character = CharacterInScene(
            idx=0,
            identifier_in_scene="Hero",
            is_visible=True,
            static_features="red jacket",
            dynamic_features="confident walk",
        )
        storyboard = [
            ShotBriefDescription(
                idx=0,
                is_last=False,
                cam_idx=0,
                visual_desc="A wide shot with warm sunlight over the studio floor.",
                audio_desc="gentle room tone",
            ),
            ShotBriefDescription(
                idx=1,
                is_last=True,
                cam_idx=1,
                visual_desc="A close-up reaction as the hero smiles softly.",
                audio_desc="soft uplifting tone",
            ),
        ]
        shot_descriptions = [
            ShotDescription(
                idx=0,
                is_last=False,
                cam_idx=0,
                visual_desc=storyboard[0].visual_desc,
                variation_type="small",
                variation_reason="simple setup",
                ff_desc="opening frame",
                ff_vis_char_idxs=[0],
                lf_desc="ending frame",
                lf_vis_char_idxs=[0],
                motion_desc="subtle dolly in",
                audio_desc=storyboard[0].audio_desc,
            )
        ]
        camera_tree = [Camera(idx=0, active_shot_idxs=[0])]
        return {
            "characters": [character],
            "storyboard": storyboard,
            "shot_descriptions": shot_descriptions,
            "camera_tree": camera_tree,
        }

    async def __call__(self, script, user_requirement, style, characters=None, character_portraits_registry=None, quiet=False, progress=None):
        del characters, character_portraits_registry, quiet, progress
        self.__class__.render_calls.append((self.working_dir, script, user_requirement, style))
        final_video = Path(self.working_dir) / "final_video.mp4"
        final_video.write_text("video", encoding="utf-8")
        return str(final_video)


class FakeQuotaPipeline(FakePipeline):
    async def __call__(self, script, user_requirement, style, characters=None, character_portraits_registry=None, quiet=False, progress=None):
        del script, user_requirement, style, characters, character_portraits_registry, quiet, progress
        raise RuntimeError("429 Resource exhausted")


class CloudStudioServiceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        FakePipeline.plan_calls.clear()
        FakePipeline.render_calls.clear()

    async def test_build_preview_creates_preview_and_never_renders(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_configs(tmp)
            service = VimaxVertexStudioService(
                workspace_root=tmp,
                pipeline_cls=FakePipeline,
                screenwriter_cls=FakeScreenwriter,
            )

            with patch("webui.studio_service._build_chat_model_from_config", return_value=object()), \
                 patch("webui.studio_service.RenderBackend.from_config", return_value=SimpleNamespace(image_generator=object(), video_generator=object())) as backend_factory, \
                 patch("webui.studio_service.CharacterExtractor", return_value=FakeCharacterExtractor()):
                preview = await service.build_preview(
                    source_text="paper airplane",
                    mode="Idea2Video",
                    platform="TikTok 9:16",
                    style="Cinematic Realistic",
                    custom_style="",
                    scene_count=2,
                    shots_per_scene=2,
                    target_duration_seconds=60,
                )

            self.assertEqual(preview.scene_count, 2)
            self.assertEqual(len(preview.scene_cards), 2)
            self.assertEqual(preview.expected_total_shots, 4)
            self.assertEqual(len(preview.shot_plan), 4)
            self.assertTrue(Path(preview.preview_path).exists())
            self.assertEqual(len(FakePipeline.plan_calls), 2)
            self.assertEqual(FakePipeline.render_calls, [])
            backend_factory.assert_not_called()

    async def test_text_stage_reports_vertex_quota_error_without_masking_it(self):
        service = VimaxVertexStudioService()

        async def fail_with_quota_error():
            raise RuntimeError("429 Resource exhausted")

        with self.assertRaisesRegex(RuntimeError, r"Vertex metin modeli kotası.*429"):
            await service._run_text_stage("Storyboard oluşturma", fail_with_quota_error())

    async def test_generate_video_uses_existing_final_output_without_rerender(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_configs(tmp)
            service = VimaxVertexStudioService(
                workspace_root=tmp,
                pipeline_cls=FakePipeline,
                screenwriter_cls=FakeScreenwriter,
            )

            with patch("webui.studio_service._build_chat_model_from_config", return_value=object()), \
                 patch("webui.studio_service.RenderBackend.from_config", return_value=SimpleNamespace(image_generator=object(), video_generator=object())), \
                 patch("webui.studio_service.CharacterExtractor", return_value=FakeCharacterExtractor()):
                preview = await service.build_preview(
                    source_text="paper airplane",
                    mode="Idea2Video",
                    platform="TikTok 9:16",
                    style="Cinematic Realistic",
                    custom_style="",
                    scene_count=2,
                    shots_per_scene=2,
                    target_duration_seconds=60,
                )

            final_path = Path(preview.run_dir) / "final_video.mp4"
            final_path.write_text("ready", encoding="utf-8")
            result = await service.generate_video(run_dir=preview.run_dir)

            self.assertEqual(result.final_video_path, str(final_path))
            self.assertEqual(FakePipeline.render_calls, [])

    async def test_generate_video_renders_each_scene_and_merges_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_configs(tmp)
            service = VimaxVertexStudioService(
                workspace_root=tmp,
                pipeline_cls=FakePipeline,
                screenwriter_cls=FakeScreenwriter,
            )

            with patch("webui.studio_service._build_chat_model_from_config", return_value=object()), \
                 patch("webui.studio_service.RenderBackend.from_config", return_value=SimpleNamespace(image_generator=object(), video_generator=object())), \
                 patch("webui.studio_service.CharacterExtractor", return_value=FakeCharacterExtractor()):
                preview = await service.build_preview(
                    source_text="paper airplane",
                    mode="Idea2Video",
                    platform="TikTok 9:16",
                    style="Cinematic Realistic",
                    custom_style="",
                    scene_count=2,
                    shots_per_scene=2,
                    target_duration_seconds=60,
                )

            def fake_merge(scene_video_paths, final_video_path):
                Path(final_video_path).write_text(json.dumps(scene_video_paths), encoding="utf-8")

            with patch("webui.studio_service._build_chat_model_from_config", return_value=object()), \
                 patch("webui.studio_service.RenderBackend.from_config", return_value=SimpleNamespace(image_generator=object(), video_generator=object())), \
                 patch("webui.studio_service.merge_scene_videos", side_effect=fake_merge):
                result = await service.generate_video(preview=preview)

            self.assertEqual(len(FakePipeline.render_calls), 2)
            self.assertTrue(Path(result.final_video_path).exists())
            merged_payload = json.loads(Path(result.final_video_path).read_text(encoding="utf-8"))
            self.assertEqual(len(merged_payload), 2)

    async def test_generate_video_surfaces_readable_quota_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_configs(tmp)
            service = VimaxVertexStudioService(
                workspace_root=tmp,
                pipeline_cls=FakeQuotaPipeline,
                screenwriter_cls=FakeScreenwriter,
            )

            with patch("webui.studio_service._build_chat_model_from_config", return_value=object()), \
                 patch("webui.studio_service.RenderBackend.from_config", return_value=SimpleNamespace(image_generator=object(), video_generator=object())), \
                 patch("webui.studio_service.CharacterExtractor", return_value=FakeCharacterExtractor()):
                preview = await service.build_preview(
                    source_text="paper airplane",
                    mode="Idea2Video",
                    platform="TikTok 9:16",
                    style="Cinematic Realistic",
                    custom_style="",
                    scene_count=2,
                    shots_per_scene=2,
                    target_duration_seconds=60,
                )

            with self.assertRaisesRegex(RuntimeError, r"Scene 1 render hazırlığında Vertex kotası.*429"):
                await service.generate_video(preview=preview)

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
