import asyncio
import io
import json
import os
from contextlib import redirect_stderr, redirect_stdout

import yaml

from interfaces import Camera, CharacterInScene, ShotBriefDescription, ShotDescription
from pipelines.script2video_pipeline import Script2VideoPipeline
from tools.render_backend import RenderBackend


script = \
"""
INT. MINIMAL STUDIO - DAY
A presenter stands in a clean studio with a glowing blue background panel.
Presenter: This is a fully local ViMax dummy render test.
The presenter raises a hand slightly and smiles at the camera.
"""
user_requirement = \
"""
Keep it to a single simple shot for local smoke testing.
"""
style = "Dummy Placeholder Style"


def seed_dummy_artifacts(working_dir: str) -> None:
    os.makedirs(working_dir, exist_ok=True)
    os.makedirs(os.path.join(working_dir, "shots", "0"), exist_ok=True)

    characters = [
        CharacterInScene(
            idx=0,
            identifier_in_scene="Presenter",
            is_visible=True,
            static_features="short dark hair, neutral face, average build",
            dynamic_features="wearing a blue jacket over a black shirt",
        )
    ]
    storyboard = [
        ShotBriefDescription(
            idx=0,
            is_last=True,
            cam_idx=0,
            visual_desc="Medium shot of <Presenter> centered in frame, facing the camera, inside a minimalist studio with a blue luminous panel in the background.",
            audio_desc='[Speaker] Presenter (Calm): "This is a fully local ViMax dummy render test."',
        )
    ]
    shot_descriptions = [
        ShotDescription(
            idx=0,
            is_last=True,
            cam_idx=0,
            visual_desc="Medium shot of <Presenter> centered in frame, facing the camera, inside a minimalist studio with a blue luminous panel in the background.",
            variation_type="small",
            variation_reason="Single smoke-test shot with minor motion only.",
            ff_desc="Medium shot. <Presenter> stands centered, facing camera, hands relaxed, blue light panel behind.",
            ff_vis_char_idxs=[0],
            lf_desc="Medium shot. <Presenter> remains centered, still facing camera, with a slight smile and one hand raised.",
            lf_vis_char_idxs=[0],
            motion_desc='Static camera. The presenter raises one hand slightly and smiles while maintaining position.',
            audio_desc='[Speaker] Presenter (Calm): "This is a fully local ViMax dummy render test."',
        )
    ]
    camera_tree = [
        Camera(
            idx=0,
            active_shot_idxs=[0],
            parent_cam_idx=None,
            parent_shot_idx=None,
            reason="Root camera for the local dummy smoke test.",
            is_parent_fully_covers_child=None,
            missing_info=None,
        )
    ]
    first_frame_selector_output = {
        "reference_image_path_and_text_pairs": [],
        "text_prompt": "Create a clean placeholder first frame for the local ViMax dummy smoke test.",
    }

    _write_json(os.path.join(working_dir, "characters.json"), [item.model_dump() for item in characters])
    _write_json(os.path.join(working_dir, "storyboard.json"), [item.model_dump() for item in storyboard])
    _write_json(
        os.path.join(working_dir, "shots", "0", "shot_description.json"),
        shot_descriptions[0].model_dump(),
    )
    _write_json(os.path.join(working_dir, "camera_tree.json"), [item.model_dump() for item in camera_tree])
    _write_json(
        os.path.join(working_dir, "shots", "0", "first_frame_selector_output.json"),
        first_frame_selector_output,
    )


def _write_json(path: str, payload) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


async def main():
    with open("configs/script2video_dummy.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    backend = RenderBackend.from_config(config)
    working_dir = config["working_dir"]
    seed_dummy_artifacts(working_dir)

    pipeline = Script2VideoPipeline(
        chat_model=object(),
        image_generator=backend.image_generator,
        video_generator=backend.video_generator,
        working_dir=working_dir,
    )
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        final_video_path = await pipeline(
            script=script,
            user_requirement=user_requirement,
            style=style,
            quiet=True,
        )
    print(f"Dummy final video saved to: {final_video_path}")


if __name__ == "__main__":
    asyncio.run(main())
