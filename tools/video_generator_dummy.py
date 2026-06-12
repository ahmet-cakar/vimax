import os
import tempfile
from typing import List, Optional

from moviepy import ColorClip

from interfaces.video_output import VideoOutput


class VideoGeneratorDummy:
    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        duration_seconds: float = 2.5,
        fps: int = 24,
    ):
        self.width = width
        self.height = height
        self.duration_seconds = duration_seconds
        self.fps = fps

    async def generate_single_video(
        self,
        prompt: str,
        reference_image_paths: List[str],
        aspect_ratio: str = "16:9",
        duration: Optional[int] = None,
        **kwargs,
    ) -> VideoOutput:
        del aspect_ratio, kwargs

        rgb = _stable_color(prompt=prompt, reference_count=len(reference_image_paths))
        clip = ColorClip(
            size=(self.width, self.height),
            color=rgb,
            duration=float(duration or self.duration_seconds),
        )

        temp_path = ""
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_file:
                temp_path = temp_file.name
            clip.write_videofile(
                temp_path,
                fps=self.fps,
                codec="libx264",
                audio=False,
                logger=None,
            )
            with open(temp_path, "rb") as f:
                data = f.read()
        finally:
            clip.close()
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

        return VideoOutput(fmt="bytes", ext="mp4", data=data)


def _stable_color(prompt: str, reference_count: int) -> tuple[int, int, int]:
    seed = sum(ord(ch) for ch in prompt) + (reference_count * 53)
    return (
        32 + (seed % 160),
        32 + ((seed // 3) % 160),
        32 + ((seed // 7) % 160),
    )
