import textwrap
from typing import List, Optional

from PIL import Image, ImageDraw

from interfaces.image_output import ImageOutput


class ImageGeneratorDummy:
    def __init__(
        self,
        width: int = 1600,
        height: int = 900,
        background_color: str = "#1f2937",
        accent_color: str = "#60a5fa",
    ):
        self.width = width
        self.height = height
        self.background_color = background_color
        self.accent_color = accent_color

    async def generate_single_image(
        self,
        prompt: str,
        reference_image_paths: List[str] = [],
        aspect_ratio: Optional[str] = "16:9",
        **kwargs,
    ) -> ImageOutput:
        image = Image.new("RGB", (self.width, self.height), self.background_color)
        draw = ImageDraw.Draw(image)

        margin = 48
        draw.rectangle(
            [(margin, margin), (self.width - margin, self.height - margin)],
            outline=self.accent_color,
            width=6,
        )

        lines = [
            "ViMax Dummy Image",
            f"aspect_ratio={aspect_ratio}",
            f"references={len(reference_image_paths)}",
            "",
        ]
        lines.extend(textwrap.wrap(prompt.strip() or "(empty prompt)", width=48)[:12])
        text = "\n".join(lines)

        draw.multiline_text(
            (margin + 24, margin + 24),
            text,
            fill="white",
            spacing=10,
        )

        return ImageOutput(fmt="pil", ext="png", data=image)
