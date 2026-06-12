import asyncio
import logging
from typing import List, Optional

from PIL import Image
from google import genai
from google.genai import types
from google.genai.errors import ClientError
from tenacity import retry, stop_after_attempt

from interfaces.image_output import ImageOutput
from utils.rate_limiter import RateLimiter
from utils.retry import after_func


class ImageGeneratorNanobananaVertex:
    def __init__(
        self,
        project: str,
        location: str,
        model: str = "gemini-2.5-flash-image",
        rate_limiter: Optional[RateLimiter] = None,
    ):
        self.project = project
        self.location = location
        self.model = model
        self.rate_limiter = rate_limiter
        self.client = genai.Client(
            vertexai=True,
            project=project,
            location=location,
        )

    @retry(stop=stop_after_attempt(3), after=after_func)
    async def generate_single_image(
        self,
        prompt: str,
        reference_image_paths: List[str] = [],
        aspect_ratio: Optional[str] = "16:9",
        **kwargs,
    ) -> ImageOutput:
        del kwargs
        logging.info("Calling %s on Vertex AI to generate image...", self.model)

        if self.rate_limiter:
            await self.rate_limiter.acquire()

        reference_images = [Image.open(path) for path in reference_image_paths]

        max_retries = 3
        retry_delay = 5
        response = None
        for attempt in range(max_retries):
            try:
                response = await self.client.aio.models.generate_content(
                    model=self.model,
                    contents=reference_images + [prompt],
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE"],
                        image_config=types.ImageConfig(
                            aspect_ratio=aspect_ratio,
                        ),
                    ),
                )
                break
            except ClientError as e:
                if e.status_code == 429 and attempt < max_retries - 1:
                    wait_time = retry_delay * (2 ** attempt)
                    logging.warning(
                        "Vertex image rate limit hit (429), retrying in %ss... (attempt %s/%s)",
                        wait_time,
                        attempt + 1,
                        max_retries,
                    )
                    await asyncio.sleep(wait_time)
                else:
                    raise

        image = None
        text = ""
        for part in response.candidates[0].content.parts:
            if part.text is not None:
                text += part.text
            elif part.inline_data is not None:
                image = part.as_image()

        if image is None:
            logging.error("No image generated. The response text is: %s", text)
            raise ValueError("No image generated")

        return ImageOutput(fmt="pil", ext="png", data=image)
