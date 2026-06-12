import asyncio
import logging
from typing import List, Optional
from urllib.parse import quote

import google.auth
from google import genai
from google.auth.transport.requests import AuthorizedSession
from google.genai import types
from google.genai.errors import ClientError

from interfaces.video_output import VideoOutput
from utils.rate_limiter import RateLimiter


class VideoGeneratorVeoVertex:
    def __init__(
        self,
        project: str,
        location: str,
        model: str = "veo-3.1-generate-001",
        duration_seconds: int = 3,
        aspect_ratio: str = "9:16",
        resolution: str = "720p",
        output_gcs_uri: str = "",
        poll_interval_seconds: float = 15.0,
        allow_text_only_fallback: bool = False,
        rate_limiter: Optional[RateLimiter] = None,
    ):
        self.project = project
        self.location = location
        self.model = model
        self.duration_seconds = duration_seconds
        self.aspect_ratio = aspect_ratio
        self.resolution = resolution
        self.output_gcs_uri = output_gcs_uri
        self.poll_interval_seconds = poll_interval_seconds
        self.allow_text_only_fallback = allow_text_only_fallback
        self.rate_limiter = rate_limiter
        self._warned_text_only_fallback = False
        self.client = genai.Client(
            vertexai=True,
            project=project,
            location=location,
        )

    async def generate_single_video(
        self,
        prompt: str,
        reference_image_paths: List[str],
        resolution: Optional[str] = None,
        aspect_ratio: Optional[str] = None,
        duration: Optional[int] = None,
        **kwargs,
    ) -> VideoOutput:
        del kwargs
        if reference_image_paths:
            if not self.allow_text_only_fallback:
                raise NotImplementedError(
                    "VideoGeneratorVeoVertex currently supports text-to-video only. "
                    "Image-conditioned Veo can be added later."
                )
            if not self._warned_text_only_fallback:
                warning_message = "Vertex text-only mode: reference images ignored"
                print(warning_message)
                logging.warning(warning_message)
                self._warned_text_only_fallback = True
        if not self.output_gcs_uri:
            raise ValueError(
                "output_gcs_uri is required for Vertex Veo generation so the generated file "
                "can be written to Cloud Storage and downloaded locally."
            )

        logging.info("Calling %s on Vertex AI to generate video...", self.model)

        if self.rate_limiter:
            await self.rate_limiter.acquire()

        config = types.GenerateVideosConfig(
            aspect_ratio=aspect_ratio or self.aspect_ratio,
            duration_seconds=duration or self.duration_seconds,
            resolution=resolution or self.resolution,
            output_gcs_uri=self.output_gcs_uri,
        )

        max_retries = 3
        retry_delay = 5
        operation = None
        for attempt in range(max_retries):
            try:
                operation = self.client.models.generate_videos(
                    model=self.model,
                    prompt=prompt,
                    config=config,
                )
                break
            except ClientError as e:
                if e.status_code == 429 and attempt < max_retries - 1:
                    wait_time = retry_delay * (2 ** attempt)
                    logging.warning(
                        "Vertex video rate limit hit (429), retrying in %ss... (attempt %s/%s)",
                        wait_time,
                        attempt + 1,
                        max_retries,
                    )
                    await asyncio.sleep(wait_time)
                else:
                    raise

        while not operation.done:
            await asyncio.sleep(self.poll_interval_seconds)
            operation = self.client.operations.get(operation)
            logging.info("Vertex video generation is still running...")

        if operation.error:
            raise RuntimeError(f"Vertex video generation failed: {operation.error}")

        if not operation.response or not operation.result.generated_videos:
            raise RuntimeError("Vertex video generation completed but returned no videos.")

        video_uri = operation.result.generated_videos[0].video.uri
        video_bytes = _download_gcs_uri(video_uri)
        return VideoOutput(fmt="bytes", ext="mp4", data=video_bytes)


def _download_gcs_uri(gcs_uri: str) -> bytes:
    if not gcs_uri.startswith("gs://"):
        raise ValueError(f"Expected a gs:// URI from Vertex Veo, got: {gcs_uri}")

    bucket_and_object = gcs_uri[len("gs://") :]
    bucket, object_name = bucket_and_object.split("/", 1)
    encoded_object_name = quote(object_name, safe="")
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{encoded_object_name}?alt=media"

    credentials, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    session = AuthorizedSession(credentials)
    response = session.get(url, timeout=300)
    response.raise_for_status()
    return response.content
