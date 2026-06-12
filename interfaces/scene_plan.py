from pydantic import BaseModel, Field


class StructuredScenePlan(BaseModel):
    scene_number: int = Field(
        ...,
        ge=1,
        description="The 1-based scene number.",
    )
    title: str = Field(
        ...,
        description="A short, user-facing scene title without camera terminology.",
    )
    purpose: str = Field(
        ...,
        description="One short sentence explaining the scene's dramatic function in the story.",
    )
    scene_summary: str = Field(
        ...,
        description="One or two concise sentences explaining what happens in the scene.",
    )
    script: str = Field(
        ...,
        description="The complete screenplay text used for storyboard and render planning.",
    )
    is_montage: bool = Field(
        default=False,
        description="Whether the scene intentionally combines multiple locations or rapid story beats as a montage.",
    )
