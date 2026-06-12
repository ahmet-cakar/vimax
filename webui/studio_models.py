from pydantic import BaseModel, Field


class StudioPlanSettings(BaseModel):
    mode: str = Field(...)
    platform: str = Field(...)
    style: str = Field(...)
    custom_style: str = Field(default="")
    scene_count: int = Field(..., ge=1)
    shots_per_scene: int = Field(..., ge=1)
    target_duration_seconds: int = Field(..., ge=1)


class StudioPlanningStage(BaseModel):
    stage: str = Field(...)
    label: str = Field(...)
    status: str = Field(...)


class StudioScenePlan(BaseModel):
    scene_id: str = Field(...)
    title: str = Field(...)
    purpose: str = Field(...)
    duration_seconds: int = Field(..., ge=1)
    expected_shot_count: int = Field(..., ge=1)
    visual_summary: str = Field(...)


class StudioShotPlan(BaseModel):
    scene_id: str = Field(...)
    shot_id: str = Field(...)
    duration_seconds: int = Field(..., ge=1)
    visual_prompt: str = Field(...)
    camera_style: str = Field(...)
    character_action: str = Field(...)
    voiceover: str = Field(...)
    screen_text: str = Field(...)
    mood: str = Field(...)
    continuity_notes: str = Field(...)


class StudioSceneCard(BaseModel):
    scene_number: int = Field(..., ge=1)
    title: str = Field(...)
    visual_prompt: str = Field(...)
    camera_style: str = Field(...)
    mood: str = Field(...)
    duration_seconds: int = Field(..., ge=1)
    shot_count: int = Field(..., ge=1)
    scene_script: str = Field(...)
    scene_working_dir: str = Field(...)
    storyboard_path: str = Field(...)


class StudioPreview(BaseModel):
    run_id: str = Field(...)
    run_dir: str = Field(...)
    preview_path: str = Field(...)
    source_config_path: str = Field(...)
    source_text: str = Field(...)
    project_brief: str = Field(...)
    story: str = Field(...)
    settings: StudioPlanSettings = Field(...)
    scene_count: int = Field(..., ge=1)
    target_duration_seconds: int = Field(..., ge=1)
    expected_total_shots: int = Field(..., ge=1)
    actual_total_shots: int = Field(..., ge=0)
    status_message: str = Field(...)
    planning_stages: list[StudioPlanningStage] = Field(default_factory=list)
    extracted_characters: list[str] = Field(default_factory=list)
    scene_plan: list[StudioScenePlan] = Field(default_factory=list)
    shot_plan: list[StudioShotPlan] = Field(default_factory=list)
    scene_cards: list[StudioSceneCard] = Field(default_factory=list)
    ready_for_generation: bool = Field(default=True)


class StudioRenderResult(BaseModel):
    run_dir: str = Field(...)
    final_video_path: str = Field(...)
    scene_video_paths: list[str] = Field(default_factory=list)
    result_path: str = Field(...)
    export_folder: str = Field(...)
    status_message: str = Field(...)
