# ViMax Cloud Studio — Implementation Plan

## Goal

Turn the current local UI into a ViMax-powered Reels/TikTok planning and rendering studio.

The correct product flow is:

1. User enters idea or script.
2. Studio creates a text plan.
3. User reviews scene and shot plan.
4. User approves.
5. Only then Cloud/Veo rendering starts.
6. Clips are stitched into a vertical 9:16 video.

## Phase 1 — Safety check

- Find the function behind "Sahne Planı Oluştur".
- Confirm it does not call video/image/cloud generation.
- If it does, split planning and render functions.

## Phase 2 — UI upgrade

Add:

- Mode: Idea2Video / Script2Video
- Platform: TikTok/Reels 9:16 / YouTube 16:9
- Style selector
- Scene count
- Shots per scene
- Target duration: 60 / 75 / 90
- Custom style textbox
- Plan status/progress
- Plan validation result

## Phase 3 — Dynamic plan model

Create or adapt internal objects for:

- ProjectBrief
- CharacterSpec
- ScenePlan
- ShotPlan
- RenderPlan

Avoid fixed indexes.

## Phase 4 — Plan generation

Generate:

- high-level plan
- character list
- scene list
- shot list
- voiceover
- screen text
- continuity notes

Plan output must be readable by the user.

## Phase 5 — Validation

Check:

- selected scene count
- expected shots
- total duration
- platform/aspect ratio
- missing visual prompt
- placeholder leakage
- render readiness

## Phase 6 — Render approval

Only approved valid plans can render.

The render button should use the saved/latest valid plan, not regenerate a different hidden plan.

## Phase 7 — Tests

Minimum checks:

- 2 scenes x 1 shot plan
- 4 scenes x 2 shots plan
- 60-second TikTok mode
- plan action with no cloud calls
- render action blocked when no valid plan exists
- invalid/empty idea shows friendly error
