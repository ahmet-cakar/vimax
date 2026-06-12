# AGENTS.md — ViMax Cloud Studio Project Guide

## Project goal

This repository is being adapted into a local "ViMax Cloud Studio" for TikTok/Reels-style video creation.

The target workflow is:

`idea/script -> text plan -> characters -> scene plan -> shot plan -> user approval -> cloud render -> stitched vertical video`

The most important rule: **planning and rendering must stay separate**.

## Non-negotiable safety rules

- Do not trigger Google Cloud, Vertex, Veo, image generation, video generation, uploads, or paid API calls from any "Plan", "Preview", "Dry Run", "Sahne Planı Oluştur", or text-only action.
- Only the explicit user-approved render action may call cloud/video generation.
- Never print, commit, or hardcode API keys, service account JSON, tokens, project secrets, bucket secrets, or local credential paths.
- Preserve existing working entrypoints unless the user explicitly asks to replace them.
- Prefer additive changes over large rewrites.
- Before implementing a multi-file change, explain the plan briefly.
- After changes, run the smallest relevant tests or dry-run commands available.

## Current product direction

The UI should not be a simple "one prompt -> one video" wrapper. It should expose ViMax's real workflow strength:

1. Idea2Video or Script2Video mode
2. Platform selection: TikTok/Reels 9:16 or YouTube 16:9
3. Style selection: Cinematic Realistic, Anime Style, Cartoon, Realistic Warm, TikTok/Reels Comedy, or Custom
4. Scene count
5. Shots per scene
6. Target duration
7. Plan-first text artifact review
8. Separate "Approve and Cloud Render" step

## Scene vs shot rule

- Scene = story segment.
- Shot = camera/video clip inside a scene.
- For TikTok monetization-oriented videos, use 60 seconds as the main target.
- A practical starting layout is `4 scenes x 2 shots = 8 clips`.
- If each cloud clip is about 8 seconds, 8 clips produce about 64 seconds before trimming.

Do not assume exactly 2 or 3 scenes. All scene and shot logic must be dynamic and validated.

## Expected text plan artifact

A good plan should contain:

- project brief
- target platform and aspect ratio
- style
- characters
- high-level story arc
- scene list
- shot list
- duration allocation
- voiceover text
- screen text
- continuity notes
- render readiness status

## UI behavior

When the user clicks "Sahne Planı Oluştur":

- Validate input.
- Build a text plan only.
- Show progress in human language.
- Show parse/validation errors clearly.
- Never call render/generation tools.

When the user clicks "Onayla ve Cloud ile Üret":

- Use the last approved plan.
- Confirm render settings.
- Then call the configured generator.

## Error handling expectations

Avoid raw technical messages such as:

`list index out of range`

Instead show:

- selected scene count
- expected shot count
- actual parsed scene/shot count
- which stage failed
- suggested fix or fallback

## Development style

- Keep functions small and named clearly.
- Avoid hardcoded list indexes for scenes/shots.
- Add dataclasses or typed structures for plan data when useful.
- Keep Turkish UI labels understandable.
- Keep English internal names acceptable if the codebase already uses English.
- Do not add new heavy dependencies unless necessary.
