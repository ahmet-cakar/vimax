# Prompt to start Codex

Use this prompt when starting a new Codex session in this repo:

```text
Read AGENTS.md and use the vimax-cloud-studio skill if available.

First, do not edit files. Inspect the current ViMax Cloud Studio UI and pipeline wiring.

I want to turn the current simple interface into a real ViMax-powered plan-first Reels/TikTok studio.

Check:
- which files define the UI
- which function is called by "Sahne Planı Oluştur"
- whether this function calls any Cloud/Vertex/Veo/render code
- why 4 scenes may cause "list index out of range"
- where scene count, duration, and prompts are hardcoded

Then give me:
1. files inspected
2. architecture summary
3. risk points
4. step-by-step implementation plan
5. the smallest first safe patch

Do not run any cloud/video generation.
Do not modify code until I approve the plan.
```
