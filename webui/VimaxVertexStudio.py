import os
import sys
import subprocess
import importlib.util
import socket
import traceback
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _ensure_project_python() -> None:
    required_modules = ("langchain", "gradio")
    if all(_module_available(module_name) for module_name in required_modules):
        return

    venv_python = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
    current_python = Path(sys.executable).resolve()
    if venv_python.exists() and current_python != venv_python.resolve():
        env = dict(os.environ)
        env["VIMAX_STUDIO_REEXEC"] = "1"
        completed = subprocess.run(
            [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]],
            env=env,
            check=False,
        )
        raise SystemExit(completed.returncode)

    missing = [name for name in required_modules if not _module_available(name)]
    raise RuntimeError(
        "Missing project dependencies in the active Python environment: "
        + ", ".join(missing)
        + ". Run `uv sync` in the ViMax repo, then start again with "
        + "`.venv\\Scripts\\python.exe webui\\VimaxVertexStudio.py`."
    )


if os.environ.get("VIMAX_STUDIO_REEXEC") != "1":
    _ensure_project_python()

from webui.studio_helpers import scene_plan_to_html, shot_plan_to_html, stages_to_markdown
from webui.studio_service import VimaxVertexStudioService


def _import_gradio():
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError(
            "Gradio is not installed. Run the project dependency sync first, then retry "
            "`python webui/VimaxVertexStudio.py`."
        ) from exc
    return gr


def _find_available_port(preferred_port: int, max_attempts: int = 20) -> int:
    for port in range(preferred_port, preferred_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError(
        f"Could not find an empty local port in range {preferred_port}-{preferred_port + max_attempts - 1}."
    )


service = VimaxVertexStudioService(workspace_root=str(REPO_ROOT))


def build_app():
    gr = _import_gradio()

    async def on_build_preview(
        source_text: str,
        mode: str,
        platform: str,
        style: str,
        custom_style: str,
        scene_count: str,
        shots_per_scene: str,
        target_duration: str,
    ):
        try:
            preview = await service.build_preview(
                source_text=source_text,
                mode=mode,
                platform=platform,
                style=style,
                custom_style=custom_style,
                scene_count=int(scene_count),
                shots_per_scene=int(shots_per_scene),
                target_duration_seconds=int(target_duration),
            )
            return (
                preview.model_dump(),
                stages_to_markdown(preview.planning_stages),
                scene_plan_to_html(preview.scene_plan, preview.extracted_characters, preview.project_brief),
                shot_plan_to_html(preview.shot_plan),
                preview.status_message,
                "",
                gr.update(interactive=True),
                None,
                preview.run_dir,
                "",
            )
        except Exception as exc:
            traceback.print_exc()
            return (
                None,
                "Plan stages unavailable.",
                "<div>Scene plan olusturulamadi.</div>",
                "<div>Shot plan olusturulamadi.</div>",
                "",
                service.format_error(exc),
                gr.update(interactive=False),
                None,
                "",
                "",
            )

    async def on_generate(preview_state: dict | None):
        try:
            if not preview_state:
                raise RuntimeError("Once sahne plani olusturun. Generate butonu plan sonrasinda kullanilabilir.")
            result = await service.generate_video(preview=preview_state)
            return (
                result.status_message,
                "",
                result.final_video_path,
                result.run_dir,
                f"Export folder: {result.export_folder}",
            )
        except Exception as exc:
            traceback.print_exc()
            return (
                "",
                service.format_error(exc),
                None,
                "",
                "",
            )

    with gr.Blocks(title="ViMax Cloud Studio") as demo:
        preview_state = gr.State(value=None)

        gr.Markdown(
            """
            # ViMax Cloud Studio
            Plan-first local Gradio studio for ViMax multi-agent planning.
            `Sahne Plani Olustur` only prepares the scene plan.
            `Onayla ve Cloud ile Uret` may consume Google Cloud / Vertex credits.
            """
        )

        with gr.Row():
            source_text = gr.Textbox(
                label="Idea / Script",
                placeholder="Idea2Video icin fikir, Script2Video icin script girin...",
                lines=5,
            )
        with gr.Row():
            mode = gr.Dropdown(
                label="Mod",
                choices=["Idea2Video", "Script2Video"],
                value="Idea2Video",
            )
            platform = gr.Dropdown(
                label="Platform",
                choices=["TikTok 9:16", "YouTube 16:9"],
                value="TikTok 9:16",
            )
            style = gr.Dropdown(
                label="Style",
                choices=["Cinematic Realistic", "Anime Style", "Cartoon", "Realistic Warm", "Custom"],
                value="Cinematic Realistic",
            )
        with gr.Row():
            custom_style = gr.Textbox(
                label="Custom Style",
                placeholder="Only used when Style = Custom",
                lines=2,
            )
        with gr.Row():
            scene_count = gr.Dropdown(
                label="Sahne Sayisi",
                choices=["2", "3", "4"],
                value="4",
            )
            shots_per_scene = gr.Dropdown(
                label="Sahne Basina Shot",
                choices=["1", "2", "3"],
                value="2",
            )
            target_duration = gr.Dropdown(
                label="Hedef Sure",
                choices=["60", "75", "90"],
                value="60",
            )

        with gr.Row():
            build_button = gr.Button("Sahne Plani Olustur", variant="primary")
            generate_button = gr.Button("Onayla ve Cloud ile Uret", variant="secondary", interactive=False)

        status_box = gr.Markdown(label="Durum")
        stages_box = gr.Markdown(label="Plan Progress")
        error_box = gr.Markdown(label="Hata")
        scene_plan_html = gr.HTML(label="Scene Plan")
        shot_plan_html = gr.HTML(label="Shot Plan")
        final_video = gr.Video(label="Final Video")
        run_dir_box = gr.Textbox(label="Run Directory", interactive=False)
        export_box = gr.Textbox(label="Export", interactive=False)

        build_button.click(
            fn=on_build_preview,
            inputs=[source_text, mode, platform, style, custom_style, scene_count, shots_per_scene, target_duration],
            outputs=[
                preview_state,
                stages_box,
                scene_plan_html,
                shot_plan_html,
                status_box,
                error_box,
                generate_button,
                final_video,
                run_dir_box,
                export_box,
            ],
        )
        generate_button.click(
            fn=on_generate,
            inputs=[preview_state],
            outputs=[status_box, error_box, final_video, run_dir_box, export_box],
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    server_name = os.environ.get("VIMAX_STUDIO_HOST", "127.0.0.1")
    requested_port = int(os.environ.get("VIMAX_STUDIO_PORT", "7860"))
    server_port = _find_available_port(requested_port)
    if server_port != requested_port:
        print(f"Port {requested_port} dolu. ViMax Cloud Studio port {server_port} uzerinde aciliyor.")
    app.launch(server_name=server_name, server_port=server_port, inbrowser=False)
