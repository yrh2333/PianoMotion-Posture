@echo off
"%~dp0..\.venv\Scripts\python.exe" "%~dp0run_blender_v2.py" "%~dp0..\assets\scene\scene.blend" --python "%~dp0..\corridor\blender_rlhf_panel.py"
