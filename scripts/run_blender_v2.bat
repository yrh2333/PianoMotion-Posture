@echo off
"%~dp0..\.venv\Scripts\python.exe" "%~dp0run_blender_v2.py" %*
exit /b %ERRORLEVEL%
