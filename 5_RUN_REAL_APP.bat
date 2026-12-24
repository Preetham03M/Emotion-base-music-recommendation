@echo off
cd /d "%~dp0"
echo Starting Emotion Music app with trained model...
echo Click Start Live Mood in the app for webcam mood detection.
.venv311\Scripts\python.exe app.py --gui
pause
