@'
@echo off
echo Starting Brain Tumor Detection System
pip install streamlit opencv-python pillow numpy scikit-image
streamlit run app.py
'@ | Out-File -FilePath "run_hackathon.bat" -Encoding asciidir *.bat