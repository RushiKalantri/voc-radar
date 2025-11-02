@echo off
echo === VOC Radar: Spotify Profile ===
call conda activate voc-radar
set VOC_CONFIG=profiles\spotify\config.yaml
streamlit run src\dashboard.py --server.port 8502
pause
