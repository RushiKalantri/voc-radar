@echo off
echo === VOC Radar: Uber Profile ===
call conda activate voc-radar
set VOC_CONFIG=profiles\uber\config.yaml
streamlit run src\dashboard.py --server.port 8503
pause
