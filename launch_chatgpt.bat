@echo off
echo === VOC Radar: ChatGPT Profile ===
call conda activate voc-radar
set VOC_CONFIG=profiles\chatgpt\config.yaml
streamlit run src\dashboard.py --server.port 8501
pause
