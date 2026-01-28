# Environment (REFRAME Maize / Beets YOLO)

## System
- OS: Ubuntu (Linux)
- Python: 3.11.13 (virtual environment: `.venv_yolo`)
- Ultralytics: 8.3.240

## Create environment
```bash
python3.11 -m venv .venv_yolo
source .venv_yolo/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
