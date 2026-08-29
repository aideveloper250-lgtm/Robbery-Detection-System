# Robbery Detection

Demo pipeline: **YOLOv8** + **ByteTrack** for short-term tracks, a **profile / ReID** layer for persistent `person_id`, and optional **LLaMA 3.2 Vision** (via Ollama) for incident classification.

## Layout

- `robbery_detection/` — core package (detector, matchers, VLM helpers)
- `config/` — ByteTrack YAML
- `streamlit_app/` — Streamlit UI
- `models/` — place weight files here (see `models/README.txt`)

## Setup

```bash
python -m venv venv
venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

Download a YOLO checkpoint (e.g. `yolov8n.pt`) into `models/` or set the path in the app sidebar.

Ensure [Ollama](https://ollama.com/) is running if you use the VLM step, with a vision model pulled (e.g. `llama3.2-vision:11b`).

## Run the app

From the repository root:

```bash
streamlit run streamlit_app/app.py
```

## Requirements

See `requirements.txt`.
