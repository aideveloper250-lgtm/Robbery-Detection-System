import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv

load_dotenv(_ROOT / ".env")

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from robbery_detection.detector import RobberyDetector
from robbery_detection.llm.fusion import FusionLLM
from robbery_detection.reid_export import build_reid_structured_frame
from robbery_detection.utils import draw_detections, save_uploaded_file
from robbery_detection.vlm.classifier import VLMClassifier

st.set_page_config(page_title="YOLO + VLM + Fusion Demo", layout="wide")

st.title("Robbery Demo: YOLO + ByteTrack + Re-ID → VLM → Fusion LLM")
st.caption(
    "Per frame: YOLO/tracker JSON (no Re-ID) goes to the VLM with the same raw frame image; "
    "then structured Re-ID telemetry is fused with the VLM output in a text LLM."
)

DEFAULT_YOLO_MODEL = "models/yolov8n.pt"
DEFAULT_VLM_MODEL = "llama3.2-vision:11b"


@st.cache_resource
def load_detector(model_path: str):
    return RobberyDetector(model_path=model_path)


@st.cache_resource
def load_vlm(model_name: str):
    return VLMClassifier(model_name=model_name)


with st.sidebar:
    st.header("Settings")
    yolo_model = st.text_input("YOLO model", value=DEFAULT_YOLO_MODEL)
    vlm_model = st.text_input("VLM model", value=DEFAULT_VLM_MODEL)
    st.caption(
        "Fusion LLM (OpenAI): configure `OPENAI_FUSION_MODEL`, `OPENAI_API_KEY`, "
        "and optional `OPENAI_BASE_URL` in project `.env`."
    )
    camera_id = st.text_input("Camera ID", value="cam_01")
    conf_threshold = st.slider("YOLO confidence", 0.05, 0.95, 0.25, 0.05)
    fusion_min_vlm_conf = st.slider(
        "Min VLM confidence to run fusion LLM",
        min_value=0.0,
        max_value=1.0,
        value=0.40,
        step=0.05,
        help="Fusion LLM runs only when VLM confidence is strictly greater than this value "
        "(e.g. 0.40 means you need more than 40%).",
    )
    run_pipeline_each_frame = st.checkbox(
        "Run VLM each frame (fusion only above threshold)",
        value=True,
        help="Each frame: VLM always (when enabled). Fusion LLM only if VLM confidence "
        "is above the minimum above — saves API calls on low-confidence frames.",
    )

detector = load_detector(yolo_model)
detector.conf_threshold = conf_threshold
vlm = load_vlm(vlm_model)
fusion_llm = FusionLLM()

uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv", "webm"])


def _process_cache_key() -> Optional[tuple]:
    if not uploaded_file:
        return None
    return (
        uploaded_file.name,
        getattr(uploaded_file, "size", 0),
        round(conf_threshold, 4),
        round(fusion_min_vlm_conf, 4),
        yolo_model,
        camera_id,
        run_pipeline_each_frame,
    )


def _scene_summary_md(d: Dict[str, Any]) -> None:
    st.write(f"**scene_type:** {d.get('scene_type', 'unknown')}")
    st.write(f"**confidence:** {d.get('confidence', 0.0)}")
    st.write(f"**weapon_visually_present:** {d.get('weapon_visually_present', False)}")
    st.write(f"**visual_summary:** {d.get('visual_summary', '')}")


def _vlm_confidence(vlm_result: Dict[str, Any]) -> float:
    try:
        return max(0.0, min(1.0, float(vlm_result.get("confidence", 0.0))))
    except (TypeError, ValueError):
        return 0.0
        
if uploaded_file:
    proc_key = _process_cache_key()
    cached = (
        proc_key is not None
        and st.session_state.get("tracking_proc_key") == proc_key
        and st.session_state.get("tracked_video_path")
    )

    if cached:
        st.success(
            f"Processed {st.session_state.get('tracking_frame_count', 0)} frames "
            "(cached — change settings or re-upload to re-run)."
        )
        st.subheader("Saved tracked video")
        st.video(st.session_state["tracked_video_path"])
        st.subheader("Current frame JSON (last frame — tracker + Re-ID fields)")
        st.json(st.session_state.get("last_live_json", {}))

        last_reid = st.session_state.get("last_reid_structured")
        if last_reid:
            st.subheader("Last Re-ID structured (final frame)")
            st.json(last_reid)

        last_vlm = st.session_state.get("last_vlm_result")
        if last_vlm:
            st.subheader("Last VLM output")
            st.json(last_vlm)

        last_fusion = st.session_state.get("last_fusion_result")
        if last_fusion:
            st.subheader("Last fusion LLM output")
            st.json(last_fusion)

        preview_raw_path = Path(st.session_state.get("vlm_preview_raw_path") or "")
        preview_json: Dict[str, Any] = st.session_state.get("vlm_preview_json") or {}
        yolo_for_vlm = preview_json.get("yolo_output") or {}

        st.markdown("---")
        st.subheader("Re-run VLM + fusion on saved last frame (optional)")
        st.caption(
            "Uses the saved raw frame (same pixels as YOLO), YOLO JSON from that run, "
            "and the saved Re-ID structured snapshot from the final frame."
        )

        if st.button("Run VLM + Fusion on last frame"):
            if not preview_raw_path.exists():
                st.warning("No raw preview frame available.")
            elif not yolo_for_vlm:
                st.warning("No YOLO JSON in session for the last run.")
            elif not last_reid:
                st.warning("No Re-ID structured snapshot — process a video with Re-ID enabled.")
            else:
                with st.spinner("VLM..."):
                    vlm_out = vlm.classify(str(preview_raw_path), yolo_for_vlm)
                st.session_state.last_vlm_result = vlm_out
                vc = _vlm_confidence(vlm_out)
                st.subheader("VLM output")
                st.json(vlm_out)
                st.caption(f"VLM confidence: {vc:.2%} (fusion needs > {fusion_min_vlm_conf:.2%})")
                if vc > fusion_min_vlm_conf:
                    with st.spinner("Fusion LLM..."):
                        fusion_out = fusion_llm.fuse(vlm_out, last_reid)
                    st.session_state.last_fusion_result = fusion_out
                    st.subheader("Fusion output")
                    st.json(fusion_out)
                    _scene_summary_md(fusion_out)
                else:
                    st.info("Fusion LLM skipped — VLM confidence is below the threshold.")

    else:
        video_path = save_uploaded_file(uploaded_file)

        detector.reset_tracking()

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            st.error(f"Could not open video: {video_path}")
        else:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

            with tempfile.NamedTemporaryFile(delete=False, suffix="_tracked.mp4") as tmp_out:
                out_path = Path(tmp_out.name)

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

            st.subheader("Live tracking (YOLOv8 + ByteTrack + Re-ID)")
            frame_placeholder = st.empty()
            json_placeholder = st.empty()
            pipeline_placeholder = st.empty()
            progress = st.progress(0.0, text="Frame 0")

            frame_id = 0
            last_det_json: Optional[Dict[str, Any]] = None
            last_pil_ann: Optional[Image.Image] = None
            last_live_json: Dict[str, Any] = {}
            last_vlm_result: Optional[Dict[str, Any]] = None
            last_fusion_result: Optional[Dict[str, Any]] = None
            last_reid_structured: Optional[Dict[str, Any]] = None
            last_frame_bgr: Optional[np.ndarray] = None

            vlm_raw_tmp = tempfile.NamedTemporaryFile(delete=False, suffix="_yolo_frame.jpg")
            vlm_raw_tmp.close()
            vlm_raw_path = Path(vlm_raw_tmp.name)

            while cap.isOpened():
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                frame_id += 1
                det_json = detector.track_frame(frame_bgr, frame_id=frame_id)
                yolo_out = det_json.get("yolo_output") or {}

                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_ann = draw_detections(Image.fromarray(rgb), det_json)
                ann_rgb = np.asarray(pil_ann)

                frame_placeholder.image(ann_rgb, channels="RGB", use_container_width=True)

                last_live_json = {
                    "frame_id": det_json["frame_id"],
                    "detections": det_json["detections"],
                }
                json_placeholder.json(last_live_json)

                if writer.isOpened():
                    ann_bgr = cv2.cvtColor(ann_rgb, cv2.COLOR_RGB2BGR)
                    writer.write(ann_bgr)

                last_det_json = det_json
                last_pil_ann = pil_ann
                last_frame_bgr = frame_bgr.copy()

                reid_struct = build_reid_structured_frame(
                    frame_id=det_json["frame_id"],
                    camera_id=camera_id,
                    timestamp_iso=None,
                    detections=det_json["detections"],
                    profile_manager=detector.profile_manager,
                    frame_width=det_json.get("frame_width"),
                    frame_height=det_json.get("frame_height"),
                )
                last_reid_structured = reid_struct

                if run_pipeline_each_frame:
                    cv2.imwrite(str(vlm_raw_path), frame_bgr)
                    with st.spinner(f"VLM — frame {frame_id}..."):
                        last_vlm_result = vlm.classify(str(vlm_raw_path), yolo_out)
                    st.session_state.last_vlm_result = last_vlm_result
                    st.session_state.last_reid_structured = reid_struct

                    vlm_conf = _vlm_confidence(last_vlm_result)
                    fusion_ran = False
                    if vlm_conf > fusion_min_vlm_conf:
                        with st.spinner(f"Fusion LLM — frame {frame_id}..."):
                            fusion_out = fusion_llm.fuse(last_vlm_result, reid_struct)
                        last_fusion_result = fusion_out
                        st.session_state.last_fusion_result = fusion_out
                        fusion_ran = True

                    with pipeline_placeholder.container():
                        st.subheader("VLM (current frame)")
                        st.json(last_vlm_result)
                        st.caption(
                            f"VLM confidence: {vlm_conf:.2%} — fusion runs only if "
                            f"> {fusion_min_vlm_conf:.2%}"
                        )
                        if fusion_ran and last_fusion_result is not None:
                            st.subheader("Fusion (current frame)")
                            st.json(last_fusion_result)
                        else:
                            st.info(
                                f"Fusion LLM skipped — VLM confidence {vlm_conf:.2%} is not above "
                                f"{fusion_min_vlm_conf:.2%}."
                            )

                if total_frames > 0:
                    progress.progress(
                        min(frame_id / total_frames, 1.0),
                        text=f"Frame {frame_id} / {total_frames}",
                    )
                else:
                    progress.progress(0.0, text=f"Frame {frame_id}")

            cap.release()
            if writer.isOpened():
                writer.release()
            progress.empty()

            if frame_id == 0:
                st.warning("No frames decoded from the video.")
            else:
                st.success(f"Finished streaming {frame_id} frames (track IDs stable while objects are tracked).")

                preview_raw_path: Optional[Path] = None
                if last_frame_bgr is not None:
                    tmp_raw = tempfile.NamedTemporaryFile(delete=False, suffix="_raw_yolo.jpg")
                    tmp_raw.close()
                    preview_raw_path = Path(tmp_raw.name)
                    cv2.imwrite(str(preview_raw_path), last_frame_bgr)

                if proc_key is not None:
                    st.session_state.tracking_proc_key = proc_key
                    st.session_state.tracked_video_path = str(out_path)
                    st.session_state.tracking_frame_count = frame_id
                    st.session_state.last_live_json = last_live_json
                    st.session_state.vlm_preview_path = str(preview_raw_path) if preview_raw_path else ""
                    st.session_state.vlm_preview_raw_path = str(preview_raw_path) if preview_raw_path else ""
                    st.session_state.vlm_preview_json = last_det_json or {}
                    st.session_state.last_reid_structured = last_reid_structured
                    if last_vlm_result is not None:
                        st.session_state.last_vlm_result = last_vlm_result
                    if last_fusion_result is not None:
                        st.session_state.last_fusion_result = last_fusion_result

                if out_path.exists() and out_path.stat().st_size > 0:
                    st.subheader("Saved tracked video")
                    st.video(str(out_path))

                st.markdown("---")
                if run_pipeline_each_frame and last_fusion_result is not None:
                    st.subheader("Last fusion output (final frame)")
                    st.json(last_fusion_result)
                    _scene_summary_md(last_fusion_result)

                st.subheader("Re-run VLM + fusion on last frame (optional)")
                st.caption("If pipeline-per-frame was off, or you want to re-run on the saved last raw frame.")

                if st.button("Run VLM + Fusion on last frame", key="btn_after_run"):
                    if not preview_raw_path or not preview_raw_path.exists():
                        st.warning("No raw preview frame available.")
                    elif not last_det_json:
                        st.warning("No detection JSON.")
                    elif not last_reid_structured:
                        st.warning("No Re-ID structured snapshot.")
                    else:
                        yolo_only = last_det_json.get("yolo_output") or {}
                        with st.spinner("VLM..."):
                            vlm_out = vlm.classify(str(preview_raw_path), yolo_only)
                        st.session_state.last_vlm_result = vlm_out
                        vc = _vlm_confidence(vlm_out)
                        st.subheader("VLM output")
                        st.json(vlm_out)
                        st.caption(f"VLM confidence: {vc:.2%} (fusion needs > {fusion_min_vlm_conf:.2%})")
                        if vc > fusion_min_vlm_conf:
                            with st.spinner("Fusion LLM..."):
                                fusion_out = fusion_llm.fuse(vlm_out, last_reid_structured)
                            st.session_state.last_fusion_result = fusion_out
                            st.subheader("Fusion output")
                            st.json(fusion_out)
                            _scene_summary_md(fusion_out)
                        else:
                            st.info("Fusion LLM skipped — VLM confidence is below the threshold.")