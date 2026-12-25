"""Local Streamlit research demonstration for ResLSTM-BrainNet."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent / "src"))

from reslstm_brainnet import __version__
from reslstm_brainnet.inference.predictor import BrainMRIPredictor

st.set_page_config(page_title="ResLSTM-BrainNet Research Demo", layout="wide")

st.title("ResLSTM-BrainNet — Brain MRI Classification Research Demo")
st.warning(
    "Research and educational demonstration only. Not clinically validated and not intended for "
    "medical diagnosis or treatment decisions."
)

with st.sidebar:
    st.header("Configuration")
    default_ckpt = "artifacts/experiments/exp05_spatial_reslstm/best_model.pt"
    ckpt_path = st.text_input("Checkpoint path", value=default_ckpt)
    temperature = st.number_input("Calibration temperature", min_value=0.1, max_value=10.0, value=1.0, step=0.05)
    abstain_thresh = st.slider("Abstention confidence threshold", 0.0, 0.99, 0.70, 0.05)
    show_gradcam = st.checkbox("Compute Grad-CAM attribution", value=True)
    st.caption(f"Package version: `{__version__}` | In-memory only (no uploaded data retained)")

uploaded = st.file_uploader("Upload a 2D brain MRI image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    ckpt = Path(ckpt_path)
    if not ckpt.exists():
        st.error(f"Checkpoint not found at `{ckpt}`. Train a model first or select a valid `.pt` file.")
    else:
        tmp_img = Image.open(uploaded).convert("RGB")
        # Save temporarily in memory-backed path only for predictor call? Better: pass PIL or temp
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
            tmp_img.save(tmp.name)
            predictor = BrainMRIPredictor(
                checkpoint_path=ckpt,
                temperature=temperature,
                abstention_threshold=abstain_thresh,
            )
            res = predictor.predict_image(tmp.name, with_gradcam=show_gradcam)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Input MRI")
            st.image(tmp_img, use_container_width=True)
        with col2:
            if show_gradcam and res.gradcam_heatmap is not None:
                st.subheader("Grad-CAM Attribution (Model Focus Only)")
                import matplotlib.cm as cm

                cmap = cm.get_cmap("jet")(res.gradcam_heatmap)[:, :, :3]
                base = np.asarray(tmp_img, dtype=np.float32) / 255.0
                overlay = np.clip(0.55 * base + 0.45 * cmap, 0.0, 1.0)
                st.image(overlay, use_container_width=True)
                st.caption("Grad-CAM reflects model feature attribution, not true tumor segmentation.")

        st.subheader("Prediction & Uncertainty")
        if res.abstained:
            st.error(
                f"**ABSTAIN** (Max confidence {res.confidence:.2%} < threshold {abstain_thresh:.0%})"
            )
        else:
            st.success(f"**Predicted Class**: `{res.predicted_class}` (Confidence: {res.confidence:.2%})")

        prob_df = pd.DataFrame(
            [{"Class": k, "Probability": v} for k, v in res.probabilities.items()]
        ).sort_values("Probability", ascending=False)
        st.bar_chart(prob_df.set_index("Class"))

        meta_file = ckpt.parent / "experiment_metadata.json"
        if meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            st.caption(
                f"Model: `{meta['config']['model']['model_type']}` | "
                f"Git SHA: `{meta.get('git_sha', 'unknown')[:8]}` | "
                f"Note: Softmax scores are not medically calibrated diagnostic certainty."
            )
