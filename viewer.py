"""Streamlit DICOM viewer components."""

from __future__ import annotations

import base64
import io
import json

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image


def render_empty_viewer(height: int = 520) -> None:
    st.markdown(
        f"""
        <div style="height:{height}px;background:#000;border:1px solid #222;
                    display:flex;align-items:center;justify-content:center;color:#888;">
            No DICOM series loaded
        </div>
        """,
        unsafe_allow_html=True,
    )


def prepare_display_image(
    slice_array: np.ndarray,
    modality: str,
    window_level: float | None = None,
    window_width: float | None = None,
    percentile_low: float = 1.0,
    percentile_high: float = 99.0,
    monochrome1: bool = False,
) -> np.ndarray:
    image = slice_array.astype(np.float32, copy=False)
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros_like(image, dtype=np.uint8)
    if modality == "CT":
        level = 40.0 if window_level is None else float(window_level)
        width = 400.0 if window_width is None else max(float(window_width), 1.0)
        low, high = level - width / 2, level + width / 2
    else:
        pct_low = float(np.clip(percentile_low, 0.0, 100.0))
        pct_high = float(np.clip(percentile_high, 0.0, 100.0))
        if pct_high <= pct_low:
            pct_high = min(pct_low + 1.0, 100.0)
        low, high = np.percentile(finite, [pct_low, pct_high])
        if high <= low:
            low, high = float(np.min(finite)), float(np.max(finite))
    image = np.clip(image, low, high)
    image = (image - image.min()) / max(float(image.max() - image.min()), 1e-6)
    if monochrome1:
        image = 1.0 - image
    return (image * 255).astype(np.uint8)


def _image_to_data_url(image: np.ndarray, max_dim: int = 768) -> str:
    pil_image = Image.fromarray(image)
    if max(pil_image.size) > max_dim:
        pil_image.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=80, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _render_scrollable_stack(images: list[np.ndarray], start_index: int, height: int = 520) -> None:
    image_urls = [_image_to_data_url(image) for image in images]
    start_index = int(np.clip(start_index, 0, len(images) - 1))

    components.html(
        f"""
        <style>
          html, body {{
            margin: 0;
            padding: 0;
            overflow: hidden;
            background: #000;
          }}
          #viewer {{
            align-items: center;
            background: #000;
            border: 1px solid #222;
            box-sizing: border-box;
            cursor: ns-resize;
            display: flex;
            height: {height}px;
            justify-content: center;
            overflow: hidden;
            position: relative;
            width: 100%;
          }}
          #viewer:focus {{
            outline: 2px solid rgba(255, 48, 48, 0.75);
            outline-offset: -2px;
          }}
          #slice-image {{
            display: block;
            max-height: 100%;
            max-width: 100%;
            object-fit: contain;
          }}
          #slice-label {{
            background: rgba(0, 0, 0, 0.85);
            border: 1px solid rgba(255, 40, 40, 0.95);
            border-radius: 4px;
            color: #ff3030;
            font: 700 16px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            left: 10px;
            padding: 6px 10px;
            pointer-events: none;
            position: absolute;
            top: 10px;
            z-index: 10;
          }}
        </style>
        <div id="viewer" tabindex="0" aria-label="DICOM slice viewer">
          <div id="slice-label">Slice 1 / 1</div>
          <img id="slice-image" alt="DICOM slice" />
        </div>
        <script>
          const images = {json.dumps(image_urls)};
          const imageEl = document.getElementById("slice-image");
          const labelEl = document.getElementById("slice-label");
          const viewer = document.getElementById("viewer");
          let index = {start_index};
          let wheelAccumulator = 0;

          function setIndex(nextIndex) {{
            if (!images.length) {{
              return;
            }}
            index = Math.max(0, Math.min(images.length - 1, nextIndex));
            imageEl.src = images[index];
            labelEl.textContent = `Slice ${{index + 1}} / ${{images.length}}`;
          }}

          viewer.addEventListener("wheel", (event) => {{
            event.preventDefault();
            viewer.focus();
            wheelAccumulator += event.deltaY;
            if (Math.abs(wheelAccumulator) < 18) {{
              return;
            }}
            setIndex(index + (wheelAccumulator > 0 ? 1 : -1));
            wheelAccumulator = 0;
          }}, {{ passive: false }});

          viewer.addEventListener("mouseenter", () => {{
            viewer.focus();
          }});

          viewer.addEventListener("keydown", (event) => {{
            if (event.key === "ArrowDown") {{
              event.preventDefault();
              setIndex(index + 1);
            }} else if (event.key === "ArrowUp") {{
              event.preventDefault();
              setIndex(index - 1);
            }}
          }});

          setIndex(index);
        </script>
        """,
        height=height,
    )


def render_dicom_viewer(series_data: dict) -> None:
    volume = series_data["volume"]
    metadata = series_data.get("metadata", {})
    modality = metadata.get("Modality", "UNKNOWN")
    if modality == "CT":
        c1, c2 = st.columns(2)
        window_level = c1.slider("Window level", -1000, 1000, 40, 5)
        window_width = c2.slider("Window width", 1, 2000, 400, 5)
        percentile_low = 1.0
        percentile_high = 99.0
    else:
        window_level = None
        window_width = None
        c1, c2 = st.columns(2)
        percentile_low = c1.slider("Lower percentile", 0.0, 20.0, 1.0, 0.5)
        percentile_high = c2.slider("Upper percentile", 80.0, 100.0, 99.0, 0.5)

    if volume.shape[0] == 1:
        st.caption("Single image series")
        index = 0
        image = prepare_display_image(
            volume[index],
            modality,
            window_level=window_level,
            window_width=window_width,
            percentile_low=percentile_low,
            percentile_high=percentile_high,
            monochrome1=series_data.get("monochrome1", False),
        )
        st.image(image, clamp=True, use_container_width=True)
        return

    if "dicom_slice_index" not in st.session_state or st.session_state.dicom_slice_index >= volume.shape[0]:
        st.session_state.dicom_slice_index = volume.shape[0] // 2
    current_index = int(np.clip(st.session_state.dicom_slice_index, 0, volume.shape[0] - 1))
    st.caption("v4 scroll viewer active: hover over the image, then use mouse wheel or up/down arrows")
    images = [
        prepare_display_image(
            volume[index],
            modality,
            window_level=window_level,
            window_width=window_width,
            percentile_low=percentile_low,
            percentile_high=percentile_high,
            monochrome1=series_data.get("monochrome1", False),
        )
        for index in range(volume.shape[0])
    ]
    _render_scrollable_stack(images, start_index=current_index)
