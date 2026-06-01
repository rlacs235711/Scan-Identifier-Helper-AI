"""Small Streamlit rendering helpers."""

from __future__ import annotations

import html

import streamlit as st


def _pill(text: str, background: str, color: str = "#fff") -> str:
    return (
        f'<span style="display:inline-block;padding:0.28rem 0.55rem;margin:0.15rem;'
        f'border-radius:999px;background:{background};color:{color};font-size:0.88rem;">'
        f"{html.escape(text)}</span>"
    )


def _label_group(title: str, labels: list[str], color: str) -> str:
    label_text = ", ".join(labels) if labels else "none"
    return _pill(f"{title}: {label_text}", color)


def render_label_pills(fusion_result: dict | None) -> None:
    if not fusion_result:
        st.markdown(_pill("Modality: Not analyzed", "#4a5568") + _pill("Body parts: Not analyzed", "#4a5568"), unsafe_allow_html=True)
        return
    html_out = (
        _pill(f"Modality: {fusion_result.get('modality', 'UNKNOWN')}", "#2b6cb0")
        + _label_group("Body Part", fusion_result.get("model_labels", []), "#276749")
    )
    st.markdown(html_out, unsafe_allow_html=True)


def render_model_outputs_table(*results: dict) -> None:
    medgemma_result = results[-1] if results else {}
    with st.expander("All model outputs"):
        if medgemma_result:
            st.subheader("MedGemma")
            st.json({"visible_body_regions": medgemma_result.get("visible_body_regions", [])})
        if not medgemma_result:
            st.caption("No model output yet.")


def render_safe_metadata(metadata: dict, show: bool) -> None:
    if not show:
        return
    with st.expander("Safe DICOM metadata", expanded=False):
        st.json(metadata)


def render_warnings(warnings: list[str]) -> None:
    with st.expander("Warnings"):
        if not warnings:
            st.caption("No warnings.")
            return
        for warning in warnings:
            st.warning(warning)
