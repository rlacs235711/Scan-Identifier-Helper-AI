"""Fuse metadata, BiomedCLIP, and MedGemma body-region labels."""

from __future__ import annotations


def detect_conflicts(metadata_labels: list[str], biomedclip_labels: list[str], medgemma_labels: list[str]) -> dict:
    metadata_set = set(metadata_labels) - {"unknown"}
    ai_set = (set(biomedclip_labels) | set(medgemma_labels)) - {"unknown"}
    if not metadata_set:
        return {"conflict": False, "summary": "Metadata body label unavailable."}
    if not ai_set:
        return {"conflict": False, "summary": "AI body label unavailable."}
    if metadata_set & ai_set:
        return {"conflict": False, "summary": "Metadata and AI outputs partially agree."}
    return {"conflict": True, "summary": "Metadata and AI outputs do not fully agree."}


def fuse_labels(metadata_labels: list[str], biomedclip_result: dict, medgemma_result: dict, modality: str) -> dict:
    biomedclip_labels = list(biomedclip_result.get("positive_labels", []))
    medgemma_labels = list(medgemma_result.get("visible_body_regions", []))
    ai_labels = (set(biomedclip_labels) | set(medgemma_labels)) - {"unknown"}
    shared_ai = (set(biomedclip_labels) & set(medgemma_labels)) - {"unknown"}
    warnings = []

    final = set(shared_ai)
    for item in biomedclip_result.get("top_labels", []):
        if item.get("probability", 0.0) >= 0.45:
            final.add(item["label"])
    for label, confidence in medgemma_result.get("confidence", {}).items():
        if confidence >= 0.6:
            final.add(label)
    if not final and ai_labels:
        final.update(ai_labels)
    if not final:
        final.update(set(metadata_labels) - {"unknown"})
    if not final:
        final.add("unknown")

    if medgemma_result.get("warning"):
        warnings.append(medgemma_result["warning"])
    conflict = detect_conflicts(metadata_labels, biomedclip_labels, medgemma_labels)
    return {
        "modality": modality,
        "metadata_labels": metadata_labels,
        "biomedclip_labels": biomedclip_labels,
        "medgemma_labels": medgemma_labels,
        "final_labels": sorted(final),
        "conflict": conflict["conflict"],
        "conflict_summary": conflict["summary"],
        "warnings": warnings,
    }

