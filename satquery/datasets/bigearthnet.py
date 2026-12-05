from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from ..contracts import Sample
from ..log import get_logger
from .base import BaseDataset, first_existing, read_csv_dicts, read_json

log = get_logger(__name__)

__all__ = ["BigEarthNetMMDataset", "BEN19_LABELS", "to_caption"]

BEN19_LABELS: tuple[str, ...] = (
    "Urban fabric",
    "Industrial or commercial units",
    "Arable land",
    "Permanent crops",
    "Pastures",
    "Complex cultivation patterns",
    "Land principally occupied by agriculture, with significant areas of natural vegetation",
    "Agro-forestry areas",
    "Broad-leaved forest",
    "Coniferous forest",
    "Mixed forest",
    "Natural grasslands and sparsely vegetated areas",
    "Moors, heathland and sclerophyllous vegetation",
    "Transitional woodland, shrub",
    "Beaches, dunes, sands",
    "Inland wetlands",
    "Coastal wetlands",
    "Inland waters",
    "Marine waters",
)

def to_caption(labels: Sequence[str]) -> str:
    """Convert a tuple of label strings to a natural language caption."""
    if not labels:
        return "This area is unclassified."
    
    labels_lower = [lab.lower() for lab in labels]
    if len(labels_lower) == 1:
        return f"This area contains {labels_lower[0]}."
    elif len(labels_lower) == 2:
        return f"This area contains {labels_lower[0]} and {labels_lower[1]}."
    else:
        joined = ", ".join(labels_lower[:-1])
        return f"This area contains {joined}, and {labels_lower[-1]}."

class BigEarthNetMMDataset(BaseDataset):
    """BigEarthNet-MM adapter (S1 + S2).
    
    Yields pairs of (optical, sar) images with 19-class multi-label nomenclature.
    """

    name = "bigearthnet_mm"
    task = "fusion_multilabel"
    splits = ("train", "val", "test")
    homepage = "https://bigearth.net/"
    download_hint = "https://bigearth.net/ -- BigEarthNet-MM (S1+S2), point SATQUERY_DATA_BIGEARTHNET_MM at the root"

    def __init__(self, split: str | None = None, **kwargs: Any) -> None:
        super().__init__(split, **kwargs)
        self.required_paths = ()

    def describe(self) -> dict[str, Any]:
        out = super().describe()
        out["meta"] = {
            "classes": list(BEN19_LABELS),
        }
        return out

    def _load(self) -> Iterable[Sample]:
        split_file = first_existing(
            self.path(f"{self.split}.csv"),
            self.path("splits", f"{self.split}.csv"),
            self.path("metadata", f"{self.split}.csv"),
            self.path(f"{self.split}.json"),
        )
        if split_file is None:
            log.warning("%s/%s: No split file found.", self.name, self.split)
            return

        patch_names = []
        if split_file.suffix == ".csv":
            with open(split_file, "r", encoding="utf-8") as f:
                # Handle possible CSV header or extra columns by just taking the first token
                patch_names = [line.strip().split(",")[0] for line in f if line.strip()]
        elif split_file.suffix == ".json":
            data = read_json(split_file)
            if isinstance(data, list):
                patch_names = data
            elif isinstance(data, dict) and "patches" in data:
                patch_names = data["patches"]

        # VERIFY: BigEarthNet-MM expected on-disk layout
        # <root>/
        #   BigEarthNet-S2-v1.0/ or S2/
        #     <patch_name>/
        #       <patch_name>_B01.tif ...
        #   BigEarthNet-S1-v1.0/ or S1/
        #     <patch_name_s1>/
        #       <patch_name_s1>_VV.tif ...
        s2_dir = first_existing(self.path("BigEarthNet-S2-v1.0"), self.path("S2"))
        s1_dir = first_existing(self.path("BigEarthNet-S1-v1.0"), self.path("S1"))

        if not s2_dir or not s1_dir:
            log.warning("%s/%s: S1 or S2 directory not found.", self.name, self.split)
            return

        for patch_name in patch_names:
            s2_patch_dir = s2_dir / patch_name
            if not s2_patch_dir.exists():
                continue

            json_file = s2_patch_dir / f"{patch_name}_labels_metadata.json"
            if not json_file.exists():
                continue

            meta = read_json(json_file)
            labels = tuple(meta.get("labels", []))
            s1_patch_name = meta.get("corresponding_s1", "")

            if not s1_patch_name:
                continue

            s1_patch_dir = s1_dir / s1_patch_name
            if not s1_patch_dir.exists():
                continue

            yield self.make_sample(
                f"{self.name}_{self.split}_{patch_name}",
                labels=labels,
                images=(
                    self.image_ref(
                        patch_name,
                        s2_patch_dir,
                        modality="optical",
                    ),
                    self.image_ref(
                        s1_patch_name,
                        s1_patch_dir,
                        modality="sar",
                    ),
                ),
            )
