"""DIOR-RSVG adapter (Zhan et al.).

A referring expression dataset with ~38k expressions over the DIOR dataset.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterable, Mapping

from ..contracts import Box, Sample
from ..log import get_logger
from .base import BaseDataset, first_existing, read_json, read_jsonl

__all__ = ["DiorRSVGDataset"]

log = get_logger(__name__)

class DiorRSVGDataset(BaseDataset):
    """DIOR-RSVG: ~38k referring expressions for remote sensing images."""

    name = "dior_rsvg"
    task = "ground"
    splits = ("train", "val", "test", "testA", "testB")
    homepage = "https://github.com/ZhanYang-nwpu/RSVG-pytorch"
    download_hint = (
        "https://github.com/ZhanYang-nwpu/RSVG-pytorch -- DIOR-RSVG dataset, "
        "point SATQUERY_DATA_DIOR_RSVG at the root"
    )

    image_dirs = ("JPEGImages", "images")
    
    def __init__(self, split: str | None = None, **kwargs: Any) -> None:
        super().__init__(split, **kwargs)
        self.load_stats: dict[str, Any] = {}
        # We don't mandate required_paths strictly at init since it can be .json or .jsonl
        # missing_paths() will do the proper check.
        self.required_paths = ()

    def _json_path(self) -> Path | None:
        candidates = [
            self.path("refer", f"dior_rsvg_{self.split}.json"),
            self.path("refer", f"{self.split}.json"),
            self.path("refer", f"dior_rsvg_{self.split}.jsonl"),
            self.path("refer", f"{self.split}.jsonl"),
            # Some versions might have a single file
            self.path("refer", "dior_rsvg.json"),
            self.path("refer", "dior_rsvg.jsonl"),
        ]
        return first_existing(*candidates)

    def missing_paths(self) -> list[str]:
        if self._json_path() is None:
            return [f"refer/dior_rsvg_{self.split}.json (or similar)"]
        return []

    def _image_dir(self) -> Path:
        found = first_existing(*(self.path(d) for d in self.image_dirs))
        return found if found is not None else self.path("JPEGImages")

    def _load(self) -> Iterable[Sample]:
        json_path = self._json_path()
        if json_path is None:
            raise AssertionError("require_available() should have caught this")

        if json_path.name.endswith(".jsonl"):
            entries = list(read_jsonl(json_path))
        else:
            data = read_json(json_path)
            if isinstance(data, dict):
                # Handle possible wrappers like {"annotations": [...]}
                entries = data.get("annotations", data.get("images", list(data.values())))
                if not isinstance(entries, list):
                    entries = [data]
            else:
                entries = list(data)

        image_dir = self._image_dir()
        
        stats: dict[str, Any] = {
            "n_entries": len(entries),
            "dropped_malformed": 0,
            "dropped_missing_image": 0,
            "dropped_wrong_split": 0,
            "n_images": 0,
        }
        seen_images: set[str] = set()

        for position, entry in enumerate(entries):
            if not isinstance(entry, Mapping):
                stats["dropped_malformed"] += 1
                continue
                
            # If there's a single file, filter by split if available
            entry_split = entry.get("split")
            if entry_split and entry_split != self.split:
                stats["dropped_wrong_split"] += 1
                continue

            img_id = entry.get("image_id", entry.get("img_id"))
            if img_id is None:
                stats["dropped_malformed"] += 1
                continue
            
            img_id_str = str(img_id)
            if img_id_str.endswith(".jpg"):
                img_id_str = img_id_str[:-4]
            
            question = entry.get("expression", entry.get("query"))
            if not question:
                stats["dropped_malformed"] += 1
                continue
            question = str(question).strip()
            
            bbox = entry.get("bbox")
            if not bbox or len(bbox) != 4:
                stats["dropped_malformed"] += 1
                continue
            
            try:
                # Convert coords to float
                coords = [float(x) for x in bbox]
                # If source format is [x, y, w, h] or [x0, y0, x1, y1]
                # We can heuristically check or assume based on values
                # But VOC usually has [xmin, ymin, xmax, ymax]. COCO has [x, y, w, h].
                # If coords[2] is width, it might be smaller than x if x is large.
                # If coords[2] < coords[0] or coords[3] < coords[1], it's definitely [x, y, w, h]
                # Let's check for 'format' key, else fallback to standard logic.
                if entry.get("bbox_format") == "xywh" or (coords[2] < coords[0] or coords[3] < coords[1]):
                    box = Box.from_xywh(*coords)
                else:
                    # In many RS datasets, if w, h are small, it might look like xyxy but it's xywh.
                    # We will assume [x0, y0, x1, y1] directly as VOC format is standard for DIOR,
                    # unless 'w'/'h' implies otherwise.
                    if "w" in entry and "h" in entry and entry.get("w") == coords[2]:
                        box = Box.from_xywh(*coords)
                    else:
                        box = Box(*coords)
            except (TypeError, ValueError):
                stats["dropped_malformed"] += 1
                continue

            # Read XML for image dimensions
            xml_path = self.path("Annotations", f"{img_id_str}.xml")
            width, height = None, None
            if xml_path.exists():
                try:
                    tree = ET.parse(xml_path)
                    size_elem = tree.find("size")
                    if size_elem is not None:
                        w_elem = size_elem.find("width")
                        h_elem = size_elem.find("height")
                        if w_elem is not None and h_elem is not None:
                            width = int(w_elem.text)
                            height = int(h_elem.text)
                except Exception:
                    pass

            image_path = image_dir / f"{img_id_str}.jpg"
            # We don't check image existence per sample for speed, but rely on availability check
            
            seen_images.add(img_id_str)
            
            sample_id = entry.get("id", entry.get("ann_id", f"{img_id_str}_{position}"))

            yield self.make_sample(
                f"{self.name}_{self.split}_{sample_id}",
                question=question,
                boxes=(box,),
                images=(
                    self.image_ref(
                        img_id_str,
                        image_path,
                        modality="optical",
                        width=width,
                        height=height,
                    ),
                ),
                meta={
                    "image_id": img_id_str,
                },
            )

        stats["n_images"] = len(seen_images)
        if stats["dropped_malformed"]:
            log.info(
                "%s/%s: dropped %d malformed entries",
                self.name,
                self.split,
                stats["dropped_malformed"],
            )
        if stats["dropped_wrong_split"]:
            log.info(
                "%s/%s: skipped %d entries belonging to other splits",
                self.name,
                self.split,
                stats["dropped_wrong_split"],
            )
        self.load_stats = stats

    def describe(self) -> dict[str, Any]:
        out = super().describe()
        out["meta"] = dict(self.load_stats)
        return out
