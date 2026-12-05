"""VRSBench dataset adapters.

Implements adapters for the three tasks supported by VRSBench:
- VQA (10 question types)
- Image Captioning
- Visual Grounding (Referring Expression Comprehension)

Annotations can typically be stored as JSON or JSONL format.
The implementation probes for standard directories (`annotations/`, `json/`, etc.)
and automatically adapts to file structures seen in wild distributions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

from ..contracts import Box, Sample
from ..log import get_logger
from .base import BaseDataset, first_existing, read_csv_dicts, read_json, read_jsonl

__all__ = ["VRSBenchVQADataset", "VRSBenchCaptionDataset", "VRSBenchGroundDataset"]

log = get_logger(__name__)

# VERIFY: Expected directory layout variants
_JSON_DIRS: tuple[str, ...] = ("", "annotations", "json", "jsons", "text")
_IMAGE_DIRS: tuple[str, ...] = ("images", "Images", "")
_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".png", ".tif", ".tiff", ".jpeg")


class _VRSBenchDataset(BaseDataset):
    """Shared logic for VRSBench datasets."""

    splits = ("train", "val", "test")
    homepage = "https://github.com/lx709/VRSBench"
    prefix = ""

    def __init__(self, split: str | None = None, **kwargs: Any) -> None:
        super().__init__(split, **kwargs)
        # VERIFY: whether the datasets are provided as JSON or JSONL
        self.required_paths = (f"{self.prefix}_{self.split}.json or .jsonl",)

    def _annotation_path(self) -> Path | None:
        candidates = []
        for d in _JSON_DIRS:
            for ext in (".json", ".jsonl"):
                name = f"{self.prefix}_{self.split}{ext}"
                candidates.append(self.path(d, name) if d else self.path(name))
        return first_existing(*candidates)

    def missing_paths(self) -> list[str]:
        if self._annotation_path() is None:
            return list(self.required_paths)
        return []

    def _image_dir(self) -> Path:
        found = first_existing(*(self.path(d) for d in _IMAGE_DIRS))
        return found if found is not None else self._root

    def _load_rows(self, path: Path) -> Iterable[Mapping[str, Any]]:
        """Parse annotations, tolerating common encapsulation formats."""
        if path.suffix == ".jsonl":
            yield from read_jsonl(path)
        else:
            payload = read_json(path)
            if isinstance(payload, Mapping):
                # VERIFY: keys containing actual list of records
                for k in ("annotations", "questions", "data"):
                    if k in payload:
                        payload = payload[k]
                        break
            if isinstance(payload, Mapping):
                yield from payload.values()
            elif isinstance(payload, (list, tuple)):
                yield from payload

    def _probe_image_extension(self, image_dir: Path, probe_id: str) -> str:
        for ext in _IMAGE_EXTENSIONS:
            if (image_dir / f"{probe_id}{ext}").exists():
                return ext
        return _IMAGE_EXTENSIONS[0]

    def _image_path(self, image_dir: Path, row: Mapping[str, Any], ext_cache: list[str | None]) -> Path | None:
        # VERIFY: if explicit filename is given, use it
        if "filename" in row:
            return image_dir / str(row["filename"])
        
        img_id = str(row.get("image_id", ""))
        if not img_id:
            return None
            
        if ext_cache[0] is None:
            ext_cache[0] = self._probe_image_extension(image_dir, img_id)
            
        return image_dir / f"{img_id}{ext_cache[0]}"


class VRSBenchVQADataset(_VRSBenchDataset):
    """VRSBench VQA dataset adapter.
    
    Parses VQA annotations (10-type taxonomy).
    Expected fields: image_id/filename, question, answer, question_type.
    """

    name = "vrsbench_vqa"
    task = "vqa"
    prefix = "vqa"
    download_hint = "https://github.com/lx709/VRSBench -- clone the repo and point SATQUERY_DATA_VRSBENCH_VQA at the root"

    def _load(self) -> Iterable[Sample]:
        ann_path = self._annotation_path()
        if ann_path is None:  # pragma: no cover
            return
            
        image_dir = self._image_dir()
        ext_cache: list[str | None] = [None]
        
        stats = {"dropped_malformed": 0}
        
        for i, row in enumerate(self._load_rows(ann_path)):
            if not isinstance(row, Mapping):
                stats["dropped_malformed"] += 1
                continue
                
            question = str(row.get("question", "")).strip()
            answer = str(row.get("answer", "")).strip()
            
            if not question or not answer:
                stats["dropped_malformed"] += 1
                continue
                
            img_path = self._image_path(image_dir, row, ext_cache)
            if img_path is None:
                stats["dropped_malformed"] += 1
                continue
                
            img_id_str = str(row.get("image_id", row.get("filename", f"vqa_{i}")))
            sample_id = f"{self.name}_{self.split}_{row.get('id', i)}"
            
            yield self.make_sample(
                sample_id,
                question=question,
                answer=answer,
                images=(self.image_ref(img_id_str, img_path, modality="optical"),),
                meta={"question_type": row.get("question_type", "unknown")},
            )
            
        if stats["dropped_malformed"]:
            log.warning("%s/%s: dropped %d malformed rows", self.name, self.split, stats["dropped_malformed"])


class VRSBenchCaptionDataset(_VRSBenchDataset):
    """VRSBench Image Captioning dataset adapter.
    
    Expected fields: image_id/filename, caption.
    """

    name = "vrsbench_caption"
    task = "caption"
    prefix = "caption"
    download_hint = "https://github.com/lx709/VRSBench -- clone the repo and point SATQUERY_DATA_VRSBENCH_CAPTION at the root"

    def _load(self) -> Iterable[Sample]:
        ann_path = self._annotation_path()
        if ann_path is None:  # pragma: no cover
            return
            
        image_dir = self._image_dir()
        ext_cache: list[str | None] = [None]
        
        stats = {"dropped_malformed": 0}
        
        for i, row in enumerate(self._load_rows(ann_path)):
            if not isinstance(row, Mapping):
                stats["dropped_malformed"] += 1
                continue
                
            caption = str(row.get("caption", "")).strip()
            
            if not caption:
                stats["dropped_malformed"] += 1
                continue
                
            img_path = self._image_path(image_dir, row, ext_cache)
            if img_path is None:
                stats["dropped_malformed"] += 1
                continue
                
            img_id_str = str(row.get("image_id", row.get("filename", f"cap_{i}")))
            sample_id = f"{self.name}_{self.split}_{row.get('id', i)}"
            
            yield self.make_sample(
                sample_id,
                answer=caption,
                images=(self.image_ref(img_id_str, img_path, modality="optical"),),
            )
            
        if stats["dropped_malformed"]:
            log.warning("%s/%s: dropped %d malformed rows", self.name, self.split, stats["dropped_malformed"])


class VRSBenchGroundDataset(_VRSBenchDataset):
    """VRSBench Visual Grounding dataset adapter.
    
    Expected fields: image_id/filename, expression/question, bbox [x, y, w, h].
    """

    name = "vrsbench_ground"
    task = "ground"
    prefix = "ground"
    download_hint = "https://github.com/lx709/VRSBench -- clone the repo and point SATQUERY_DATA_VRSBENCH_GROUND at the root"

    def _load(self) -> Iterable[Sample]:
        ann_path = self._annotation_path()
        if ann_path is None:  # pragma: no cover
            return
            
        image_dir = self._image_dir()
        ext_cache: list[str | None] = [None]
        
        stats = {"dropped_malformed": 0}
        
        for i, row in enumerate(self._load_rows(ann_path)):
            if not isinstance(row, Mapping):
                stats["dropped_malformed"] += 1
                continue
                
            # VERIFY: Some datasets use question, others expression
            expression = str(row.get("expression", row.get("question", ""))).strip()
            
            if not expression:
                stats["dropped_malformed"] += 1
                continue
                
            bbox_raw = row.get("bbox")
            if not isinstance(bbox_raw, (list, tuple)) or len(bbox_raw) != 4:
                stats["dropped_malformed"] += 1
                continue
                
            try:
                x, y, w, h = map(float, bbox_raw)
                box = Box.from_xywh(x, y, w, h)
            except (ValueError, TypeError):
                stats["dropped_malformed"] += 1
                continue
                
            img_path = self._image_path(image_dir, row, ext_cache)
            if img_path is None:
                stats["dropped_malformed"] += 1
                continue
                
            img_id_str = str(row.get("image_id", row.get("filename", f"grnd_{i}")))
            sample_id = f"{self.name}_{self.split}_{row.get('id', i)}"
            
            yield self.make_sample(
                sample_id,
                question=expression,
                boxes=(box,),
                images=(self.image_ref(img_id_str, img_path, modality="optical"),),
            )
            
        if stats["dropped_malformed"]:
            log.warning("%s/%s: dropped %d malformed rows", self.name, self.split, stats["dropped_malformed"])
