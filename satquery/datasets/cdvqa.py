"""CDVQA adapter (Change Detection Visual Question Answering)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

from ..contracts import Sample
from ..log import get_logger
from .base import BaseDataset, first_existing, read_json

__all__ = ["CDVQADataset"]

log = get_logger(__name__)

_JSON_DIRS: tuple[str, ...] = ("", "QA", "annotations")
_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


class CDVQADataset(BaseDataset):
    """CDVQA: Change Detection Visual Question Answering."""

    name = "cdvqa"
    task = "change_vqa"
    splits = ("train", "val", "test")
    homepage = "https://github.com/YZHJessica/CDVQA"
    download_hint = (
        "https://github.com/YZHJessica/CDVQA -- clone and point SATQUERY_DATA_CDVQA at the root"
    )

    def __init__(self, split: str | None = None, **kwargs: Any) -> None:
        super().__init__(split, **kwargs)
        self.required_paths = (self._json_name(),)
        self.load_stats: dict[str, Any] = {}

    def _json_name(self) -> str:
        return f"{self.split}_qa.json"

    def _json_path(self) -> Path | None:
        """Locate annotation file across the known layout variants."""
        base1 = self._json_name()
        base2 = f"{self.split}.json"
        
        candidates: list[Path] = []
        for directory in _JSON_DIRS:
            for name in (base1, base2):
                candidates.append(self.path(directory, name) if directory else self.path(name))
        return first_existing(*candidates)

    def missing_paths(self) -> list[str]:
        if self._json_path() is None:
            return [self.required_paths[0]]
        return []

    def _image_dir(self, sub_dir: str) -> Path:
        """Find the image directory for before (A) or after (B)."""
        candidates = [
            self.path("images", sub_dir),
            self.path("Images", sub_dir),
            self.path(sub_dir),
        ]
        found = first_existing(*candidates)
        return found if found is not None else self._root / "images" / sub_dir

    def _image_extension(self, image_dir: Path, probe_id: str) -> str:
        for ext in _IMAGE_EXTENSIONS:
            if (image_dir / f"{probe_id}{ext}").exists():
                return ext
        return _IMAGE_EXTENSIONS[0]

    def _load(self) -> Iterable[Sample]:
        json_path = self._json_path()
        if json_path is None:
            raise AssertionError("require_available() should have caught this")

        payload = read_json(json_path)
        if isinstance(payload, Mapping):
            for key in ("questions", "data", "annotations"):
                if key in payload:
                    payload = payload[key]
                    break
        if isinstance(payload, Mapping):
            payload = list(payload.values())
        if not isinstance(payload, Iterable) or isinstance(payload, (str, bytes)):
            payload = []

        dir_a = self._image_dir("A")
        dir_b = self._image_dir("B")
        ext_a: str | None = None
        ext_b: str | None = None

        stats: dict[str, Any] = {
            "n_questions": 0,
            "dropped_malformed": 0,
        }

        for position, row in enumerate(payload):
            if not isinstance(row, Mapping):
                stats["dropped_malformed"] += 1
                continue

            stats["n_questions"] += 1

            image_id = row.get("image_id")
            if image_id is None:
                image_id = row.get("img_id")
            if image_id is None:
                stats["dropped_malformed"] += 1
                continue
                
            image_id = str(image_id)

            question = str(row.get("question", "")).strip()
            answer = str(row.get("answer", "")).strip()
            
            if not question or not answer:
                stats["dropped_malformed"] += 1
                continue

            qtype = str(row.get("type", row.get("question_type", "unknown"))).strip()

            if ext_a is None:
                ext_a = self._image_extension(dir_a, image_id)
            if ext_b is None:
                ext_b = self._image_extension(dir_b, image_id)

            yield self.make_sample(
                f"{self.name}_{self.split}_{image_id}_{position}",
                question=question,
                answer=answer,
                images=(
                    self.image_ref(
                        f"{image_id}_A",
                        dir_a / f"{image_id}{ext_a}",
                        modality="optical",
                    ),
                    self.image_ref(
                        f"{image_id}_B",
                        dir_b / f"{image_id}{ext_b}",
                        modality="optical",
                    ),
                ),
                meta={
                    "question_type": qtype,
                    "image_id": image_id,
                },
            )

        if stats["dropped_malformed"]:
            log.info(
                "%s/%s: dropped %d malformed rows",
                self.name,
                self.split,
                stats["dropped_malformed"],
            )

        self.load_stats = stats

    def describe(self) -> dict[str, Any]:
        out = super().describe()
        out["meta"] = dict(self.load_stats)
        return out
