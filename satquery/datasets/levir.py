from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ..contracts import Sample
from ..log import get_logger
from .base import BaseDataset, as_tuple, first_existing, read_json, read_jsonl

logger = get_logger(__name__)


class LevirCCDataset(BaseDataset):
    """
    LEVIR-CC dataset for remote sensing image change captioning.
    Contains 5 reference captions per bi-temporal pair.
    """

    name = "levir_cc"
    task = "change_caption"
    splits = ("train", "val", "test")
    homepage = "https://github.com/Chen-Yang-Liu/RSICC"
    download_hint = (
        "https://github.com/Chen-Yang-Liu/RSICC -- LEVIR-CC dataset, point SATQUERY_DATA_LEVIR_CC at the root"
    )

    def _load(self) -> list[Sample]:
        """
        LEVIR-CC expected on-disk layout:
        <root>/
          images/
            train/A/ or A/ (before images)
            train/B/ or B/ (after images)
          LevirCCcaptions.json (or annotations/captions.json)
        """
        samples = []
        
        caption_file = first_existing(
            self.root,
            [
                "LevirCCcaptions.json",
                "annotations/captions.json",
                "captions.json",
                "dataset/dataset.json",
            ],
        )
        if not caption_file:
            logger.warning(f"No caption file found in {self.root}")
            return []

        data = read_json(caption_file)
        # Handling the format where data might have 'images' key
        items = data.get("images", data) if isinstance(data, dict) else data

        if not isinstance(items, list):
            logger.warning("Unexpected JSON structure for LEVIR-CC")
            return []

        for item in items:
            item_split = item.get("split", "")
            if item_split and item_split != self.split:
                continue

            filename = item.get("filename", "")
            if not filename:
                continue

            # Find image A and B paths
            a_paths = [
                f"images/{self.split}/A/{filename}",
                f"{self.split}/A/{filename}",
                f"images/A/{filename}",
                f"A/{filename}",
            ]
            b_paths = [
                f"images/{self.split}/B/{filename}",
                f"{self.split}/B/{filename}",
                f"images/B/{filename}",
                f"B/{filename}",
            ]
            
            img_a = first_existing(self.root, a_paths)
            img_b = first_existing(self.root, b_paths)
            
            if not img_a or not img_b:
                logger.debug(f"Missing images for {filename}, skipping.")
                continue

            # Parse sentences
            sentences = item.get("sentences", [])
            captions = []
            for s in sentences:
                raw = s.get("raw", "")
                if raw:
                    captions.append(raw)
            
            if not captions:
                continue
                
            sample = self.make_sample(
                id=filename,
                images=[self.image_ref(img_a), self.image_ref(img_b)],
                question="What changed between the two images?",
                answer=captions[0],
                references=captions[1:],
            )
            samples.append(sample)

        return samples


class LevirMCIDataset(BaseDataset):
    """
    LEVIR-MCI dataset for multi-class change detection (e.g., road/building).
    """

    name = "levir_mci"
    task = "change_map"
    splits = ("train", "val", "test")
    homepage = "https://github.com/lcybuaa/Change-Agent"
    download_hint = (
        "https://github.com/lcybuaa/Change-Agent -- LEVIR-MCI dataset, point SATQUERY_DATA_LEVIR_MCI at the root"
    )

    def _load(self) -> list[Sample]:
        """
        LEVIR-MCI expected on-disk layout:
        <root>/
          A/ or images/A/ or train/A/ (before images)
          B/ or images/B/ or train/B/ (after images)
          label/ or masks/ or train/label/ (change masks)
        """
        samples = []

        a_dir = first_existing(
            self.root, [f"{self.split}/A", f"images/{self.split}/A", "A", "images/A"]
        )
        b_dir = first_existing(
            self.root, [f"{self.split}/B", f"images/{self.split}/B", "B", "images/B"]
        )
        lbl_dir = first_existing(
            self.root,
            [
                f"{self.split}/label",
                f"images/{self.split}/label",
                "label",
                "masks",
                f"{self.split}/masks",
            ],
        )

        if not a_dir or not b_dir or not lbl_dir:
            logger.warning(f"Could not find A/B/label directories in {self.root} for split {self.split}")
            return []

        # List files in A dir
        try:
            a_files = os.listdir(a_dir)
        except OSError:
            logger.warning(f"Failed to read A directory: {a_dir}")
            return []

        for a_name in a_files:
            if not (a_name.endswith(".png") or a_name.endswith(".tif") or a_name.endswith(".jpg")):
                continue

            a_path = Path(a_dir) / a_name
            b_path = Path(b_dir) / a_name
            lbl_path = Path(lbl_dir) / a_name

            if not b_path.exists() or not lbl_path.exists():
                logger.debug(f"Missing B or label file for {a_name}, skipping.")
                continue

            sample = self.make_sample(
                id=Path(a_name).stem,
                images=[self.image_ref(a_path), self.image_ref(b_path)],
                question="",
                answer="",
                meta={
                    "mask_path": str(lbl_path),
                    "classes": ("background", "building", "road"),
                },
            )
            samples.append(sample)

        return samples
