"""Construit un dataset YOLO avec un split par video.

Regle :
    - la video ``--test-video`` va entierement dans ``test`` ;
    - la video ``--val-video`` est coupee temporellement : les dernieres
      ``--val-ratio`` images vont dans ``val``, le reste dans ``train`` ;
    - toutes les autres videos vont dans ``train``.

Entree : dataset YOLO avec un ``resplit.json`` qui associe chaque image a son
origine (``origine`` = nom de fichier source) et a son split d'origine.

Sortie :
    <out>/images/<split>/*.jpg
    <out>/labels/<split>/*.txt   (fichier vide = negatif)
    <out>/data.yaml
    <out>/audit.json

Usage :
    python scripts/build_video_split.py --source dataset_v2 --out data/processed/yolo_video_split
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

SPLITS = ("train", "val", "test")


def _parse_origin(origin: str) -> tuple[str, int]:
    """Retourne (video, index) depuis ``V01_000130.jpg``."""
    stem = Path(origin).stem
    video, _, index = stem.partition("_")
    if not video or not index.isdigit():
        raise ValueError(f"nom d'origine invalide : {origin}")
    return video, int(index)


def build_video_split(
    source: Path,
    out: Path,
    val_video: str = "V01",
    test_video: str = "V03",
    val_ratio: float = 0.2,
) -> dict[str, object]:
    if val_video == test_video:
        raise ValueError("val_video et test_video doivent etre differents")
    if not 0.0 <= val_ratio <= 1.0:
        raise ValueError("val_ratio doit etre dans [0, 1]")

    metadata_path = source / "resplit.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"resplit.json introuvable : {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    entries: list[dict[str, object]] = []
    seen_origins: set[str] = set()
    for key, info in metadata["images"].items():
        origin = str(info["origine"])
        if origin in seen_origins:
            raise ValueError(f"origine dupliquee : {origin}")
        seen_origins.add(origin)
        video, index = _parse_origin(origin)
        image_path = source / "images" / str(info["split"]) / f"{key}.jpg"
        label_path = source / "labels" / str(info["split"]) / f"{key}.txt"
        if not image_path.is_file():
            raise FileNotFoundError(f"image introuvable : {image_path}")
        entries.append(
            {
                "origin": origin,
                "video": video,
                "index": index,
                "image": image_path,
                "label": label_path,
            }
        )

    videos = sorted({str(entry["video"]) for entry in entries})
    for required in (val_video, test_video):
        if required not in videos:
            raise ValueError(f"video absente de la source : {required}")

    val_indices = sorted(
        int(entry["index"]) for entry in entries if entry["video"] == val_video
    )
    n_val = int(round(val_ratio * len(val_indices)))
    cut_index = val_indices[-n_val] if n_val else None

    def split_for(video: str, index: int) -> str:
        if video == test_video:
            return "test"
        if video == val_video and cut_index is not None and index >= cut_index:
            return "val"
        return "train"

    for entry in entries:
        entry["split"] = split_for(str(entry["video"]), int(entry["index"]))

    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    split_stats = {
        split: {"images": 0, "labels": 0, "negatifs": 0, "boites": 0}
        for split in SPLITS
    }
    video_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"images": 0, "train": 0, "val": 0, "test": 0, "boites": 0}
    )

    for entry in entries:
        split = str(entry["split"])
        video = str(entry["video"])
        origin = str(entry["origin"])
        label_source = Path(entry["label"])

        shutil.copy2(Path(entry["image"]), out / "images" / split / origin)
        content = (
            label_source.read_text(encoding="utf-8")
            if label_source.is_file()
            else ""
        )
        (out / "labels" / split / f"{Path(origin).stem}.txt").write_text(
            content, encoding="utf-8"
        )

        boxes = sum(1 for line in content.splitlines() if line.strip())
        split_stats[split]["images"] += 1
        if boxes:
            split_stats[split]["labels"] += 1
        else:
            split_stats[split]["negatifs"] += 1
        split_stats[split]["boites"] += boxes
        video_stats[video]["images"] += 1
        video_stats[video][split] += 1
        video_stats[video]["boites"] += boxes

    (out / "data.yaml").write_text(
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 1\n"
        "names: ['Person']\n",
        encoding="utf-8",
    )

    audit: dict[str, object] = {
        "source": str(source),
        "sortie": str(out),
        "regle": {
            "val_video": val_video,
            "test_video": test_video,
            "val_ratio": val_ratio,
            "val_cut_index": cut_index,
            "autres_videos": "train",
        },
        "videos": {
            video: dict(stats) for video, stats in sorted(video_stats.items())
        },
        "splits": split_stats,
        "total_images": sum(int(row["images"]) for row in split_stats.values()),
        "total_boites": sum(int(row["boites"]) for row in split_stats.values()),
    }
    (out / "audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Split YOLO par video (train/val/test)."
    )
    parser.add_argument("--source", type=Path, default=Path("dataset_v2"))
    parser.add_argument(
        "--out", type=Path, default=Path("data/processed/yolo_video_split")
    )
    parser.add_argument("--val-video", default="V01")
    parser.add_argument("--test-video", default="V03")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    args = parser.parse_args(argv)

    if not (args.source / "resplit.json").is_file():
        print(f"ERREUR : resplit.json introuvable dans {args.source}")
        return 2
    audit = build_video_split(
        args.source,
        args.out,
        val_video=args.val_video,
        test_video=args.test_video,
        val_ratio=args.val_ratio,
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
