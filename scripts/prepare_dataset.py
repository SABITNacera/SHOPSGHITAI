"""Convertit un export LabelMe (images + JSON) en dataset YOLO detection.

Structure d'entree attendue :
    <source>/images/<split>/*.jpg
    <source>/images/<split>/*.json   (LabelMe, rectangles, classe Person)

Structure de sortie :
    <out>/images/<split>/*.jpg
    <out>/labels/<split>/*.txt       (classe 0 = Person, coordonnees normalisees)
    <out>/data.yaml
    <out>/audit.json

Usage :
    python scripts/prepare_dataset.py --source dataset --out data/processed/yolo_person
    python scripts/prepare_dataset.py --source dataset --out data/processed/yolo_person \
        --missing negative
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2

SPLITS = ("train", "val", "test")
CLASS_ID = 0
CLASS_NAME = "Person"


def _boxes(payload: dict, width: int, height: int) -> tuple[list[str], dict[str, int]]:
    lines: list[str] = []
    skipped = {"non_rectangle": 0, "autre_classe": 0, "boite_degeneree": 0}
    for shape in payload.get("shapes", []):
        if shape.get("shape_type") != "rectangle":
            skipped["non_rectangle"] += 1
            continue
        if str(shape.get("label", "")).strip().lower() != CLASS_NAME.lower():
            skipped["autre_classe"] += 1
            continue
        (x1, y1), (x2, y2) = shape["points"][0], shape["points"][1]
        x1, x2 = sorted((float(x1), float(x2)))
        y1, y2 = sorted((float(y1), float(y2)))
        x1, x2 = max(0.0, x1), min(float(width), x2)
        y1, y2 = max(0.0, y1), min(float(height), y2)
        box_w, box_h = x2 - x1, y2 - y1
        if box_w <= 1.0 or box_h <= 1.0:
            skipped["boite_degeneree"] += 1
            continue
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        lines.append(
            f"{CLASS_ID} {cx:.6f} {cy:.6f} {box_w / width:.6f} {box_h / height:.6f}"
        )
    return lines, skipped


def convert_split(
    source: Path, out: Path, split: str, missing: str = "skip"
) -> dict[str, object]:
    src_images = source / "images" / split
    dst_images = out / "images" / split
    dst_labels = out / "labels" / split
    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    images = sorted(src_images.glob("*.jpg"))
    stats: dict[str, object] = {
        "split": split,
        "images_source": len(images),
        "images_ecrites": 0,
        "images_sans_json": 0,
        "images_negatives": 0,
        "boites": 0,
        "json_illisibles": 0,
        "non_rectangle": 0,
        "autre_classe": 0,
        "boite_degeneree": 0,
    }
    for image_path in images:
        json_path = image_path.with_suffix(".json")
        if not json_path.is_file():
            stats["images_sans_json"] += 1
            if missing == "error":
                raise FileNotFoundError(f"annotation absente : {json_path}")
            if missing == "skip":
                continue
            label_lines: list[str] = []
            stats["images_negatives"] += 1
        else:
            try:
                payload = json.loads(json_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                stats["json_illisibles"] += 1
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                stats["json_illisibles"] += 1
                continue
            height, width = image.shape[:2]
            label_lines, skipped = _boxes(payload, width, height)
            for key, value in skipped.items():
                stats[key] = int(stats[key]) + value

        shutil.copy2(image_path, dst_images / image_path.name)
        (dst_labels / f"{image_path.stem}.txt").write_text(
            "\n".join(label_lines) + ("\n" if label_lines else ""),
            encoding="utf-8",
        )
        stats["images_ecrites"] = int(stats["images_ecrites"]) + 1
        stats["boites"] = int(stats["boites"]) + len(label_lines)
    return stats


def write_data_yaml(out: Path) -> Path:
    path = out / "data.yaml"
    path.write_text(
        f"train: images/train\nval: images/val\ntest: images/test\n"
        f"nc: 1\nnames: ['{CLASS_NAME}']\n",
        encoding="utf-8",
    )
    return path


def convert_dataset(source: Path, out: Path, missing: str = "skip") -> dict[str, object]:
    if missing not in {"skip", "negative", "error"}:
        raise ValueError("missing doit valoir skip, negative ou error")
    stats = [convert_split(source, out, split, missing) for split in SPLITS]
    write_data_yaml(out)
    audit: dict[str, object] = {
        "source": str(source),
        "sortie": str(out),
        "politique_images_sans_json": missing,
        "splits": stats,
        "total_images_ecrites": sum(int(row["images_ecrites"]) for row in stats),
        "total_boites": sum(int(row["boites"]) for row in stats),
    }
    (out / "audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LabelMe -> YOLO pour ShopSight AI.")
    parser.add_argument("--source", type=Path, default=Path("dataset"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/yolo_person"))
    parser.add_argument(
        "--missing",
        choices=("skip", "negative", "error"),
        default="skip",
        help="images sans JSON : ignorer, traiter comme negatif, ou echouer",
    )
    args = parser.parse_args(argv)
    if not (args.source / "images").is_dir():
        print(f"ERREUR : structure images/ introuvable dans {args.source}")
        return 2
    audit = convert_dataset(args.source, args.out, args.missing)
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
