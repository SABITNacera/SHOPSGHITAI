"""Audite le recouvrement entre un export d'entrainement externe et le split par video.

Chaine de correspondance, en deux niveaux car Roboflow reencode les JPEG :

1. export -> pool d'upload : meme radical, suffixe ``_jpg.rf.<hash>`` retire ;
2. pool d'upload -> split par video : empreinte SHA-256 identique (octets).

Sortie JSON : composition de l'export, table croisee export x split, boites
vues ou non, et adjacence temporelle entre ``train`` et ``val`` de l'export.

Usage :
    python scripts/audit_training_export.py ^
        --export Detection_retail_2027-20261001T000000Z-1-001/Detection_retail_2027/dataset ^
        --upload-pool D:/Master2/dataset ^
        --split data/processed/yolo_video_split ^
        --out runs/audit_training_export.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

EXPORT_SPLITS = ("train", "val")
SPLITS = ("train", "val", "test")
ROBOFLOW_SUFFIX = "_jpg.rf."
ADJACENCE = (1, 2, 3)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _base_stem(stem: str) -> str:
    """Retire le suffixe Roboflow ``_jpg.rf.<hash>``."""
    return stem.split(ROBOFLOW_SUFFIX)[0]


def _frame_key(stem: str) -> tuple[str, int] | None:
    """Retourne (video, index) depuis ``V01_frame_000012[_jpg.rf.<hash>]``."""
    video, sep, index = _base_stem(stem).partition("_frame_")
    if not sep or not index.isdigit():
        return None
    return video, int(index)


def _images(root: Path, split: str) -> list[Path]:
    return sorted((root / "images" / split).glob("*.jpg"))


def _box_count(label: Path) -> int:
    if not label.is_file():
        return 0
    return sum(1 for line in label.read_text(encoding="utf-8").splitlines() if line.strip())


def audit_training_export(export: Path, upload_pool: Path, split: Path) -> dict[str, object]:
    """Mesure ce que le split par video partage avec un export d'entrainement."""
    pool_images = sorted(upload_pool.glob("images/*/*.jpg"))
    if not pool_images:
        raise FileNotFoundError(f"pool d'upload vide : {upload_pool}")
    pool_digest = {image.stem: _sha256(image) for image in pool_images}
    digest_stem = {digest: stem for stem, digest in pool_digest.items()}

    split_membership: dict[str, tuple[str, str, int]] = {}
    split_images = 0
    for name in SPLITS:
        for image in _images(split, name):
            split_images += 1
            split_membership[_sha256(image)] = (
                name,
                image.name,
                _box_count(split / "labels" / name / f"{image.stem}.txt"),
            )

    rows: list[dict[str, object]] = []
    for name in EXPORT_SPLITS:
        for image in _images(export, name):
            rows.append(
                {
                    "split": name,
                    "base": _base_stem(image.stem),
                    "key": _frame_key(image.stem),
                }
            )
    if not rows:
        raise FileNotFoundError(f"aucune image dans {export / 'images'}")

    bases = Counter(str(row["base"]) for row in rows)
    export_splits: dict[str, object] = {}
    for name in EXPORT_SPLITS:
        subset = [row for row in rows if row["split"] == name]
        export_splits[name] = {
            "images": len(subset),
            "par_video": dict(
                sorted(Counter(str(row["key"][0]) for row in subset if row["key"]).items())
            ),
        }

    base_to_export = {str(row["base"]): str(row["split"]) for row in rows}

    cross_tab: dict[str, dict[str, int]] = {}
    for name in EXPORT_SPLITS:
        counts: Counter[str] = Counter()
        for row in (item for item in rows if item["split"] == name):
            digest = pool_digest.get(str(row["base"]))
            if digest is None:
                counts["absent"] += 1
            elif digest not in split_membership:
                counts["hors_split"] += 1
            else:
                counts[split_membership[digest][0]] += 1
        cross_tab[name] = {key: counts[key] for key in (*SPLITS, "hors_split", "absent")}

    seen_by_export: dict[str, dict[str, object]] = {}
    for name in SPLITS:
        images = boxes = seen = boxes_seen = 0
        membership: Counter[str] = Counter()
        for digest, (our_split, _, box_count) in split_membership.items():
            if our_split != name:
                continue
            images += 1
            boxes += box_count
            export_split = base_to_export.get(digest_stem.get(digest, ""))
            if export_split is None:
                membership["non_vues"] += 1
                continue
            membership[f"vues_{export_split}"] += 1
            seen += 1
            boxes_seen += box_count
        seen_by_export[name] = {
            "images": images,
            "vues_train": membership["vues_train"],
            "vues_val": membership["vues_val"],
            "non_vues": membership["non_vues"],
            "boites": {"total": boxes, "vues": boxes_seen, "non_vues": boxes - boxes_seen},
        }

    adjacency: dict[str, dict[str, object]] = {}
    for video in sorted({str(row["key"][0]) for row in rows if row["key"]}):
        frames = {
            "train": {
                int(row["key"][1])
                for row in rows
                if row["key"] and row["key"][0] == video and row["split"] == "train"
            },
            "val": {
                int(row["key"][1])
                for row in rows
                if row["key"] and row["key"][0] == video and row["split"] == "val"
            },
        }
        adjacency[video] = {
            "val": len(frames["val"]),
            **{
                f"dans_{tolerance}": sum(
                    1
                    for index in frames["val"]
                    if any(index + delta in frames["train"] for delta in range(-tolerance, tolerance + 1))
                )
                for tolerance in ADJACENCE
            },
        }

    return {
        "export": {
            "chemin": str(export),
            "images": len(rows),
            "sans_radical_dans_pool": sum(
                1 for row in rows if str(row["base"]) not in pool_digest
            ),
            "radicaux_dupliques": sorted(base for base, count in bases.items() if count > 1),
            "splits": export_splits,
        },
        "pool_upload": {"chemin": str(upload_pool), "images": len(pool_images)},
        "split_video": {
            "chemin": str(split),
            "images": split_images,
            "dans_pool": sum(1 for digest in split_membership if digest in digest_stem),
        },
        "table_croisee": cross_tab,
        "split_vu_par_export": seen_by_export,
        "adjacence": adjacency,
        "total_boites_vues": sum(int(row["boites"]["vues"]) for row in seen_by_export.values()),
        "total_images_vues": sum(int(row["images"]) for row in seen_by_export.values())
        - sum(int(row["non_vues"]) for row in seen_by_export.values()),
        "total_images": sum(int(row["images"]) for row in seen_by_export.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Recouvrement export d'entrainement externe x split par video."
    )
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--upload-pool", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=Path("data/processed/yolo_video_split"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    report = audit_training_export(args.export, args.upload_pool, args.split)
    payload = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
