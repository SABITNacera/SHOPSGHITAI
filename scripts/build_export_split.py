"""Prepare un export Roboflow pour le split par video et construit ce split.

Un export Roboflow ne contient ni ``resplit.json`` ni les noms d'origine : les
images s'appellent ``V01_frame_000012_jpg.rf.<hash>.jpg`` et les labels sont un
melange de boites (5 champs) et de polygones (>= 7 champs). Cette etape :

1. renomme chaque image en ``V01_000012.jpg`` (nom d'origine) ;
2. convertit les polygones en boites ``cls cx cy w h`` (meme conversion que
   l'entraineur YOLO, mais explicite et testee) ;
3. ne garde que la classe 0 (``Person``), supprime les doublons exacts et
   documente les deux ;
4. ramene les images a la geometrie d'origine (Roboflow les etire en 512x512) ;
5. ecrit un ``resplit.json`` compatible avec ``build_video_split`` ;
6. applique la regle §1.9 (test = V03 entier, val = fin de V01, reste = train).

Sortie :
    <out>/images/<split>/*.jpg
    <out>/labels/<split>/*.txt
    <out>/data.yaml
    <out>/audit.json

Usage :
    python scripts/build_export_split.py --source dataset ^
        --staging data/processed/export_293 ^
        --out data/processed/yolo_video_split_293 --resize 640x360
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):  # execution directe : python scripts/build_export_split.py
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
from scripts.build_video_split import build_video_split  # noqa: E402

EXPORT_SPLITS = ("train", "val")
ROBOFLOW_SUFFIX = "_jpg.rf."
FRAME_PATTERN = re.compile(r"^(V\d+)_frame_(\d+)$")
KEPT_CLASS = "0"


def parse_roboflow_stem(stem: str) -> tuple[str, int]:
    """Retourne (video, index) depuis ``V01_frame_000012_jpg.rf.<hash>``."""
    base = stem.split(ROBOFLOW_SUFFIX)[0]
    match = FRAME_PATTERN.match(base)
    if match is None:
        raise ValueError(f"nom d'image non reconnu : {stem}")
    return match.group(1), int(match.group(2))


def parse_size(value: str) -> tuple[int, int]:
    """Convertit ``640x360`` en (largeur, hauteur)."""
    match = re.fullmatch(r"(\d+)x(\d+)", value.strip())
    if match is None:
        raise ValueError(f"taille invalide : {value}")
    return int(match.group(1)), int(match.group(2))


def label_to_boxes(text: str) -> tuple[list[str], dict[str, object]]:
    """Normalise un label en boites ``cls cx cy w h`` de la classe 0.

    Les lignes a 5 champs sont deja des boites, les autres sont des polygones
    dont on calcule la boite englobante. Les classes autres que ``Person`` et
    les doublons exacts sont ecartes et comptes.
    """
    lines: list[str] = []
    seen: set[str] = set()
    stats: Counter[str] = Counter()
    ignored: Counter[str] = Counter()
    for raw in text.splitlines():
        fields = raw.split()
        if not fields:
            continue
        if fields[0] != KEPT_CLASS:
            ignored[fields[0]] += 1
            continue
        if len(fields) == 5:
            line = " ".join(fields)
            stats["boites_conservees"] += 1
        elif len(fields) >= 7 and (len(fields) - 1) % 2 == 0:
            coords = [float(value) for value in fields[1:]]
            xs, ys = coords[0::2], coords[1::2]
            x_min, x_max = max(0.0, min(xs)), min(1.0, max(xs))
            y_min, y_max = max(0.0, min(ys)), min(1.0, max(ys))
            width, height = max(x_max - x_min, 1e-6), max(y_max - y_min, 1e-6)
            line = (
                f"{KEPT_CLASS} {(x_min + x_max) / 2:.6f} {(y_min + y_max) / 2:.6f} "
                f"{width:.6f} {height:.6f}"
            )
            stats["polygones_convertises"] += 1
        else:
            raise ValueError(f"ligne de label invalide : {raw[:60]}")
        if line in seen:
            stats["doublons_supprimes"] += 1
            continue
        seen.add(line)
        lines.append(line)
    return lines, {
        "polygones_convertises": stats["polygones_convertises"],
        "doublons_supprimes": stats["doublons_supprimes"],
        "classes_ignorees": dict(sorted(ignored.items())),
    }


def _resize(image: Path, target: Path, size: tuple[int, int]) -> None:
    source = cv2.imread(str(image))
    if source is None:
        raise FileNotFoundError(f"image illisible : {image}")
    height, width = source.shape[:2]
    if (width, height) != size:
        source = cv2.resize(source, size, interpolation=cv2.INTER_LINEAR)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), source):
        raise OSError(f"ecriture impossible : {target}")


def prepare_export_dataset(
    source: Path,
    staging: Path,
    resize: tuple[int, int] | None = None,
) -> dict[str, object]:
    """Normalise un export Roboflow dans ``staging`` et ecrit ``resplit.json``."""
    entries: dict[str, dict[str, str]] = {}
    stats: Counter[str] = Counter()
    ignored_classes: Counter[str] = Counter()
    negatives: list[str] = []
    for split in EXPORT_SPLITS:
        (staging / "images" / split).mkdir(parents=True, exist_ok=True)
        (staging / "labels" / split).mkdir(parents=True, exist_ok=True)
        for image in sorted((source / "images" / split).glob("*.jpg")):
            video, index = parse_roboflow_stem(image.stem)
            key = f"{video}_{index:06d}"
            if key in entries:
                raise ValueError(f"image en double dans l'export : {key}")
            label = source / "labels" / split / f"{image.stem}.txt"
            content = label.read_text(encoding="utf-8") if label.is_file() else ""
            lines, label_stats = label_to_boxes(content)
            ignored_classes.update(label_stats["classes_ignorees"])
            stats["polygones_convertises"] += int(label_stats["polygones_convertises"])
            stats["doublons_supprimes"] += int(label_stats["doublons_supprimes"])
            if resize is None:
                shutil.copy2(image, staging / "images" / split / f"{key}.jpg")
            else:
                _resize(image, staging / "images" / split / f"{key}.jpg", resize)
            (staging / "labels" / split / f"{key}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
            entries[key] = {"split": split, "origine": f"{key}.jpg"}
            stats["images"] += 1
            stats[video] += 1
            stats["boites"] += len(lines)
            if lines:
                stats["labels"] += 1
            else:
                negatives.append(key)

    if not entries:
        raise FileNotFoundError(f"aucune image dans {source / 'images'}")

    (staging / "resplit.json").write_text(
        json.dumps({"images": entries}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "source": str(source),
        "staging": str(staging),
        "images": stats["images"],
        "par_video": {video: stats[video] for video in sorted(stats) if video.startswith("V")},
        "boites": stats["boites"],
        "labels": stats["labels"],
        "negatifs": len(negatives),
        "images_negatives": negatives,
        "polygones_convertises": stats["polygones_convertises"],
        "doublons_supprimes": stats["doublons_supprimes"],
        "classes_ignorees": dict(sorted(ignored_classes.items())),
        "geometrie": list(resize) if resize is not None else None,
    }


def build_export_split(
    source: Path,
    staging: Path,
    out: Path,
    val_video: str = "V01",
    test_video: str = "V03",
    val_ratio: float = 0.2,
    resize: tuple[int, int] | None = None,
) -> dict[str, object]:
    """Prepare l'export puis applique la regle §1.9."""
    preparation = prepare_export_dataset(source, staging, resize=resize)
    audit = build_video_split(
        staging, out, val_video=val_video, test_video=test_video, val_ratio=val_ratio
    )
    return {"preparation": preparation, "split": audit}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Split par video d'un export Roboflow (regle §1.9)."
    )
    parser.add_argument("--source", type=Path, default=Path("dataset"))
    parser.add_argument("--staging", type=Path, default=Path("data/processed/export_293"))
    parser.add_argument(
        "--out", type=Path, default=Path("data/processed/yolo_video_split_293")
    )
    parser.add_argument("--val-video", default="V01")
    parser.add_argument("--test-video", default="V03")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument(
        "--resize",
        default=None,
        help="geometrie cible, ex. 640x360 (l'export Roboflow est etire en 512x512)",
    )
    args = parser.parse_args(argv)

    report = build_export_split(
        args.source,
        args.staging,
        args.out,
        val_video=args.val_video,
        test_video=args.test_video,
        val_ratio=args.val_ratio,
        resize=parse_size(args.resize) if args.resize else None,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
