"""Execute MOT17 avec YOLO + ByteTrack et ecrit ``tracks.parquet``.

Le runner ne telecharge aucune image ni verite terrain. Il lit une sequence
deja placee sous ``datasets/MOT17/<split>/<sequence>/img1`` et respecte le
split de ``config/mot17_split.json`` : une sequence de test exige
``--confirm-test``.

Usage :
    python scripts/run_mot17.py --sequence MOT17-04-FRCNN --out runs/mot17_04
    python scripts/run_mot17.py --split dev --out runs/mot17_dev
    python scripts/run_mot17.py --sequence MOT17-10-FRCNN --out runs/mot17_10 --confirm-test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from shopsight.mot17_runner import (
    MOT17_SEQUENCES,
    Mot17Split,
    build_detector_config,
    ensure_test_allowed,
    load_split_config,
    read_sequence_info,
    resolve_sequence,
    run_sequence,
)
from shopsight.perception.detector import PersonDetector

DEFAULT_SPLIT_CONFIG = Path("config/mot17_split.json")
DEFAULT_MODEL = "models/yolo11n.pt"
DEFAULT_TRACKER = "config/bytetrack.yaml"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Runner MOT17 reproductible (YOLO + ByteTrack) : img1 -> tracks.parquet. "
            "Aucun telechargement, aucune mesure sans verite terrain."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("datasets/MOT17"),
        help="racine MOT17 contenant train/<sequence> (defaut : datasets/MOT17)",
    )
    parser.add_argument(
        "--split-config",
        type=Path,
        default=DEFAULT_SPLIT_CONFIG,
        help=f"configuration dev/test (defaut : {DEFAULT_SPLIT_CONFIG})",
    )
    parser.add_argument(
        "--sequence",
        action="append",
        choices=MOT17_SEQUENCES,
        help="sequence a traiter ; repetable ; par defaut celles du split",
    )
    parser.add_argument(
        "--split",
        choices=("dev", "test", "all"),
        help="sequences a traiter quand --sequence est absent",
    )
    parser.add_argument("--out", type=Path, required=True, help="dossier de sortie du run")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"poids YOLO (defaut : {DEFAULT_MODEL})")
    parser.add_argument(
        "--tracker",
        default=DEFAULT_TRACKER,
        help=f"configuration ByteTrack (defaut : {DEFAULT_TRACKER})",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="seuil de confiance (defaut : 0,25)")
    parser.add_argument("--iou", type=float, default=0.45, help="seuil IoU NMS (defaut : 0,45)")
    parser.add_argument("--imgsz", type=int, default=1280, help="taille d'inference (defaut : 1280)")
    parser.add_argument("--device", default="cpu", help="device Ultralytics (defaut : cpu)")
    parser.add_argument("--max-det", type=int, default=300, help="detections max par frame (defaut : 300)")
    parser.add_argument("--max-frames", type=int, help="limite de frames (diagnostic uniquement)")
    parser.add_argument("--force", action="store_true", help="ecrire dans un dossier de sortie existant")
    parser.add_argument(
        "--confirm-test",
        action="store_true",
        help="autorise explicitement une sequence de test verrouillee",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="verifie split, sequence et confirmation sans charger le modele",
    )
    return parser


def _infer_mode(split: Mot17Split, sequences: list[str]) -> str:
    labels = {split.split_of(sequence) for sequence in sequences}
    if None in labels:
        unknown = [name for name in sequences if split.split_of(name) is None]
        raise ValueError(f"sequence(s) absente(s) du split : {', '.join(unknown)}")
    if labels == {"dev"}:
        return "dev"
    if labels == {"test"}:
        return "test"
    return "all"


def _planned_sequences(args: argparse.Namespace, split: Mot17Split) -> tuple[str, ...]:
    if args.sequence:
        return tuple(args.sequence)
    mode = args.split or "dev"
    return split.sequences(mode)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        split = load_split_config(args.split_config)
    except (OSError, ValueError) as error:
        print(f"ERREUR split : {error}", file=sys.stderr)
        return 1

    try:
        sequences = _planned_sequences(args, split)
        mode = args.split or _infer_mode(split, list(sequences))
        ensure_test_allowed(split, mode, confirm_test=args.confirm_test)
    except PermissionError as error:
        print(f"REFUS : {error}", file=sys.stderr)
        return 2
    except ValueError as error:
        print(f"ERREUR split : {error}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(f"split={mode} sequences={','.join(sequences)} confirmation=ok")
        return 0

    if args.max_frames is not None and args.max_frames < 1:
        print("ERREUR : --max-frames doit etre positif", file=sys.stderr)
        return 1

    config = build_detector_config(
        args.model,
        args.tracker,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        max_det=args.max_det,
    )

    multiple = len(sequences) > 1
    for sequence in sequences:
        sequence_out = args.out / sequence if multiple else args.out
        try:
            sequence_dir = resolve_sequence(
                args.dataset_root,
                sequence,
                source_split=split.source_split,
            )
            info = read_sequence_info(sequence_dir)
            detector = PersonDetector(config)
            result = run_sequence(
                info,
                detector,
                sequence_out,
                split=split.split_of(sequence) or mode,
                split_config=split,
                split_config_path=args.split_config,
                overwrite=args.force,
                max_frames=args.max_frames,
            )
        except (FileNotFoundError, FileExistsError, RuntimeError, ValueError) as error:
            print(f"ERREUR {sequence} : {error}", file=sys.stderr)
            return 1

        print(
            f"{result.sequence} : {result.n_frames} frames, "
            f"{result.n_boxes} boites, {result.n_tracks} pistes, "
            f"{result.elapsed_s:.1f} s -> {result.tracks_path}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
