"""Interface en ligne de commande de ShopSight AI."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from shopsight.config import DetectorConfig, PipelineConfig
from shopsight.video import probe
from shopsight.zones import load_zone_set, sha256_zones


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shopsight",
        description="ShopSight AI - engagement client par zone, analyse offline de videos CCTV.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="execute un run complet et ecrit les artefacts")
    run_parser.add_argument("--video", required=True, help="chemin de la video source")
    run_parser.add_argument("--zones", required=True, help="chemin du zones.json")
    run_parser.add_argument("--out", default="runs", help="repertoire racine des runs (defaut: runs)")
    run_parser.add_argument("--model", default=None, help="poids YOLO (defaut: resolution automatique)")
    run_parser.add_argument("--stride", type=int, default=1, help="sous-echantillonnage des frames")
    run_parser.add_argument("--max-frames", type=int, default=None, help="limite de frames traitees")
    run_parser.add_argument("--conf", type=float, default=0.35, help="seuil de confiance")
    run_parser.add_argument("--iou", type=float, default=0.45, help="seuil NMS")
    run_parser.add_argument("--device", default="cpu", help="cpu ou cuda")
    run_parser.add_argument("--no-overlay", action="store_true", help="ne pas ecrire la video annotee")
    run_parser.add_argument(
        "--coverage",
        default=None,
        help="polygone JSON des pixels visibles (les points hors couverture sont ignores)",
    )
    run_parser.add_argument(
        "--ppm",
        type=float,
        default=None,
        help="calibration pixels par metre (optionnelle : sans elle, distances en pixels)",
    )
    run_parser.add_argument(
        "--shelf-line",
        type=Path,
        default=None,
        help="JSON du trait d'etagere valide (coordonnees + preuve visuelle)",
    )
    run_parser.add_argument(
        "--shelf-segments",
        type=Path,
        default=None,
        help=(
            "JSON multi-segments par zone (coordonnees normalisees 0..1, "
            "validation geometrique et confirmation visuelle)"
        ),
    )
    run_parser.add_argument(
        "--shelf-d-ref",
        type=float,
        default=None,
        help=(
            "distance de reference pour le score de proximite du trait d'etagere "
            "(sans valeur par defaut : sans elle, le score reste null)"
        ),
    )
    run_parser.add_argument(
        "--zone-enter-frames",
        type=int,
        default=None,
        help="observations consecutives avant de confirmer une entree en zone (defaut: 3)",
    )
    run_parser.add_argument(
        "--zone-exit-frames",
        type=int,
        default=None,
        help="observations consecutives hors zone avant de confirmer une sortie (defaut: 3)",
    )
    run_parser.add_argument(
        "--zone-min-absence-s",
        type=float,
        default=None,
        help="absence minimale, en secondes video, pour compter une revisite (defaut: 3.0)",
    )
    run_parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="verbosite",
    )

    validate_parser = subparsers.add_parser(
        "validate-zones", help="verifie la coherence zones <-> video"
    )
    validate_parser.add_argument("--zones", required=True)
    validate_parser.add_argument("--video", required=True)

    bench_parser = subparsers.add_parser(
        "bench-logging", help="mesure le cout d'ecriture de la journalisation asynchrone"
    )
    bench_parser.add_argument("--events", type=int, default=20000)
    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    from shopsight.pipeline import run, summarize_manifest

    overrides: dict[str, object] = {}
    if args.ppm is not None:
        overrides["pixels_per_meter"] = args.ppm
    if args.zone_enter_frames is not None:
        overrides["zone_enter_frames"] = args.zone_enter_frames
    if args.zone_exit_frames is not None:
        overrides["zone_exit_frames"] = args.zone_exit_frames
    if args.zone_min_absence_s is not None:
        overrides["zone_min_revisit_absence_s"] = args.zone_min_absence_s

    config = PipelineConfig(
        detector=DetectorConfig(
            model_path=args.model or DetectorConfig().model_path,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
        ),
        sample_stride=args.stride,
        max_frames=args.max_frames,
        save_overlay=not args.no_overlay,
        log_level=args.log_level,
        **overrides,
    )

    manifest = run(
        video_path=args.video,
        zones_path=args.zones,
        out_root=args.out,
        config=config,
        model_path=args.model,
        coverage_path=args.coverage,
        shelf_line_path=args.shelf_line,
        shelf_d_ref=args.shelf_d_ref,
        shelf_segments_path=args.shelf_segments,
    )
    print(summarize_manifest(manifest))
    print(f"artefacts : {Path(args.out) / manifest['run_id']}")
    print(json.dumps(manifest["summary"], indent=2, ensure_ascii=False))
    return 0


def _cmd_validate_zones(args: argparse.Namespace) -> int:
    try:
        video = probe(args.video)
        zone_set = load_zone_set(args.zones)
    except (FileNotFoundError, ValueError) as error:
        print(f"ERREUR : {error}", file=sys.stderr)
        return 2

    if (zone_set.video_width, zone_set.video_height) != (video.width, video.height):
        print(
            f"ERREUR : zones {zone_set.video_width}x{zone_set.video_height} "
            f"!= video {video.width}x{video.height}",
            file=sys.stderr,
        )
        return 2

    print(f"video  : {video.width}x{video.height} @ {video.fps:.2f} fps, {video.frame_count} frames")
    print(f"zones  : {len(zone_set.zones)} validees, sha256={sha256_zones(args.zones)}")
    for layer in ("functional", "commercial"):
        names = ", ".join(zone.name for zone in zone_set.by_layer(layer))
        print(f"  {layer:11s}: {names}")
    return 0


def _cmd_bench_logging(args: argparse.Namespace) -> int:
    from shopsight.logging_setup import configure_logging

    handle = configure_logging(Path("runs") / "_bench" / "bench.log", "INFO", console=False)
    try:
        timings: list[float] = []
        for index in range(args.events):
            start = time.perf_counter_ns()
            handle.logger.info("bench", extra={"event": "bench", "i": index})
            timings.append((time.perf_counter_ns() - start) / 1e6)
    finally:
        handle.close()

    timings.sort()
    p50 = timings[len(timings) // 2]
    p95 = timings[int(len(timings) * 0.95)]
    p99 = timings[int(len(timings) * 0.99)]
    print(f"events={args.events} p50={p50:.4f} ms p95={p95:.4f} ms p99={p99:.4f} ms")
    return 0 if p95 < 1.0 else 3


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "run": _cmd_run,
        "validate-zones": _cmd_validate_zones,
        "bench-logging": _cmd_bench_logging,
    }
    try:
        return handlers[args.command](args)
    except Exception as error:  # frontiere CLI : message clair, code non nul
        print(f"ERREUR : {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
