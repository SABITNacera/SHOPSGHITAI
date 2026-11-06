"""Evaluation defendable d'un run, sans annotation MOT.

Trois experiences automatisees sur les artefacts existants :

- **E2** coherence interne : dwell, presence, evidences, masses ;
- **E4** cout CPU : repris du manifeste (pas de mesure inventee) ;
- **E5** ablation M3 : score pondere seul / DST seul / consensus.

E1 (comptage manuel) et E3 (reproductibilite) sont des modes separes :
``--compare`` compare deux runs, et ``--sample-frames`` exporte les frames a
compter manuellement.

Usage :
    python scripts/evaluate.py --run runs/<id>
    python scripts/evaluate.py --compare runs/<id_a> runs/<id_b>
    python scripts/evaluate.py --run runs/<id> --sample-frames 40
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

DECISIONS = {"engaged", "not_engaged", "undecided"}
TOL = 1e-6
EXCLUDED_FROM_HASH = {"run.log", "manifest.json", "overlay.mp4", "evaluation.md"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_digest(path: Path) -> str:
    """Empreinte stable d'un artefact.

    Un ``.npz`` est une archive ZIP dont l'en-tete contient l'heure d'ecriture :
    son SHA-256 change entre deux runs identiques. On hashe donc son **contenu**
    (cles triees, dtype, forme, octets), ce qui mesure la reproductibilite des
    donnees et non celle des metadonnees du conteneur.
    """
    if path.suffix == ".npz":
        digest = hashlib.sha256()
        with np.load(path) as payload:
            for key in sorted(payload.files):
                array = np.ascontiguousarray(payload[key])
                digest.update(key.encode())
                digest.update(str(array.dtype).encode())
                digest.update(str(array.shape).encode())
                digest.update(array.tobytes())
        return digest.hexdigest()
    return sha256_file(path)


def check(name: str, ok: bool, detail: str) -> dict[str, object]:
    return {"check": name, "ok": bool(ok), "detail": detail}


def internal_checks(run_dir: Path) -> list[dict[str, object]]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    tracks = pd.read_parquet(run_dir / "tracks.parquet")
    segments = pd.read_parquet(run_dir / "segments.parquet")
    metrics = pd.read_parquet(run_dir / "zone_metrics.parquet")
    engagement = pd.read_parquet(run_dir / "engagement.parquet")
    zone_engagement = pd.read_csv(run_dir / "zone_engagement.csv")
    n_frames = int(manifest["processing"]["n_frames_processed"])
    width, height = manifest["video"]["width"], manifest["video"]["height"]

    results = [
        check("tracks_non_vides", len(tracks) > 0, f"{len(tracks)} lignes"),
        check(
            "tracks_uniques",
            not tracks.duplicated(["frame_idx", "track_id"]).any(),
            "aucun doublon (frame, track)",
        ),
        check(
            "points_dans_le_cadre",
            bool(tracks["x"].between(0, width).all() and tracks["y"].between(0, height).all()),
            f"cadre {width}x{height}",
        ),
        check(
            "confiances_valides",
            bool(tracks["conf"].between(0, 1).all()),
            f"min={tracks['conf'].min():.3f} max={tracks['conf'].max():.3f}",
        ),
        check(
            "frames_bornees",
            bool(tracks["frame_idx"].between(0, n_frames - 1).all()),
            f"0..{n_frames - 1}",
        ),
        check("dwells_positifs", bool((segments["dwell_s"] >= 0).all()), "aucun dwell negatif"),
        check(
            "segments_coherents",
            bool((segments["end_frame"] >= segments["start_frame"]).all() and (segments["n_frames"] >= 1).all()),
            "end >= start et n_frames >= 1",
        ),
        check(
            "presence_dans_unite",
            bool(metrics["presence_rate"].between(0, 1).all()),
            f"max={metrics['presence_rate'].max():.3f}",
        ),
        check(
            "volume_presence_borne",
            bool((metrics["presence_rate"] <= 1.0 + TOL).all()),
            "presence_rate <= 1",
        ),
    ]

    # E2 : le dwell agrege par zone doit egaler la somme des segments.
    for layer, group in segments.groupby("layer"):
        expected = group.groupby("zone_id")["dwell_s"].sum()
        observed = metrics[metrics["layer"] == layer].set_index("zone_id")["total_dwell_s"]
        delta = float((expected - observed.reindex(expected.index).fillna(0.0)).abs().max())
        results.append(
            check(f"dwell_agrege_{layer}", delta <= TOL, f"ecart max={delta:.2e} s")
        )

    if not engagement.empty:
        masses = engagement[["m_e", "m_n", "m_u"]].sum(axis=1)
        results.extend(
            [
                check(
                    "masses_normalisees",
                    bool((masses - 1.0).abs().max() <= TOL),
                    f"ecart max={float((masses - 1.0).abs().max()):.2e}",
                ),
                check(
                    "plausibilite_coherente",
                    bool(
                        (engagement["plausibility_e"] >= engagement["belief_e"] - TOL).all()
                        and (
                            engagement["plausibility_e"]
                            - (engagement["belief_e"] + engagement["uncertainty"])
                        ).abs().max()
                        <= TOL
                    ),
                    "Pl = Bel + U",
                ),
                check(
                    "decisions_valides",
                    set(engagement["decision"].unique()) <= DECISIONS,
                    ", ".join(sorted(set(engagement["decision"].unique()))),
                ),
            ]
        )

    if not zone_engagement.empty:
        denominator = (zone_engagement["n_engaged"] + zone_engagement["n_not_engaged"]).clip(lower=1)
        expected_rate = zone_engagement["n_engaged"] / denominator
        rate_delta = float((zone_engagement["engagement_rate"] - expected_rate).abs().max())
        results.extend(
            [
                check(
                    "taux_engagement_coherent",
                    rate_delta <= TOL,
                    f"ecart max={rate_delta:.2e}",
                ),
                check(
                    "taux_engagement_dans_unite",
                    bool(zone_engagement["engagement_rate"].between(0, 1).all()),
                    "0 <= taux <= 1",
                ),
            ]
        )

    heatmap_points = int(np.load(run_dir / "heatmap.npz")["n_points"])
    results.append(
        check("heatmap_complete", heatmap_points == len(tracks), f"{heatmap_points} points")
    )
    return results


def _weighted_decision(score: float, threshold: float = 0.5, margin: float = 0.1) -> str:
    if score >= threshold and (score - (1.0 - score)) >= margin:
        return "engaged"
    if (1.0 - score) >= threshold and ((1.0 - score) - score) >= margin:
        return "not_engaged"
    return "undecided"


def ablation(run_dir: Path) -> pd.DataFrame:
    engagement = pd.read_parquet(run_dir / "engagement.parquet")
    if engagement.empty:
        return pd.DataFrame(
            columns=["weighted_only", "dst_only", "consensus", "n", "mean_conflict"]
        )

    engagement = engagement.copy()
    engagement["weighted_only"] = engagement["weighted_score"].map(_weighted_decision)
    engagement["dst_only"] = engagement["decision"]
    engagement["consensus"] = [
        weighted if weighted == dst else "undecided"
        for weighted, dst in zip(engagement["weighted_only"], engagement["dst_only"], strict=True)
    ]

    rows = []
    for mode in ("weighted_only", "dst_only", "consensus"):
        counts = engagement[mode].value_counts()
        rows.append(
            {
                "mode": mode,
                "n": len(engagement),
                "engaged": int(counts.get("engaged", 0)),
                "not_engaged": int(counts.get("not_engaged", 0)),
                "undecided": int(counts.get("undecided", 0)),
                "undecided_rate": float(counts.get("undecided", 0) / len(engagement)),
                "agreement_with_dst": float((engagement[mode] == engagement["dst_only"]).mean()),
                "mean_conflict": float(engagement["conflict"].mean()),
            }
        )
    return pd.DataFrame(rows)


def evaluate(run_dir: Path) -> Path:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    results = internal_checks(run_dir)
    table = ablation(run_dir)

    failures = [row for row in results if not row["ok"]]
    processing = manifest["processing"]
    summary = {
        "run_id": manifest["run_id"],
        "evaluation_scope": manifest["evaluation_scope"],
        "e2_checks": results,
        "e2_all_green": not failures,
        "e4_processing": {
            key: processing[key]
            for key in (
                "n_frames_processed", "fps_effective", "fps_throughput",
                "wall_time_s", "duration_processed_s", "stage_seconds",
            )
        },
        "e5_ablation": table.to_dict(orient="records"),
    }

    out_dir = run_dir / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "checks.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    table.to_csv(out_dir / "ablation.csv", index=False, encoding="utf-8")

    lines = [
        f"# Evaluation du run `{manifest['run_id']}`",
        "",
        f"- Portee : `{manifest['evaluation_scope']}` (meme clip, aucune generalisation).",
        f"- Frames traitees : {processing['n_frames_processed']}",
        f"- Debit : {processing['fps_throughput']} fps | duree du run : {processing['wall_time_s']} s",
        "",
        "## E2 - Coherence interne",
        "",
        "| Verification | Resultat | Detail |",
        "|---|---|---|",
    ]
    for row in results:
        lines.append(f"| {row['check']} | {'OK' if row['ok'] else 'ECHEC'} | {row['detail']} |")
    lines += ["", f"**Verdict E2 : {'100 % vert' if not failures else 'echecs a corriger'}.**", ""]

    lines += [
        "## E1 - Comptage manuel",
        "",
        "Non executee : aucune annotation humaine n'est fournie. Le kit "
        "`--sample-frames N` exporte les frames et `evaluation/e1_manual_counts.csv` "
        "a remplir par l'auteur. E1 reste indicative (un seul annotateur).",
        "",
    ]

    lines += [
        "## E4 - Cout CPU",
        "",
        "| Etape | Secondes |",
        "|---|---:|",
    ]
    for stage, seconds in processing["stage_seconds"].items():
        lines.append(f"| {stage} | {seconds} |")
    lines += ["", "## E5 - Ablation M3", ""]
    if table.empty:
        lines.append("Aucun engagement calcule (aucun track dans une zone).")
    else:
        lines += [
            "| Mode | Engage | Non engage | Indecis | Taux d'indecision | Accord avec DST | Conflit moyen |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for row in table.itertuples():
            lines.append(
                f"| {row.mode} | {row.engaged} | {row.not_engaged} | {row.undecided} "
                f"| {row.undecided_rate:.3f} | {row.agreement_with_dst:.3f} | {row.mean_conflict:.3f} |"
            )
        lines += [
            "",
            "Lecture : l'accord mesure la stabilite des decisions, pas leur justesse "
            "(aucune verite terrain). Le taux d'indecision est le cout assume de la "
            "decision tri-etat.",
        ]

    path = out_dir / "evaluation.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def compare(run_a: Path, run_b: Path) -> dict[str, object]:
    def hashes(root: Path) -> dict[str, str]:
        return {
            path.name: artifact_digest(path)
            for path in sorted(root.iterdir())
            if path.is_file() and path.name not in EXCLUDED_FROM_HASH
        }

    first, second = hashes(run_a), hashes(run_b)
    common = sorted(set(first) & set(second))
    result: dict[str, object] = {
        "run_a": str(run_a),
        "run_b": str(run_b),
        "identical": [name for name in common if first[name] == second[name]],
        "different": [name for name in common if first[name] != second[name]],
        "only_in_a": sorted(set(first) - set(second)),
        "only_in_b": sorted(set(second) - set(first)),
        "note": "manifest.json et run.log exclus (timestamps non deterministes).",
    }

    rows = []
    for name in sorted(set(first) | set(second)):
        if name not in second:
            status = "absent de B"
        elif name not in first:
            status = "absent de A"
        else:
            status = "identique" if first[name] == second[name] else "DIFFERENT"
        rows.append(f"| `{name}` | {status} |")

    ok = not result["different"] and not result["only_in_a"] and not result["only_in_b"]
    verdict = (
        f"{len(result['identical'])}/{len(common)} artefacts identiques, 0 ecart"
        if ok
        else "ecart detecte : verifier les artefacts listes"
    )
    out_dir = run_a / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = out_dir / "reproducibility.md"
    report.write_text(
        "\n".join(
            [
                "# E3 - Reproductibilite des artefacts",
                "",
                f"- Run A : `{run_a.name}`",
                f"- Run B : `{run_b.name}`",
                "- Methode : SHA-256 du contenu (`.npz` hashe par tableau, pas par archive ZIP).",
                "- Exclus : `manifest.json`, `run.log`, `overlay.mp4`, `evaluation.md`.",
                "",
                "| Artefact | Statut |",
                "|---|---|",
                *rows,
                "",
                f"**Verdict E3 : {verdict}.**",
                "",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    result["report"] = str(report)
    return result


def sample_frames(run_dir: Path, count: int, seed: int = 42) -> Path:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    video_path = manifest["video"]["path"]
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise RuntimeError(f"video illisible : {video_path}")

    total = int(manifest["processing"]["n_frames_processed"])
    rng = random.Random(seed)
    picked = sorted(rng.sample(range(total), min(count, total)))
    out_dir = run_dir / "evaluation" / "frames"
    out_dir.mkdir(parents=True, exist_ok=True)

    tracks = pd.read_parquet(run_dir / "tracks.parquet")
    rows = []
    try:
        for frame_idx in picked:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = capture.read()
            if not ok:
                continue
            name = f"frame_{frame_idx:05d}.png"
            cv2.imwrite(str(out_dir / name), frame)
            detected = int((tracks["frame_idx"] == frame_idx).sum())
            rows.append({"frame_idx": frame_idx, "image": name, "detected": detected, "manual": ""})
    finally:
        capture.release()

    path = run_dir / "evaluation" / "e1_manual_counts.csv"
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluation E1-E5 d'un run ShopSight.")
    parser.add_argument("--run", type=Path, help="dossier du run a evaluer")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("A", "B"))
    parser.add_argument("--sample-frames", type=int, default=0, help="exporte N frames pour E1")
    args = parser.parse_args(argv)

    if args.compare:
        result = compare(*args.compare)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if not result["different"] else 3

    if not args.run:
        parser.error("--run ou --compare est requis")
    if not (args.run / "manifest.json").is_file():
        print(f"ERREUR : manifeste introuvable dans {args.run}", file=sys.stderr)
        return 2

    if args.sample_frames > 0:
        path = sample_frames(args.run, args.sample_frames)
        print(f"frames exportees : {path}")
        print("Remplir la colonne 'manual' puis calculer l'ecart dans evaluation.md.")
        return 0

    path = evaluate(args.run)
    print(f"evaluation ecrite : {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
