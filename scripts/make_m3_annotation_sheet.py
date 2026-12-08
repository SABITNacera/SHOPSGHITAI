"""Feuille d'annotation M3 : observations et fenetres temporelles, sans scores.

Une observation M3 (``layer:zone_id:track_uid``) agrege **toutes** les visites
d'une piste dans une zone. Pour annoter l'engagement, il faut donc connaitre
chaque fenetre ``start_ts``/``end_ts`` correspondante et pouvoir se positionner
dans ``overlay.mp4``.

Le script construit un CSV **aveugle aux sorties du modele** : aucune colonne
``v_T``/``v_D``/``v_V``, aucun score, aucune masse, aucune decision. Il ne
contient que l'identifiant, la zone, les fenetres temporelles et deux colonnes
vides ``label`` et ``notes``.

Le label doit etre observe sur la video, jamais deduit du dwell, de la decision
ni du score. Le protocole et la definition du construit sont dans
``annotations/README.md``.

Usage :
    python scripts/make_m3_annotation_sheet.py --run runs/<id>
    python scripts/make_m3_annotation_sheet.py --run runs/<id> --layer all
    python scripts/make_m3_annotation_sheet.py --run runs/<id> --out annotations/annotateur_a.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "annotations" / "m3_annotation_sheet.csv"
LAYERS = ("commercial", "functional", "all")

OBSERVATION_COLUMNS = {
    "observation_id",
    "layer",
    "zone_id",
    "zone_name",
    "track_uid",
    "dwell_s",
}
SEGMENT_COLUMNS = {"layer", "zone_id", "track_id", "start_ts", "end_ts", "dwell_s"}

ANNOTATION_COLUMNS = [
    "observation_id",
    "layer",
    "zone_id",
    "zone_name",
    "track_uid",
    "n_windows",
    "dwell_s",
    "first_start_s",
    "last_end_s",
    "visit_windows_s",
    "visit_windows_tc",
    "label",
    "notes",
]
FORBIDDEN_COLUMNS = {
    "v_T",
    "v_D",
    "v_V",
    "weighted_score",
    "weighted_decision",
    "m_e",
    "m_n",
    "m_u",
    "dst_belief",
    "dst_plausibility",
    "dst_uncertainty",
    "dst_conflict",
    "decision",
    "agreement",
    "mean_dist_norm",
}


def _require_columns(frame: pd.DataFrame, required: set[str], path: Path) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"colonnes manquantes dans {path} : {missing}")


def _read_parquet(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"artefact introuvable : {path}")
    return pd.read_parquet(path)


def _timecode(seconds: float) -> str:
    """Convertit des secondes en ``mm:ss.mmm``, sans arrondi bancal a 60 s."""
    if seconds < 0.0:
        raise ValueError(f"temps negatif : {seconds}")
    total_ms = int(round(seconds * 1000.0))
    minutes, remainder_ms = divmod(total_ms, 60_000)
    return f"{minutes:02d}:{remainder_ms / 1000.0:06.3f}"


def _windows(
    segments: pd.DataFrame,
) -> dict[tuple[str, int, int], list[tuple[float, float, float]]]:
    """Fenetres ``(start_ts, end_ts, dwell_s)`` triees par debut.

    ``dwell_s`` vient du segment : c'est la duree publiee par le pipeline
    (``n_frames / fps``). Elle differe legerement de ``end_ts - start_ts``,
    qui mesure l'intervalle entre deux timestamps de frames.
    """
    grouped: dict[tuple[str, int, int], list[tuple[float, float, float]]] = {}
    for row in segments.itertuples(index=False):
        key = (str(row.layer), int(row.zone_id), int(row.track_id))
        grouped.setdefault(key, []).append(
            (float(row.start_ts), float(row.end_ts), float(row.dwell_s))
        )
    for values in grouped.values():
        values.sort()
    return grouped


def build_sheet(run_dir: str | Path, layer: str = "commercial") -> pd.DataFrame:
    """Construit la feuille d'annotation d'un run, triee par zone et chronologie.

    ``layer`` vaut ``commercial``, ``functional`` ou ``all``. Une observation
    sans segment correspondant, ou dont la duree ne correspond pas a la somme
    des segments, leve ``ValueError`` : la feuille ne doit pas masquer un
    artefact incoherent.
    """
    if layer not in LAYERS:
        raise ValueError(f"couche inconnue : {layer} (attendu : {', '.join(LAYERS)})")

    run_path = Path(run_dir)
    observations_path = run_path / "observations.parquet"
    segments_path = run_path / "segments.parquet"
    observations = _read_parquet(observations_path)
    segments = _read_parquet(segments_path)
    _require_columns(observations, OBSERVATION_COLUMNS, observations_path)
    _require_columns(segments, SEGMENT_COLUMNS, segments_path)

    if layer != "all":
        observations = observations[observations["layer"] == layer].copy()
        segments = segments[segments["layer"] == layer].copy()
    if observations.empty:
        raise ValueError(f"aucune observation pour la couche {layer} dans {run_path}")
    duplicated = observations["observation_id"][
        observations["observation_id"].duplicated()
    ].unique()
    if len(duplicated) > 0:
        raise ValueError(f"identifiants d'observation dupliques : {duplicated[:5].tolist()}")

    windows_by_key = _windows(segments)
    rows: list[dict[str, object]] = []
    for observation in observations.itertuples(index=False):
        key = (
            str(observation.layer),
            int(observation.zone_id),
            int(observation.track_uid),
        )
        windows = windows_by_key.get(key)
        if not windows:
            raise ValueError(
                "observation sans segment temporel : "
                f"{observation.observation_id} (cle {key})"
            )
        total_dwell = sum(dwell for _, _, dwell in windows)
        if abs(total_dwell - float(observation.dwell_s)) > 1e-3:
            raise ValueError(
                "duree incoherente pour "
                f"{observation.observation_id} : observations={observation.dwell_s:.6f} s, "
                f"segments={total_dwell:.6f} s"
            )
        first_start = windows[0][0]
        last_end = windows[-1][1]
        rows.append(
            {
                "observation_id": str(observation.observation_id),
                "layer": str(observation.layer),
                "zone_id": int(observation.zone_id),
                "zone_name": str(observation.zone_name),
                "track_uid": int(observation.track_uid),
                "n_windows": len(windows),
                "dwell_s": round(float(observation.dwell_s), 3),
                "first_start_s": round(first_start, 3),
                "last_end_s": round(last_end, 3),
                "visit_windows_s": ";".join(
                    f"{start:.3f}-{end:.3f}" for start, end, _ in windows
                ),
                "visit_windows_tc": ";".join(
                    f"{_timecode(start)}-{_timecode(end)}" for start, end, _ in windows
                ),
                "label": "",
                "notes": "",
            }
        )

    sheet = pd.DataFrame(rows, columns=ANNOTATION_COLUMNS)
    leaked = sorted(FORBIDDEN_COLUMNS & set(sheet.columns))
    if leaked:
        raise ValueError(f"colonnes interdites dans la feuille : {leaked}")
    return sheet.sort_values(
        ["layer", "zone_id", "first_start_s", "track_uid"], kind="stable"
    ).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Feuille d'annotation M3 aveugle, avec fenetres temporelles."
    )
    parser.add_argument("--run", type=Path, required=True, help="run contenant observations/segments")
    parser.add_argument(
        "--layer",
        default="commercial",
        choices=LAYERS,
        help="couche a annoter (defaut : commercial)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="CSV de sortie")
    parser.add_argument(
        "--force",
        action="store_true",
        help="ecraser un fichier existant (risque : effacer des labels deja saisis)",
    )
    args = parser.parse_args(argv)

    output = args.out.resolve()
    if output.exists() and not args.force:
        print(
            f"refus d'ecraser {output} : ajouter --force si aucune annotation n'y est saisie",
            file=sys.stderr,
        )
        return 3

    try:
        sheet = build_sheet(args.run, layer=args.layer)
    except (FileNotFoundError, ValueError) as error:
        print(f"erreur : {error}", file=sys.stderr)
        return 2

    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(output, index=False, encoding="utf-8")
    zones = ", ".join(
        f"{zone_id} ({count})"
        for zone_id, count in sheet.groupby("zone_id").size().items()
    )
    print(
        f"feuille : {len(sheet)} observation(s), "
        f"{int(sheet['n_windows'].sum())} fenetre(s), zones : {zones}"
    )
    print(f"ecrit : {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
