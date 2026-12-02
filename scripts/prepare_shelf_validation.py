import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# ============================================================
# SHOP SIGHT AI
# Préparation de la validation humaine des segments d'étagères
# Run : 20261201T101244Z_becc10
# ============================================================

print("=" * 65, flush=True)
print("SHOP SIGHT AI - PREPARATION VALIDATION HUMAINE", flush=True)
print("=" * 65, flush=True)


# ------------------------------------------------------------
# 1. CONFIGURATION DES CHEMINS
# ------------------------------------------------------------

ROOT = Path(r"D:\Master2\PFE_STRARTUP_RETAIL2027")

RUN_ID = "20261201T101244Z_becc10"
RUN_DIR = ROOT / "runs" / RUN_ID

PARQUET = RUN_DIR / "shelf_distance.parquet"
VIDEO = ROOT / "legacy" / "cctv_heatmap" / "HD_CCTV.mp4"
MANIFEST = RUN_DIR / "manifest.json"

OUTPUT = RUN_DIR / "human_validation"
EVIDENCE = OUTPUT / "evidence"

TARGETS = ["Reyon_B", "Reyon_D", "Reyon_c"]

MAX_PER_SEGMENT = 5

print("\n[INFO] Projet :", ROOT, flush=True)
print("[INFO] Run :", RUN_ID, flush=True)


# ------------------------------------------------------------
# 2. VERIFICATION DES FICHIERS
# ------------------------------------------------------------

print("\n[ETAPE 1] Verification des fichiers", flush=True)

required_files = [
    PARQUET,
    VIDEO,
    MANIFEST,
]

for path in required_files:
    print(f"  - {path.name}: {path.exists()}", flush=True)

    if not path.exists():
        raise FileNotFoundError(
            f"Fichier indispensable introuvable : {path}"
        )

print("[OK] Tous les fichiers sont presents.", flush=True)


# ------------------------------------------------------------
# 3. CREATION DES DOSSIERS
# ------------------------------------------------------------

print("\n[ETAPE 2] Creation des dossiers", flush=True)

OUTPUT.mkdir(parents=True, exist_ok=True)
EVIDENCE.mkdir(parents=True, exist_ok=True)

print("[OK] Dossier :", OUTPUT, flush=True)
print("[OK] Dossier :", EVIDENCE, flush=True)


# ------------------------------------------------------------
# 4. LECTURE DU MANIFESTE
# ------------------------------------------------------------

print("\n[ETAPE 3] Lecture du manifeste", flush=True)

with open(MANIFEST, encoding="utf-8") as file:
    manifest = json.load(file)

video_info = manifest["video"]

expected_width = int(video_info["width"])
expected_height = int(video_info["height"])

segments = manifest["shelf_line_distance"]["segments"]

if not segments:
    raise ValueError("Aucun segment dans le manifeste.")

print("[OK] Resolution attendue :",
      expected_width, "x", expected_height, flush=True)

print("[OK] Nombre de segments :",
      len(segments), flush=True)


# ------------------------------------------------------------
# 5. ORGANISATION DES SEGMENTS PAR ZONE
# ------------------------------------------------------------

print("\n[ETAPE 4] Organisation des segments par zone", flush=True)

segments_by_zone = {}

segment_ids = set()

for item in segments:

    segment_id = str(item["segment_id"])

    if segment_id in segment_ids:
        raise ValueError(
            f"Identifiant de segment duplique : {segment_id}"
        )

    segment_ids.add(segment_id)

    geometry = item.get("coordinates")

    if not geometry:
        print(
            f"[ATTENTION] Geometrie absente : {segment_id}",
            flush=True
        )
        continue

    zone_layer = str(item["zone_layer"]).strip()
    zone_id = int(item["zone_id"])

    zone_key = (zone_layer, zone_id)

    segments_by_zone.setdefault(zone_key, []).append(item)

    print(
        f"  {segment_id} -> {zone_layer}, zone {zone_id}",
        flush=True
    )

for target in TARGETS:
    if target not in segment_ids:
        raise ValueError(
            f"Segment demande absent du manifeste : {target}"
        )

print("[OK] Segments organises par zone.", flush=True)


# ------------------------------------------------------------
# 6. LECTURE DU PARQUET
# ------------------------------------------------------------

print("\n[ETAPE 5] Lecture de shelf_distance.parquet", flush=True)

df = pd.read_parquet(PARQUET)

print("[OK] Dimensions :", df.shape, flush=True)

print("[INFO] Colonnes :", df.columns.tolist(), flush=True)

required_columns = [
    "frame_idx",
    "track_id",
    "point_x",
    "point_y",
    "distance_px",
    "distance_norm_diag",
    "shelf_distance_norm",
    "shelf_geometry_valid",
    "shelf_nearest_id",
    "shelf_visual_confirmed",
    "zone_layer",
    "zone_id",
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Colonnes manquantes dans le Parquet : {missing_columns}"
    )

print("[OK] Structure du Parquet valide.", flush=True)


# ------------------------------------------------------------
# 7. FILTRAGE DES OBSERVATIONS EXPLOITABLES
# ------------------------------------------------------------

print("\n[ETAPE 6] Filtrage des observations", flush=True)

valid = df[
    df["shelf_geometry_valid"].eq(True)
    & df["shelf_visual_confirmed"].eq(True)
    & df["shelf_nearest_id"].isin(TARGETS)
    & df["zone_layer"].eq("commercial")
].copy()

valid["zone_id_int"] = pd.to_numeric(
    valid["zone_id"],
    errors="coerce"
)

valid = valid.dropna(
    subset=[
        "frame_idx",
        "track_id",
        "point_x",
        "point_y",
        "zone_id_int",
    ]
).copy()

valid["zone_id_int"] = valid["zone_id_int"].astype(int)

valid["zone_key"] = list(
    zip(
        valid["zone_layer"].astype(str),
        valid["zone_id_int"],
        strict=False,
    )
)

# Conserver uniquement les observations dont le segment
# automatique appartient aux segments admissibles de la zone.

valid["auto_matches_zone"] = valid.apply(
    lambda row: str(row["shelf_nearest_id"]) in {
        item["segment_id"]
        for item in segments_by_zone.get(
            row["zone_key"], []
        )
    },
    axis=1,
)

n_zone_mismatch = int(
    (~valid["auto_matches_zone"]).sum()
)

print(
    "[INFO] Associations automatiques hors segments admissibles :",
    n_zone_mismatch,
    flush=True,
)

valid = valid[valid["auto_matches_zone"]].copy()

print("\n[INFO] Bilan par segment :", flush=True)

for name in TARGETS:

    sub = valid[valid["shelf_nearest_id"] == name]

    print(
        f"  {name}: "
        f"{len(sub)} observations, "
        f"{sub['track_id'].nunique()} tracks, "
        f"{sub['frame_idx'].nunique()} frames",
        flush=True,
    )

if valid.empty:
    raise RuntimeError(
        "Aucune observation exploitable après filtrage."
    )


# ------------------------------------------------------------
# 8. SELECTION DES TRACKS REPRESENTATIFS
# ------------------------------------------------------------

print("\n[ETAPE 7] Selection des observations", flush=True)

selected = []
selection_summary = []

for name in TARGETS:

    sub = valid[
        valid["shelf_nearest_id"] == name
    ].copy()

    track_rows = []

    # Une observation centrale par track et par segment.
    for _track_id, track in sub.groupby("track_id"):

        track = track.sort_values("frame_idx")

        middle_position = len(track) // 2

        track_rows.append(
            track.iloc[middle_position].copy()
        )

    if not track_rows:

        print(
            f"[ATTENTION] Aucun track pour {name}",
            flush=True,
        )

        selection_summary.append({
            "segment_id": name,
            "available_tracks": 0,
            "selected_samples": 0,
        })

        continue

    candidates = pd.DataFrame(track_rows)

    candidates = candidates.sort_values(
        ["frame_idx", "track_id"]
    ).reset_index(drop=True)

    n = min(MAX_PER_SEGMENT, len(candidates))

    # Echantillonnage régulier dans la liste des tracks.
    positions = np.linspace(
        0,
        len(candidates) - 1,
        num=n,
    ).round().astype(int)

    segment_selected = 0

    for position in positions:

        row = candidates.iloc[int(position)].copy()

        selected.append(row)

        segment_selected += 1

    selection_summary.append({
        "segment_id": name,
        "available_tracks": len(candidates),
        "selected_samples": segment_selected,
    })

    print(
        f"  {name}: {segment_selected} observations selectionnees "
        f"sur {len(candidates)} tracks",
        flush=True,
    )

if not selected:
    raise RuntimeError(
        "Aucune observation selectionnee."
    )

print(
    "[OK] Total des observations selectionnees :",
    len(selected),
    flush=True,
)


# ------------------------------------------------------------
# 9. OUVERTURE DE LA VIDEO
# ------------------------------------------------------------

print("\n[ETAPE 8] Ouverture de la video source", flush=True)

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError(
        f"Impossible d'ouvrir la video : {VIDEO}"
    )

video_frames = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)

video_width = int(
    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
)

video_height = int(
    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
)

print("[OK] Frames :", video_frames, flush=True)

print(
    "[OK] Resolution reelle :",
    video_width,
    "x",
    video_height,
    flush=True,
)

if (
    video_width != expected_width
    or video_height != expected_height
):
    raise RuntimeError(
        "La resolution de la video ne correspond pas "
        "au manifeste. Verification necessaire."
    )


# ------------------------------------------------------------
# 10. PARAMETRES DE VISUALISATION
# ------------------------------------------------------------

colors = [
    (255, 100, 0),
    (0, 180, 255),
    (0, 200, 0),
    (255, 0, 180),
    (180, 100, 255),
    (0, 220, 220),
]

review_rows = []
machine_rows = []

image_count = 0


# ------------------------------------------------------------
# 11. EXTRACTION ET ANNOTATION DES IMAGES
# ------------------------------------------------------------

print("\n[ETAPE 9] Generation des preuves visuelles", flush=True)

try:

    for index, row in enumerate(selected, start=1):

        frame_idx = int(row["frame_idx"])
        track_id = int(row["track_id"])

        zone_layer = str(row["zone_layer"])
        zone_id = int(row["zone_id_int"])

        zone_key = (zone_layer, zone_id)

        eligible_segments = segments_by_zone.get(
            zone_key, []
        )

        if not eligible_segments:

            print(
                f"[ATTENTION] Aucun segment admissible "
                f"pour la zone {zone_key}",
                flush=True,
            )
            continue

        # Vérification de l'index de frame.
        if frame_idx < 0 or frame_idx >= video_frames:

            print(
                f"[IGNORE] Frame invalide : {frame_idx}",
                flush=True,
            )
            continue

        # Accès à la frame exacte.
        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_idx,
        )

        ok, frame = cap.read()

        if not ok:

            print(
                f"[ERREUR] Lecture impossible : frame {frame_idx}",
                flush=True,
            )
            continue

        height, width = frame.shape[:2]

        # ----------------------------------------------------
        # Dessiner uniquement les segments admissibles
        # de la zone concernée.
        # ----------------------------------------------------

        for color_index, item in enumerate(
            eligible_segments
        ):

            geometry = item["coordinates"]

            segment_name = item["segment_id"]

            x1 = int(round(
                float(geometry["x1"]) * width
            ))

            y1 = int(round(
                float(geometry["y1"]) * height
            ))

            x2 = int(round(
                float(geometry["x2"]) * width
            ))

            y2 = int(round(
                float(geometry["y2"]) * height
            ))

            color = colors[
                color_index % len(colors)
            ]

            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2,
                cv2.LINE_AA,
            )

            # Position du nom du segment.
            mx = (x1 + x2) // 2
            my = (y1 + y2) // 2

            cv2.putText(
                frame,
                segment_name,
                (mx, max(15, my - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
                cv2.LINE_AA,
            )

        # ----------------------------------------------------
        # Dessiner le point bottom_center
        # ----------------------------------------------------

        px = int(round(float(row["point_x"])))
        py = int(round(float(row["point_y"])))

        if not (
            0 <= px < width
            and 0 <= py < height
        ):

            print(
                f"[IGNORE] Point hors image : "
                f"frame={frame_idx}, track={track_id}",
                flush=True,
            )
            continue

        # Point rouge : pied de la boîte englobante.
        cv2.circle(
            frame,
            (px, py),
            6,
            (0, 0, 255),
            -1,
        )

        cv2.circle(
            frame,
            (px, py),
            9,
            (255, 255, 255),
            1,
        )

        cv2.putText(
            frame,
            "BOTTOM CENTER",
            (max(0, px - 40), max(15, py - 13)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )

        # ----------------------------------------------------
        # Informations de contexte neutres.
        # Ne jamais afficher le shelf_nearest_id automatique
        # dans l'image destinée à l'évaluateur.
        # ----------------------------------------------------

        sample_id = f"S{index:03d}"

        header = (
            f"{sample_id} | Frame {frame_idx} | "
            f"Track {track_id} | Zone {zone_id}"
        )

        cv2.rectangle(
            frame,
            (0, 0),
            (width, 25),
            (35, 35, 35),
            -1,
        )

        cv2.putText(
            frame,
            header,
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # ----------------------------------------------------
        # Sauvegarde de la preuve.
        # ----------------------------------------------------

        filename = (
            f"{sample_id}_frame_{frame_idx}_"
            f"track_{track_id}.jpg"
        )

        image_path = EVIDENCE / filename

        saved = cv2.imwrite(
            str(image_path),
            frame,
        )

        if not saved:

            raise RuntimeError(
                f"Impossible d'enregistrer l'image : {image_path}"
            )

        image_count += 1

        # ----------------------------------------------------
        # FICHE HUMAINE
        # Aucun résultat automatique dans cette fiche.
        # ----------------------------------------------------

        candidate_names = [
            item["segment_id"]
            for item in eligible_segments
        ]

        review_rows.append({

            "sample_id": sample_id,

            "run_id": RUN_ID,

            "frame_idx": frame_idx,

            "track_id": track_id,

            "zone_layer": zone_layer,

            "zone_id": zone_id,

            "candidate_segments": ";".join(
                candidate_names
            ),

            "evidence_path": str(image_path),

            "human_segment_id": "",

            "validation_status": "",

            "review_note": "",

            "reviewer": "",

            "review_date": "",
        })

        # ----------------------------------------------------
        # REFERENCE MACHINE
        # A conserver séparément jusqu'à la fin
        # de l'identification humaine indépendante.
        # ----------------------------------------------------

        machine_rows.append({

            "sample_id": sample_id,

            "run_id": RUN_ID,

            "frame_idx": frame_idx,

            "track_id": track_id,

            "zone_layer": zone_layer,

            "zone_id": zone_id,

            "shelf_nearest_id_auto": str(
                row["shelf_nearest_id"]
            ),

            "distance_px": float(
                row["distance_px"]
            ),

            "distance_norm_diag": float(
                row["distance_norm_diag"]
            ),

            "shelf_distance_norm": float(
                row["shelf_distance_norm"]
            ),

        })

        print(
            f"[IMAGE OK] {filename}",
            flush=True,
        )

finally:

    cap.release()


# ------------------------------------------------------------
# 12. EXPORT DES FICHIERS CSV
# ------------------------------------------------------------

print("\n[ETAPE 10] Export des fichiers CSV", flush=True)

review_df = pd.DataFrame(review_rows)

machine_df = pd.DataFrame(machine_rows)

summary_df = pd.DataFrame(selection_summary)

review_path = OUTPUT / "review_sheet.csv"

machine_path = OUTPUT / "machine_reference.csv"

summary_path = OUTPUT / "selection_summary.csv"

review_df.to_csv(
    review_path,
    index=False,
    encoding="utf-8-sig",
)

machine_df.to_csv(
    machine_path,
    index=False,
    encoding="utf-8-sig",
)

summary_df.to_csv(
    summary_path,
    index=False,
    encoding="utf-8-sig",
)


# ------------------------------------------------------------
# 13. CONTROLE FINAL
# ------------------------------------------------------------

actual_images = list(
    EVIDENCE.glob("*.jpg")
)

print("\n" + "=" * 65, flush=True)

print("GENERATION TERMINEE", flush=True)

print("=" * 65, flush=True)

print(
    "Nombre d'images generees :",
    image_count,
    flush=True,
)

print(
    "Images JPG presentes :",
    len(actual_images),
    flush=True,
)

print(
    "Fiche humaine :",
    review_path,
    flush=True,
)

print(
    "Reference automatique :",
    machine_path,
    flush=True,
)

print(
    "Resume selection :",
    summary_path,
    flush=True,
)

print(
    "Dossier des preuves :",
    EVIDENCE,
    flush=True,
)

if image_count != len(review_df):

    print(
        "[ATTENTION] Nombre d'images et de lignes CSV different.",
        flush=True,
    )

if image_count == 0:

    print(
        "[ERREUR] Aucune image n'a ete generee.",
        flush=True,
    )

    sys.exit(1)

print(
    "\n[OK] Preparation de la validation humaine terminee.",
    flush=True,
)

print(
    "[INFO] Aucune validation humaine n'a encore ete enregistree.",
    flush=True,
)
