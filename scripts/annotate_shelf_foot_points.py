"""Interface OpenCV pour cliquer le pied réel d'un échantillon.

Le point cliqué est indépendant du ``bottom_center`` machine. Il est enregistré
dans ``foot_point_review.csv`` ; le recalcul des distances se fait ensuite avec
``recompute_shelf_foot_distances.py``. Aucune image ni annotation existante
n'est modifiée.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from shopsight.foot_point import (
    FOOT_REVIEW_COLUMNS,
    FootPointDraft,
    build_foot_point_rows,
    draw_foot_point,
    foot_click_is_consistent,
    load_original_points,
    load_target_boxes,
    read_csv_rows,
    write_csv_rows,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = ROOT / "runs" / "20261201T101244Z_becc10"
DEFAULT_REVIEW_CSV = DEFAULT_RUN_DIR / "human_validation" / "mismatch_review.csv"
DEFAULT_PARQUET = DEFAULT_RUN_DIR / "shelf_distance.parquet"
DEFAULT_TRACKS = DEFAULT_RUN_DIR / "tracks.parquet"
DEFAULT_OUTPUT = DEFAULT_RUN_DIR / "human_validation" / "foot_point_review.csv"
WINDOW_NAME = "ShopSight - pied reel"
PANEL_WIDTH = 320
TAB_WIDTH = 46
PANEL_BG = (245, 245, 245)
PANEL_TEXT = (25, 25, 25)
PANEL_MUTED = (95, 95, 95)
BUTTON_BG = (225, 225, 225)
BUTTON_ACTIVE = (180, 220, 255)
BUTTON_TEXT = (20, 20, 20)
BUTTON_HEIGHT = 32
BUTTON_GAP = 6
BUTTONS = (
    ("save", "SAVE / SUIVANT"),
    ("clear", "EFFACER LE CLIC"),
    ("not_visible", "PIED NON VISIBLE"),
    ("prev", "PRECEDENT"),
    ("toggle_panel", "MASQUER PANNEAU (H)"),
    ("quit", "QUITTER"),
)


def _resolve_evidence(value: str, base: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path)


def _button_rects() -> dict[str, tuple[int, int, int, int]]:
    rects: dict[str, tuple[int, int, int, int]] = {}
    y = 248
    for key, _ in BUTTONS:
        rects[key] = (18, y, PANEL_WIDTH - 36, BUTTON_HEIGHT)
        y += BUTTON_HEIGHT + BUTTON_GAP
    return rects


def _hit_button(x: int, y: int) -> str | None:
    for key, (bx, by, bw, bh) in _button_rects().items():
        if bx <= x <= bx + bw and by <= y <= by + bh:
            return key
    return None


def _hit_tab(x: int, y: int) -> bool:
    del y
    return 0 <= x < TAB_WIDTH


def _wrap_text(text: str, max_chars: int = 42) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and len(candidate) > max_chars:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _draw_panel(
    canvas: np.ndarray,
    *,
    index: int,
    total: int,
    source: dict[str, str],
    draft: FootPointDraft,
    message: str,
) -> None:
    x0 = canvas.shape[1] - PANEL_WIDTH
    cv2.rectangle(canvas, (x0, 0), (canvas.shape[1], canvas.shape[0]), PANEL_BG, -1)
    cv2.line(canvas, (x0, 0), (x0, canvas.shape[0]), (180, 180, 180), 1)
    left = x0 + 18
    cv2.putText(
        canvas,
        "SHOP SIGHT - PIED REEL",
        (left, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        PANEL_TEXT,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Echantillon {index + 1}/{total} : {source.get('sample_id', '')}",
        (left, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        PANEL_TEXT,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"frame {source.get('frame_idx', '')}  track {source.get('track_id', '')}",
        (left, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        PANEL_MUTED,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Clic gauche = pied de la personne cible.",
        (left, 112),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        PANEL_TEXT,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Cadre orange = cible ; rouge = machine.",
        (left, 134),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        PANEL_MUTED,
        1,
        cv2.LINE_AA,
    )
    if draft.has_point:
        foot_text = f"Pied : x={draft.x:.1f}  y={draft.y:.1f}"
    elif not draft.foot_visible:
        foot_text = "Pied : marque non visible"
    else:
        foot_text = "Pied : a cliquer"
    cv2.putText(
        canvas,
        foot_text,
        (left, 162),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (0, 120, 0) if draft.has_point else (0, 0, 200),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Clavier : ENTER/S sauver, R effacer,",
        (left, 192),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        PANEL_MUTED,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "X non visible, P precedent, ESC quitter.",
        (left, 208),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        PANEL_MUTED,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "H masquer / afficher ce panneau.",
        (left, 224),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        PANEL_MUTED,
        1,
        cv2.LINE_AA,
    )

    for key, label in BUTTONS:
        bx, by, bw, bh = _button_rects()[key]
        active = key == "save" and draft.has_point
        cv2.rectangle(
            canvas,
            (bx, by),
            (bx + bw, by + bh),
            BUTTON_ACTIVE if active else BUTTON_BG,
            -1,
        )
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (150, 150, 150), 1)
        cv2.putText(
            canvas,
            label,
            (bx + 10, by + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            BUTTON_TEXT,
            1,
            cv2.LINE_AA,
        )

    if message:
        lines = _wrap_text(message)
        for offset, line in enumerate(lines):
            cv2.putText(
                canvas,
                line,
                (left, canvas.shape[0] - 16 - (len(lines) - 1 - offset) * 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (0, 0, 200),
                1,
                cv2.LINE_AA,
            )


def _draw_tab(canvas: np.ndarray) -> None:
    """Onglet étroit pour rouvrir le panneau sans masquer les clients."""
    x0 = canvas.shape[1] - TAB_WIDTH
    cv2.rectangle(canvas, (x0, 0), (canvas.shape[1], canvas.shape[0]), (215, 215, 215), -1)
    cv2.line(canvas, (x0, 0), (x0, canvas.shape[0]), (150, 150, 150), 1)
    top = max(20, canvas.shape[0] // 2 - 46)
    cv2.putText(
        canvas,
        "<",
        (x0 + 18, top - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        BUTTON_TEXT,
        1,
        cv2.LINE_AA,
    )
    for offset, letter in enumerate("AIDE"):
        cv2.putText(
            canvas,
            letter,
            (x0 + 14, top + 16 + offset * 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            BUTTON_TEXT,
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        canvas,
        "H",
        (x0 + 15, canvas.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        PANEL_MUTED,
        1,
        cv2.LINE_AA,
    )


def _load_existing(output_path: Path) -> tuple[dict[str, FootPointDraft], dict[str, tuple[int, int]]]:
    drafts: dict[str, FootPointDraft] = {}
    image_sizes: dict[str, tuple[int, int]] = {}
    if not output_path.is_file():
        return drafts, image_sizes
    for row in read_csv_rows(output_path):
        sample_id = str(row.get("sample_id", "")).strip()
        if not sample_id:
            continue
        try:
            width = int(str(row.get("image_width", "")))
            height = int(str(row.get("image_height", "")))
        except ValueError:
            width = height = 0
        if width and height:
            image_sizes[sample_id] = (width, height)
        draft = FootPointDraft()
        visible = str(row.get("foot_visible", "")).strip().lower()
        if visible == "no":
            draft.mark_not_visible()
        elif visible == "yes":
            try:
                draft.place(
                    float(str(row.get("human_foot_x", ""))),
                    float(str(row.get("human_foot_y", ""))),
                    width=width,
                    height=height,
                )
            except ValueError:
                draft.clear()
        drafts[sample_id] = draft
    return drafts, image_sizes


def _make_mouse_callback(
    *,
    draft: FootPointDraft,
    width: int,
    height: int,
    display_width: int,
    scale: float,
    state: dict[str, str | None],
    target_box: tuple[float, float, float, float] | None = None,
):
    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        del flags, param
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if x < display_width:
            click_x = x / scale
            click_y = y / scale
            if target_box is not None and not foot_click_is_consistent(
                click_x, click_y, target_box
            ):
                state["message"] = "Hors axe de la personne cible : reclique son pied."
                return
            draft.place(
                click_x,
                click_y,
                width=width,
                height=height,
            )
            state["message"] = ""
            return
        if state.get("panel") == "closed":
            if _hit_tab(x - display_width, y):
                state["action"] = "toggle_panel"
            return
        action = _hit_button(x - display_width, y)
        if action is not None:
            state["action"] = action

    return on_mouse


def _save(
    output_path: Path,
    source_rows: list[dict[str, str]],
    drafts: dict[str, FootPointDraft],
    image_sizes: dict[str, tuple[int, int]],
    *,
    reviewer: str,
    review_date: str,
) -> None:
    rows = build_foot_point_rows(
        source_rows,
        drafts,
        image_sizes,
        reviewer=reviewer,
        review_date=review_date,
    )
    write_csv_rows(output_path, FOOT_REVIEW_COLUMNS, rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Cliquer le pied reel des echantillons de validation."
    )
    parser.add_argument("--review-csv", type=Path, default=DEFAULT_REVIEW_CSV)
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--tracks", type=Path, default=DEFAULT_TRACKS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--scale", type=float, default=1.5)
    parser.add_argument("--reviewer", default="")
    parser.add_argument("--review-date", default="")
    args = parser.parse_args()

    if args.scale < 1.5:
        parser.error("--scale doit etre >= 1.5 pour afficher tous les boutons")
    if not args.review_csv.is_file():
        parser.error(f"fiche source introuvable : {args.review_csv}")

    source_rows = read_csv_rows(args.review_csv)
    if not source_rows:
        parser.error(f"aucune ligne dans {args.review_csv}")
    base = args.review_csv.parent
    original_points = load_original_points(source_rows, args.parquet)
    target_boxes = load_target_boxes(source_rows, args.tracks)
    drafts, image_sizes = _load_existing(args.output)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    index = 0
    state: dict[str, str | None] = {
        "action": None,
        "message": "",
        "panel": "open",
    }

    while 0 <= index < len(source_rows):
        source = source_rows[index]
        sample_id = str(source.get("sample_id", "")).strip()
        evidence = _resolve_evidence(str(source.get("evidence_path", "")), base)
        frame = cv2.imread(str(evidence))
        if frame is None:
            print(f"[ERREUR] image illisible : {evidence}")
            return 1
        height, width = frame.shape[:2]
        image_sizes[sample_id] = (width, height)
        draft = drafts.setdefault(sample_id, FootPointDraft())
        original = original_points.get(sample_id)
        original_point = (
            (original["x"], original["y"]) if original is not None else None
        )
        target_box = target_boxes.get(sample_id)

        display_width = int(round(width * args.scale))
        display_height = int(round(height * args.scale))

        cv2.setMouseCallback(
            WINDOW_NAME,
            _make_mouse_callback(
                draft=draft,
                width=width,
                height=height,
                display_width=display_width,
                scale=args.scale,
                state=state,
                target_box=target_box,
            ),
        )

        while True:
            annotated = draw_foot_point(
                frame,
                draft,
                original_point=original_point,
                target_box=target_box,
            )
            image = cv2.resize(
                annotated,
                (display_width, display_height),
                interpolation=cv2.INTER_LINEAR,
            )
            panel_open = state.get("panel") != "closed"
            canvas_width = display_width + (PANEL_WIDTH if panel_open else TAB_WIDTH)
            canvas = np.full(
                (display_height, canvas_width, 3),
                PANEL_BG,
                dtype=np.uint8,
            )
            canvas[:, :display_width] = image
            if panel_open:
                _draw_panel(
                    canvas,
                    index=index,
                    total=len(source_rows),
                    source=source,
                    draft=draft,
                    message=str(state["message"] or ""),
                )
            else:
                _draw_tab(canvas)
            cv2.imshow(WINDOW_NAME, canvas)
            key = cv2.waitKey(20) & 0xFF
            action = state["action"]
            state["action"] = None

            if key in (13, 10, ord("s"), ord("S")):
                action = "save"
            elif key in (ord("r"), ord("R")):
                action = "clear"
            elif key in (ord("x"), ord("X")):
                action = "not_visible"
            elif key in (ord("p"), ord("P")):
                action = "prev"
            elif key in (ord("h"), ord("H")):
                action = "toggle_panel"
            elif key in (27, ord("q"), ord("Q")):
                action = "quit"

            if action == "toggle_panel":
                state["panel"] = "closed" if state.get("panel") != "closed" else "open"
                state["message"] = ""
                continue
            if action == "clear":
                draft.clear()
                state["message"] = ""
                continue
            if action == "not_visible":
                draft.mark_not_visible()
                _save(
                    args.output,
                    source_rows,
                    drafts,
                    image_sizes,
                    reviewer=args.reviewer,
                    review_date=args.review_date,
                )
                index += 1
                state["message"] = ""
                break
            if action == "prev":
                _save(
                    args.output,
                    source_rows,
                    drafts,
                    image_sizes,
                    reviewer=args.reviewer,
                    review_date=args.review_date,
                )
                index = max(0, index - 1)
                state["message"] = ""
                break
            if action == "quit":
                _save(
                    args.output,
                    source_rows,
                    drafts,
                    image_sizes,
                    reviewer=args.reviewer,
                    review_date=args.review_date,
                )
                cv2.destroyAllWindows()
                _print_summary(source_rows, drafts, args.output)
                return 0
            if action == "save":
                if not draft.has_point:
                    state["message"] = "Clique d'abord le pied, ou marque non visible."
                    continue
                if target_box is not None and not foot_click_is_consistent(
                    float(draft.x), float(draft.y), target_box
                ):
                    state["message"] = (
                        "Clic hors de la personne cible : reclique son pied."
                    )
                    continue
                _save(
                    args.output,
                    source_rows,
                    drafts,
                    image_sizes,
                    reviewer=args.reviewer,
                    review_date=args.review_date,
                )
                index += 1
                state["message"] = ""
                break

    _save(
        args.output,
        source_rows,
        drafts,
        image_sizes,
        reviewer=args.reviewer,
        review_date=args.review_date,
    )
    cv2.destroyAllWindows()
    _print_summary(source_rows, drafts, args.output)
    return 0


def _print_summary(
    source_rows: list[dict[str, str]],
    drafts: dict[str, FootPointDraft],
    output_path: Path,
) -> None:
    yes = sum(
        1
        for row in source_rows
        if drafts.get(str(row.get("sample_id", "")).strip(), FootPointDraft()).has_point
    )
    no = sum(
        1
        for row in source_rows
        if not drafts.get(
            str(row.get("sample_id", "")).strip(), FootPointDraft()
        ).foot_visible
    )
    pending = len(source_rows) - yes - no
    print(f"[OK] Fiche ecrite : {output_path}")
    print(f"[INFO] pieds cliques : {yes} | non visibles : {no} | a completer : {pending}")
    print(
        "[INFO] Etape suivante : "
        "python scripts/recompute_shelf_foot_distances.py"
    )


if __name__ == "__main__":
    raise SystemExit(main())
