"""Tests de la couche de donnees du dashboard (sans executer Streamlit).

Le dashboard ne doit jamais inventer de chiffre : ces tests verifient que les
artefacts absents ou corrompus sont signales, que les filtres sont exacts et
que le repli M3 reutilise les fonctions du pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from shopsight.dashboard.data import (
    agreement_counts,
    available_runs,
    choices,
    column_policy_violations,
    default_index,
    display_zone_metrics,
    engagement_by_track,
    filter_m3,
    filter_metrics,
    heatmap_snapshot,
    load_run,
    m3_thresholds,
    normalize_m3,
    select_columns,
    tracks_in_zones,
    video_id,
    video_options,
    zone_names,
)
from shopsight.fusion import agreement, short_decision, weighted_decision
from shopsight.heatmap import HeatmapAccumulator


def _write_manifest(root: Path, payload: dict) -> None:
    (root / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")


def _engagement_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "track_id": [1, 2, 3, 4, 5],
            "layer": ["functional"] * 5,
            "zone_id": [0, 0, 0, 1, 1],
            "zone_name": ["entree", "entree", "entree", "caisse", "caisse"],
            "weighted_score": [0.9, 0.5, 0.1, 0.9, 0.2],
            "decision": ["engaged", "undecided", "not_engaged", "not_engaged", "undecided"],
            "belief_e": [0.8, 0.4, 0.1, 0.2, 0.3],
            "plausibility_e": [0.9, 0.5, 0.2, 0.3, 0.4],
            "uncertainty": [0.1, 0.2, 0.1, 0.1, 0.3],
            "conflict": [0.0, 0.1, 0.2, 0.3, 0.4],
        }
    )


def _zone_metrics() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "layer": ["functional", "functional", "commercial"],
            "zone_id": [0, 1, 3],
            "zone_name": ["entree", "caisse", "vitrine"],
            "category": ["entrance", "checkout", "product_area"],
            "n_tracks": [10, 8, 4],
        }
    )


def test_default_index_selects_requested_run() -> None:
    runs = ["runs/20261105T091145Z_974a7f", "runs/20261105T090422Z_171ff1"]
    assert default_index(runs, "runs/20261105T090422Z_171ff1") == 1


def test_default_index_falls_back_to_most_recent() -> None:
    runs = ["runs/recent", "runs/ancien"]
    assert default_index(runs, None) == 0
    assert default_index(runs, "runs/absent") == 0


def test_available_runs_ignores_directories_without_manifest(tmp_path) -> None:
    (tmp_path / "valide").mkdir()
    (tmp_path / "valide" / "manifest.json").write_text("{}", encoding="utf-8")
    (tmp_path / "incomplet").mkdir()
    (tmp_path / "fichier.txt").write_text("x", encoding="utf-8")

    assert available_runs(str(tmp_path)) == [str(tmp_path / "valide")]


def test_load_run_reports_missing_artifacts_without_raising(tmp_path) -> None:
    root = tmp_path / "run"
    root.mkdir()
    _write_manifest(root, {"run_id": "r1"})
    pd.DataFrame({"track_id": [1, 2], "x": [10.0, 20.0]}).to_parquet(
        root / "tracks.parquet", index=False
    )

    data = load_run(root)

    assert data.manifest == {"run_id": "r1"}
    assert data.has("tracks")
    assert not data.has("zone_metrics")
    assert "zone_metrics" in data.missing
    assert "links" not in data.missing  # artefact hors contrat du dashboard
    assert "manifest" not in data.missing


def test_load_run_isolates_corrupt_artifact(tmp_path) -> None:
    root = tmp_path / "run"
    root.mkdir()
    _write_manifest(root, {"run_id": "r1"})
    (root / "tracks.parquet").write_bytes(b"pas un parquet")

    data = load_run(root)

    assert not data.has("tracks")
    assert "tracks (illisible)" in data.missing
    assert data.table("tracks").empty


def test_load_run_without_manifest(tmp_path) -> None:
    data = load_run(tmp_path)
    assert data.manifest == {}
    assert "manifest" in data.missing


def test_video_id_is_stable_and_readable() -> None:
    manifest = {
        "video": {"path": "videos\\V01.mp4", "sha256": "2e2b3f67d1ac594d31a78fb775501212"},
    }
    assert video_id(manifest) == "V01.mp4 (2e2b3f67)"

    assert video_id({}) == "video_inconnue"
    assert video_id({"video": {"path": "clip.mp4"}}) == "clip.mp4"


def test_video_options_groups_runs_by_video(tmp_path) -> None:
    first = tmp_path / "a"
    second = tmp_path / "b"
    third = tmp_path / "c"
    for directory in (first, second, third):
        directory.mkdir()
    _write_manifest(first, {"video": {"path": "V01.mp4", "sha256": "aaaaaaaa1111"}})
    _write_manifest(second, {"video": {"path": "V01.mp4", "sha256": "aaaaaaaa1111"}})
    _write_manifest(third, {"video": {"path": "V02.mp4", "sha256": "bbbbbbbb2222"}})

    options = video_options([str(second), str(third), str(first)])

    assert list(options) == ["V01.mp4 (aaaaaaaa)", "V02.mp4 (bbbbbbbb)"]
    assert options["V01.mp4 (aaaaaaaa)"] == sorted([str(first), str(second)])
    assert options["V02.mp4 (bbbbbbbb)"] == [str(third)]


def test_m3_thresholds_priority_and_defaults() -> None:
    assert m3_thresholds({}) == (0.50, 0.10)
    assert m3_thresholds({"config": {"fusion": {"engaged_belief": 0.55, "decision_margin": 0.2}}}) == (
        0.55,
        0.2,
    )
    # Le bloc m3 reflete les valeurs appliquees : il prime sur la configuration.
    manifest = {
        "m3": {"engaged_belief": 0.60, "decision_margin": 0.15},
        "config": {"fusion": {"engaged_belief": 0.50, "decision_margin": 0.10}},
    }
    assert m3_thresholds(manifest) == (0.60, 0.15)


def test_choices_and_select_columns_ignore_absent_data() -> None:
    frame = pd.DataFrame({"zone_name": ["b", "a", "a"], "n_tracks": [1, 2, 3]})
    assert choices(frame, "zone_name") == ["a", "b"]
    assert choices(frame, "absente") == []
    assert choices(pd.DataFrame(), "zone_name") == []

    selected = select_columns(frame, ["n_tracks", "absente"])
    assert list(selected.columns) == ["n_tracks"]


def test_display_zone_metrics_renames_track_column() -> None:
    table = display_zone_metrics(_zone_metrics())

    assert "Tracks par zone" in table.columns
    assert "n_tracks" not in table.columns
    assert table["Tracks par zone"].tolist() == [10, 8, 4]


def test_tracks_in_zones_counts_distinct_tracks_across_layers() -> None:
    observations = pd.DataFrame(
        {
            "layer": ["functional", "functional", "commercial", "commercial"],
            "zone_id": [0, 0, 3, 3],
            "track_uid": [1, 1, 1, 2],
        }
    )

    assert tracks_in_zones(observations) == 2
    assert tracks_in_zones(observations[observations["layer"] == "functional"]) == 1


def test_tracks_in_zones_returns_none_without_exploitable_identifier() -> None:
    assert tracks_in_zones(pd.DataFrame()) is None
    assert tracks_in_zones(pd.DataFrame({"track_id": [1, 2]})) is None
    assert tracks_in_zones(pd.DataFrame({"track_uid": [None, None]})) is None


def test_filter_metrics_by_layer_category_and_zone() -> None:
    metrics = _zone_metrics()

    assert filter_metrics(metrics, layer="functional")["zone_name"].tolist() == [
        "entree",
        "caisse",
    ]
    assert filter_metrics(metrics, category="checkout")["zone_id"].tolist() == [1]
    assert filter_metrics(metrics, zone="vitrine")["zone_id"].tolist() == [3]
    assert filter_metrics(metrics, zone=3)["zone_name"].tolist() == ["vitrine"]
    assert filter_metrics(metrics, layer="commercial", category="entrance").empty
    assert zone_names(metrics, "functional") == ["caisse", "entree"]


def test_normalize_m3_prefers_canonical_observations() -> None:
    observations = pd.DataFrame(
        {"weighted_decision": ["E"], "decision": ["E"], "observation_id": ["obs-1"]}
    )
    frame, source = normalize_m3(observations, _engagement_frame())
    assert source == "observations"
    assert frame is not observations
    assert frame["observation_id"].tolist() == ["obs-1"]


def test_normalize_m3_falls_back_to_engagement_with_pipeline_rules() -> None:
    engagement = _engagement_frame()

    frame, source = normalize_m3(pd.DataFrame(), engagement)

    assert source == "engagement"
    assert list(frame["weighted_decision"]) == [
        short_decision(weighted_decision(score, 0.50, 0.10))
        for score in engagement["weighted_score"]
    ]
    assert list(frame["decision"]) == ["E", "undecided", "not_E", "not_E", "undecided"]
    expected_agreement = [
        agreement(weighted_decision(score, 0.50, 0.10), long)
        for score, long in zip(engagement["weighted_score"], engagement["decision"], strict=True)
    ]
    assert list(frame["agreement"]) == expected_agreement
    assert "track_uid" in frame.columns
    assert "dst_belief" in frame.columns


def test_normalize_m3_returns_absent_without_usable_tables() -> None:
    frame, source = normalize_m3(pd.DataFrame(), pd.DataFrame())
    assert frame.empty
    assert source == "absent"

    incomplete = pd.DataFrame({"track_id": [1]})
    frame, source = normalize_m3(pd.DataFrame(), incomplete)
    assert frame.empty
    assert source == "absent"


def test_filter_m3_attaches_category_and_applies_filters() -> None:
    frame, _ = normalize_m3(pd.DataFrame(), _engagement_frame())
    metrics = _zone_metrics()

    enriched = filter_m3(frame, metrics, layer="functional")
    assert "category" in enriched.columns
    assert set(enriched["category"]) == {"entrance", "checkout"}

    entrance = filter_m3(frame, metrics, category="entrance")
    assert entrance["zone_name"].tolist() == ["entree"] * 3

    checkout = filter_m3(frame, metrics, zone="caisse")
    assert checkout["zone_id"].tolist() == [1, 1]

    engaged = filter_m3(frame, metrics, decision="E")
    assert engaged["track_uid"].tolist() == [1]

    disagree = filter_m3(frame, metrics, agreement="disagree")
    assert disagree["track_uid"].tolist() == [4]
    assert filter_m3(pd.DataFrame(), metrics).empty


def test_filter_m3_refuses_category_without_mapping() -> None:
    frame, _ = normalize_m3(pd.DataFrame(), _engagement_frame())
    result = filter_m3(frame, pd.DataFrame(), category="entrance")
    assert result.empty


def test_agreement_counts_match_frame() -> None:
    frame, _ = normalize_m3(pd.DataFrame(), _engagement_frame())

    counts = agreement_counts(frame)

    assert counts["n"] == 5
    assert counts["dst_engaged"] == 1
    assert counts["dst_not_engaged"] == 2
    assert counts["dst_undecided"] == 2
    assert counts["weighted_engaged"] == 2
    assert counts["weighted_not_engaged"] == 2
    assert counts["weighted_undecided"] == 1
    assert counts["agree"] == 3
    assert counts["partial"] == 1
    assert counts["disagree"] == 1
    assert counts["agreement_rate"] == pytest.approx(0.6)
    assert counts["mean_uncertainty"] == pytest.approx(0.16)


def test_agreement_counts_empty_frame() -> None:
    counts = agreement_counts(pd.DataFrame())
    assert counts["n"] == 0
    assert counts["agreement_rate"] == 0.0
    assert counts["mean_uncertainty"] == 0.0


def test_engagement_by_track_aggregates_decided_observations() -> None:
    frame = pd.DataFrame(
        {
            "track_uid": [1, 1, 1, 2, 2, 3],
            "layer": ["functional", "functional", "commercial", "functional", "commercial", "functional"],
            "zone_name": ["entree", "caisse", "caisse", "entree", "caisse", "entree"],
            "decision": ["E", "not_E", "E", "not_E", "not_E", "undecided"],
            "dst_belief": [0.8, 0.2, 0.7, 0.1, 0.3, 0.4],
            "weighted_score": [0.9, 0.1, 0.6, 0.2, 0.4, 0.5],
            "dst_conflict": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            "dwell_s": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        }
    )

    per_track = engagement_by_track(frame)

    assert per_track["track_id"].tolist() == [1, 2, 3]
    first = per_track.iloc[0]
    assert first["n_observations"] == 3
    assert first["n_engaged"] == 2
    assert first["n_not_engaged"] == 1
    assert first["n_undecided"] == 0
    assert first["engagement_rate"] == pytest.approx(2 / 3)
    assert first["n_layers"] == 2
    assert first["n_zones"] == 2
    assert first["total_dwell_s"] == pytest.approx(12.0)
    assert first["mean_conflict"] == pytest.approx(0.1)

    # Le track sans observation decidee reste visible, a 0 %, sans invention.
    last = per_track.iloc[-1]
    assert last["track_id"] == 3
    assert last["n_undecided"] == 1
    assert last["engagement_rate"] == 0.0


def test_engagement_by_track_without_track_column_is_empty() -> None:
    assert engagement_by_track(pd.DataFrame()).empty
    assert engagement_by_track(pd.DataFrame({"decision": ["E"]})).empty
    assert engagement_by_track(pd.DataFrame({"track_uid": [1]})).empty


def test_heatmap_snapshot_reads_raw_matrix(tmp_path) -> None:
    accumulator = HeatmapAccumulator(width=20, height=10)
    accumulator.add(2, 3)
    accumulator.add(2, 3)
    accumulator.add(10, 5)
    accumulator.save(tmp_path)

    snapshot = heatmap_snapshot(tmp_path)

    assert snapshot is not None
    assert snapshot["width"] == 20
    assert snapshot["height"] == 10
    assert snapshot["n_points"] == 3
    assert snapshot["max_count"] == pytest.approx(2.0)
    assert snapshot["nonzero_cells"] == 2
    assert snapshot["raw"].shape == (10, 20)


def test_heatmap_snapshot_returns_none_when_missing_or_corrupt(tmp_path) -> None:
    assert heatmap_snapshot(tmp_path) is None

    (tmp_path / "heatmap.npz").write_bytes(b"corrompu")
    assert heatmap_snapshot(tmp_path) is None


def test_column_policy_detects_forbidden_columns() -> None:
    tables = {
        "tracks": pd.DataFrame({"track_id": [1], "x": [2.0]}),
        "observations": pd.DataFrame({"face_embedding": [0.1]}),
    }
    assert column_policy_violations(tables) == ["observations.face_embedding"]
    assert column_policy_violations({"tracks": pd.DataFrame({"x": [1]})}) == []


def _app_source() -> str:
    app = Path(__file__).resolve().parents[1] / "src" / "shopsight" / "dashboard" / "app.py"
    return app.read_text(encoding="utf-8")


def _function_source(source: str, name: str) -> str:
    start = source.index(f"def {name}(")
    end = source.find("\ndef ", start + 1)
    return source[start:] if end == -1 else source[start:end]


def test_importing_app_keeps_six_declared_views() -> None:
    source = _app_source()
    for label in (
        '"Synthèse"',
        '"Démonstration"',
        '"Zones"',
        '"Heatmap"',
        '"Trajectoires"',
        '"Preuves M3"',
    ):
        assert label in source
    for fragment in ("engagement observé", "Artefacts absents", "Aucun run"):
        assert fragment.lower() in source.lower()


def test_summary_groups_kpis_into_readable_sections() -> None:
    source = _function_source(_app_source(), "tab_summary")
    for heading in (
        "Volume et traitement",
        "Engagement et réconciliation",
    ):
        assert f'st.subheader("{heading}")' in source
    assert "st.columns(7)" not in source
    assert "st.columns(4)" in source
    assert "st.columns(3)" in source


def test_short_kpi_labels_keep_full_names_in_help() -> None:
    source = _function_source(_app_source(), "tab_summary")
    data_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "shopsight"
        / "dashboard"
        / "data.py"
    )
    data_source = data_path.read_text(encoding="utf-8")
    assert '"Tracks en zone (hist.)"' in source
    assert '"Tracks en zone"' in source
    assert "TRACKS_IN_ZONES_LABEL" in source
    assert "TRACKS_OBSERVED_IN_ZONE_LABEL" in source
    assert 'TRACKS_IN_ZONES_LABEL = "Tracks detected in the areas"' in data_source
    assert (
        'TRACKS_OBSERVED_IN_ZONE_LABEL = "Tracks observés dans au moins une zone"'
        in data_source
    )
    assert '"Engagement"' in source
    assert "toutes les observations du run sont comptées" in source


def test_dashboard_has_no_employee_rule() -> None:
    source = _app_source().lower()
    for fragment in ("employee", "employé", "employe", "personnel"):
        assert fragment not in source
    assert "zone_metrics" in source


def test_zones_reads_all_zone_metrics() -> None:
    source = _function_source(_app_source(), "tab_zones")
    assert 'data.table("zone_metrics")' in source
    assert "Indicateurs par zone" in source


def test_raw_dictionaries_are_not_rendered() -> None:
    source = _app_source()
    assert "st.write({" not in source
    assert "def _field_table(" in source


def test_header_keeps_only_missing_artifact_warning() -> None:
    source = _function_source(_app_source(), "render_header")
    assert "Artefacts absents" in source
    assert "Portee" not in source
    assert "same_clip" not in source
    assert "intention d'achat" not in source


def test_filters_are_grouped_in_each_view() -> None:
    source = _app_source()
    for name in ("tab_zones", "tab_trajectories", "tab_m3"):
        assert 'st.subheader("Filtres")' in _function_source(source, name)


def test_sidebar_links_static_showcase_as_out_of_product() -> None:
    source = _function_source(_app_source(), "sidebar")
    assert "Site vitrine (hors produit)" in source
    assert "http://127.0.0.1:8765/" in source
    assert "py -3 -m http.server 8765 --directory web" in source
    assert "aucune métrique nouvelle" in source.lower()


def test_showcase_documentation_keeps_e6_and_out_of_product_scope() -> None:
    root = Path(__file__).resolve().parents[1]
    readme = (root / "web" / "README.md").read_text(encoding="utf-8")
    assert "Vitrine institutionnelle" in readme
    assert "E6" in readme
    assert "0,915" in readme
    assert "0,911" in readme
    index = (root / "web" / "index.html").read_text(encoding="utf-8")
    assert "n'est pas une interface fonctionnelle" in index


def test_video_browse_stays_read_only() -> None:
    app_source = _app_source()
    source = _function_source(app_source, "sidebar")
    assert '"Parcourir une vidéo…"' in app_source
    assert "BROWSE_VIDEO_LABEL" in source
    assert "Chemin de la vidéo" in source
    assert ".mp4" in app_source and ".mkv" in app_source
    assert "_sha256_file" in app_source
    assert "sha256" in app_source
    assert "ne relance pas le pipeline" in source.lower()
    assert "pipeline.run(" not in app_source
    assert "st.video(" not in source


def test_tracking_demo_reads_overlay_and_states_same_clip_scope() -> None:
    app_source = _app_source()
    demo = _function_source(app_source, "tracking_demo")
    assert "Démonstration — tracking overlay" in demo
    assert "same_clip" in demo
    assert "performance produit" in demo
    assert "st.video(" in demo
    assert "Aucune vidéo de remplacement" in demo
    assert "browser_playable_overlay(" in demo
    assert "declared_shelf_segments(" in demo
    assert "d'étagère utilisés sont tracés" in demo
    assert "Segments d'étagère déclarés par ce run" in demo
    assert "format=_video_format(playable)" in demo
    assert "st.video(" not in _function_source(app_source, "sidebar")


def test_overlay_path_prefers_declared_then_falls_back(tmp_path: Path) -> None:
    from shopsight.dashboard.app import overlay_path

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    assert overlay_path(run_dir, {}) is None
    assert overlay_path(run_dir, {"artifacts": {"overlay": None}}) is None

    overlay = run_dir / "overlay.mp4"
    overlay.write_bytes(b"\x00")
    assert overlay_path(run_dir, {}) == overlay
    assert overlay_path(run_dir, {"artifacts": {"overlay": "overlay.mp4"}}) == overlay

    declared = run_dir / "custom.mp4"
    declared.write_bytes(b"\x00")
    assert overlay_path(run_dir, {"artifacts": {"overlay": "custom.mp4"}}) == declared

    overlay.write_bytes(b"")
    assert overlay_path(run_dir, {"artifacts": {"overlay": "absent.mp4"}}) is None
    declared.write_bytes(b"")
    assert overlay_path(run_dir, {"artifacts": {"overlay": "custom.mp4"}}) is None


def test_video_path_validation(tmp_path: Path) -> None:
    from shopsight.dashboard.app import _video_path_error

    assert _video_path_error("") is not None
    assert _video_path_error(str(tmp_path / "absent.mp4")) is not None
    wrong = tmp_path / "clip.txt"
    wrong.write_text("x", encoding="utf-8")
    assert _video_path_error(str(wrong)) is not None
    valid = tmp_path / "clip.mp4"
    valid.write_bytes(b"\x00")
    assert _video_path_error(str(valid)) is None


def test_video_sha256_is_streamed_and_tolerates_missing_file(tmp_path: Path) -> None:
    import hashlib

    from shopsight.dashboard.app import _sha256_file

    clip = tmp_path / "clip.mkv"
    clip.write_bytes(b"abc")
    assert _sha256_file(clip) == hashlib.sha256(b"abc").hexdigest()
    assert _sha256_file(tmp_path / "absent.mkv") is None


def _write_test_video(path: Path, codec: str, frames: int = 8) -> bool:
    """Écrit une petite vidéo synthétique ; ``False`` si le codec est absent."""
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*codec), 5.0, (64, 48)
    )
    if not writer.isOpened():
        writer.release()
        return False
    for index in range(frames):
        frame = np.full((48, 64, 3), (index * 25) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path.is_file() and path.stat().st_size > 0


def test_overlay_codec_detection(tmp_path: Path) -> None:
    from shopsight.dashboard.overlay import fourcc_name, is_browser_playable

    assert fourcc_name(tmp_path / "absent.mp4") is None

    legacy = tmp_path / "legacy.mp4"
    if not _write_test_video(legacy, "mp4v"):
        pytest.skip("codec mp4v indisponible sur cette machine")
    assert fourcc_name(legacy) is not None
    assert not is_browser_playable(legacy)

    compatible = tmp_path / "compatible.mp4"
    if not _write_test_video(compatible, "avc1"):
        pytest.skip("codec avc1 indisponible sur cette machine")
    assert fourcc_name(compatible) is not None
    assert is_browser_playable(compatible)


def test_browser_playable_overlay_converts_legacy_codec(tmp_path: Path) -> None:
    from shopsight.dashboard.overlay import (
        _mp4_needs_faststart,
        browser_playable_overlay,
        is_browser_playable,
    )

    source = tmp_path / "overlay.mp4"
    if not _write_test_video(source, "mp4v"):
        pytest.skip("codec mp4v indisponible sur cette machine")
    cache = tmp_path / "cache"

    playable = browser_playable_overlay(source, cache_dir=cache)
    if playable == source:
        pytest.skip("aucun encodeur navigateur disponible sur cette machine")
    assert playable.is_file() and playable.stat().st_size > 0
    assert is_browser_playable(playable)
    assert not _mp4_needs_faststart(playable)

    # Une deuxième lecture réutilise la copie en cache, sans réencoder.
    assert browser_playable_overlay(source, cache_dir=cache) == playable


def test_browser_playable_overlay_prefers_ffmpeg_h264_mp4(tmp_path: Path) -> None:
    from shopsight.dashboard.overlay import (
        _ffmpeg_backend,
        _mp4_needs_faststart,
        browser_playable_overlay,
        fourcc_name,
        is_browser_playable,
    )

    if _ffmpeg_backend() is None:
        pytest.skip("FFmpeg avec encodeur H.264 indisponible")
    source = tmp_path / "overlay.mp4"
    if not _write_test_video(source, "mp4v"):
        pytest.skip("codec mp4v indisponible sur cette machine")

    playable = browser_playable_overlay(source, cache_dir=tmp_path / "cache")
    assert playable != source
    assert playable.name.endswith("-h264.mp4")
    assert is_browser_playable(playable)
    assert (fourcc_name(playable) or "").lower() in {"h264", "avc1", "avc3"}
    assert not _mp4_needs_faststart(playable)


def test_browser_playable_overlay_remuxes_compatible_source(tmp_path: Path) -> None:
    import hashlib

    from shopsight.dashboard.overlay import (
        _mp4_needs_faststart,
        browser_playable_overlay,
        is_browser_playable,
    )

    source = tmp_path / "overlay.mp4"
    if not _write_test_video(source, "avc1"):
        pytest.skip("codec avc1 indisponible sur cette machine")
    before = hashlib.sha256(source.read_bytes()).hexdigest()

    playable = browser_playable_overlay(source, cache_dir=tmp_path / "cache")
    assert is_browser_playable(playable)
    assert not _mp4_needs_faststart(playable)
    # La source du run n'est jamais modifiée.
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    # Aucun réencodage : le remux conserve la taille exacte du fichier.
    assert playable.stat().st_size == source.stat().st_size
    # Une deuxième lecture réutilise la copie en cache.
    assert browser_playable_overlay(source, cache_dir=tmp_path / "cache") == playable


def test_faststart_remux_preserves_playback(tmp_path: Path) -> None:
    import cv2

    from shopsight.dashboard.overlay import (
        _faststart_mp4,
        _mp4_layout,
        _mp4_needs_faststart,
    )

    source = tmp_path / "source.mp4"
    if not _write_test_video(source, "mp4v", frames=12):
        pytest.skip("codec mp4v indisponible sur cette machine")
    if not _mp4_needs_faststart(source):
        pytest.skip("l'encodeur écrit déjà un MP4 faststart")

    target = tmp_path / "faststart.mp4"
    assert _faststart_mp4(source, target)
    order = [box[0] for box in _mp4_layout(target)]
    assert order.index(b"moov") < order.index(b"mdat")
    assert target.stat().st_size == source.stat().st_size

    def decoded_frames(path: Path) -> list[int]:
        capture = cv2.VideoCapture(str(path))
        assert capture.isOpened()
        values: list[int] = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            values.append(int(frame[0, 0, 0]))
        capture.release()
        return values

    # Les offsets corrigés pointent vers exactement les mêmes images.
    assert decoded_frames(target) == decoded_frames(source)


def test_browser_playable_overlay_draws_declared_shelf_segments(tmp_path: Path) -> None:
    import cv2

    from shopsight.dashboard.overlay import (
        _mp4_needs_faststart,
        browser_playable_overlay,
    )

    source = tmp_path / "overlay.mp4"
    if not _write_test_video(source, "mp4v"):
        pytest.skip("codec mp4v indisponible sur cette machine")
    cache = tmp_path / "cache"
    plain = browser_playable_overlay(source, cache_dir=cache)
    if plain == source:
        pytest.skip("aucun encodeur navigateur disponible sur cette machine")

    segments = [
        {"segment_id": "Reyon_A", "x1": 0.1, "y1": 0.5, "x2": 0.9, "y2": 0.5}
    ]
    annotated = browser_playable_overlay(source, cache_dir=cache, segments=segments)
    assert annotated != plain
    assert annotated.is_file() and annotated.stat().st_size > 0
    assert not _mp4_needs_faststart(annotated)

    capture = cv2.VideoCapture(str(annotated))
    ok, frame = capture.read()
    capture.release()
    assert ok and frame is not None
    # Le trait vert attendu traverse la frame à mi-hauteur.
    row = frame[int(round(0.5 * frame.shape[0])), 6:58]
    green = (row[:, 1] > 150) & (row[:, 0] < 100) & (row[:, 2] < 100)
    assert int(green.sum()) >= 10


def test_declared_shelf_segments_keep_only_publishable_geometry() -> None:
    from shopsight.dashboard.app import declared_shelf_segments

    assert declared_shelf_segments({}) == []
    assert declared_shelf_segments({"shelf_line_distance": {"segments": None}}) == []

    manifest = {
        "shelf_line_distance": {
            "segments": [
                {
                    "segment_id": "Reyon_B",
                    "geometry_valid": True,
                    "visual_confirmed": True,
                    "coordinates": {"x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4},
                },
                {
                    "segment_id": "Reyon_X",
                    "geometry_valid": True,
                    "visual_confirmed": False,
                    "coordinates": {"x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.4},
                },
                {
                    "segment_id": "Reyon_Y",
                    "geometry_valid": True,
                    "visual_confirmed": True,
                    "coordinates": {"x1": 0.1, "y1": 0.2, "x2": None, "y2": 0.4},
                },
                {
                    "segment_id": "Reyon_A",
                    "geometry_valid": True,
                    "visual_confirmed": True,
                    "x1": 0.5,
                    "y1": 0.5,
                    "x2": 0.9,
                    "y2": 0.5,
                },
            ]
        }
    }
    segments = declared_shelf_segments(manifest)
    assert [segment["segment_id"] for segment in segments] == ["Reyon_A", "Reyon_B"]
    assert segments[1] == {
        "segment_id": "Reyon_B",
        "x1": 0.1,
        "y1": 0.2,
        "x2": 0.3,
        "y2": 0.4,
    }


def test_heatmap_save_leaves_video_untouched(tmp_path) -> None:
    accumulator = HeatmapAccumulator(width=4, height=3)
    accumulator.add(0, 0)
    paths = accumulator.save(tmp_path)
    assert Path(paths["raw"]).is_file()
    assert Path(paths["render"]).is_file()
    saved = np.load(paths["raw"])
    assert int(saved["n_points"]) == 1


def test_tracking_frames_are_sorted_and_tolerant() -> None:
    from shopsight.dashboard.data import tracking_frames

    frames = pd.DataFrame({"frame_idx": [3, 1, 1, None, "x"]})
    assert tracking_frames(frames) == [1, 3]
    assert tracking_frames(pd.DataFrame({"other": [1]})) == []
    assert tracking_frames(pd.DataFrame()) == []


def test_tracking_boxes_keep_only_valid_boxes() -> None:
    from shopsight.dashboard.data import tracking_boxes

    tracks = pd.DataFrame(
        {
            "frame_idx": [5, 5, 5, 6],
            "track_id": [7, 8, 9, 10],
            "x1": [10, 40, 50, 1],
            "y1": [20, 20, 20, 1],
            "x2": [30, 20, 70, 2],
            "y2": [50, 50, 50, 2],
            "conf": [0.9, 0.8, 0.7, 0.6],
        }
    )
    boxes = tracking_boxes(tracks, 5)
    assert [box["track_id"] for box in boxes] == [7, 9]
    assert boxes[0]["conf"] == pytest.approx(0.9)
    assert all("is_employee" not in box for box in boxes)
    assert tracking_boxes(tracks, 99) == []
    assert tracking_boxes(pd.DataFrame(), 5) == []


def test_tracking_boxes_refuse_forbidden_columns() -> None:
    from shopsight.dashboard.data import tracking_boxes

    tracks = pd.DataFrame(
        {
            "frame_idx": [5],
            "track_id": [7],
            "x1": [10],
            "y1": [20],
            "x2": [30],
            "y2": [50],
            "face_crop": [1],
        }
    )
    assert tracking_boxes(tracks, 5) == []


def test_tracking_zones_read_declared_config(tmp_path) -> None:
    from shopsight.dashboard.data import tracking_zones

    root = tmp_path / "run"
    root.mkdir()
    payload = {
        "zones": [
            {
                "layer": "functional",
                "zone_id": 0,
                "name": "caisse",
                "polygon": [[1, 2], [3, 4], [5, 6]],
            },
            {
                "layer": "commercial",
                "zone_id": 0,
                "name": "point_de_vente",
                "polygon": [[1, 2], [3, 4], [5, 6]],
            },
        ]
    }
    config = tmp_path / "zones.json"
    config.write_text(json.dumps(payload), encoding="utf-8")

    absolute = tracking_zones({"zones": {"path": str(config)}}, root, "functional")
    assert len(absolute) == 1
    assert absolute[0]["name"] == "caisse"
    assert absolute[0]["polygon"] == [(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)]
    assert len(tracking_zones({"zones": {"path": "zones.json"}}, root, "commercial")) == 1
    assert tracking_zones({}, root, "functional") == []
    assert tracking_zones({"zones": {"path": str(tmp_path / "absent.json")}}, root, "functional") == []


def test_tracking_figure_is_vector_only() -> None:
    from shopsight.dashboard.app import tracking_figure

    boxes = [
        {"track_id": 7, "x1": 10, "y1": 20, "x2": 30, "y2": 50, "conf": 0.9},
        {"track_id": 9, "x1": 50, "y1": 20, "x2": 70, "y2": 50, "conf": 0.7},
    ]
    zones = [{"name": "caisse", "zone_id": 0, "polygon": [(1, 2), (3, 4), (5, 6)]}]

    figure = tracking_figure(boxes, zones, width=100, height=80)

    assert not figure.data
    assert not figure.layout.images
    assert len(figure.layout.shapes) == 3
    assert {shape.type for shape in figure.layout.shapes} == {"rect", "path"}
    assert any("#7" in annotation.text for annotation in figure.layout.annotations)
    assert list(figure.layout.xaxis.range) == [0, 100]
    assert list(figure.layout.yaxis.range) == [80, 0]


def test_trajectories_view_stays_vector_and_read_only() -> None:
    source = _function_source(_app_source(), "tab_trajectories")
    for fragment in (
        "Vue schématique d'une frame",
        "tracking_frames",
        "tracking_boxes",
        "tracking_zones",
        "tracking_figure",
        "aucune frame vidéo",
    ):
        assert fragment in source
    for forbidden in ("st.video(", "VideoCapture", "overlay.mp4", "cv2.", "st.image("):
        assert forbidden not in source
