# Chapter 4 — Data and Experimental Protocol

## 4.1 Introduction

Chapter 3 presented the theoretical foundations of detection, tracking and evaluation, and Chapter 2 described the architecture of the system. This chapter documents the data used in the experiments, the software and hardware environment, the parameters of each module, and the evaluation protocol applied in Chapter 5. The detector is used with weights obtained before this work; the remaining modules are deterministic or rule-based. The work is therefore an inference-and-evaluation protocol, not a training campaign. The usual training items (augmentation and train/validation/test partitioning) are discussed in that scope, and any quantity that cannot be measured from the repository is marked `PENDING`.

**Note.** All reported values come from versioned project facts (configuration files, manifests and evaluation scripts). Runs are stored outside Git under `runs/`; no run image is reproduced here because no figure is versioned. The tables carry the measured values.

## 4.2 Dataset

### 4.2.1 Video sequence

The experiments use one CCTV sequence of a retail space, `HD_CCTV.mp4` (also called V01). The file comes from the legacy prototype (`legacy/cctv_heatmap/HD_CCTV.mp4`) and is not versioned in Git because large binaries are excluded. The repository records the provenance of the annotated dataset — Roboflow workspace `naciras-workspace/retail`, version 1, licence CC BY 4.0, exported on 2026-05-12 — but no separate licence file for the video itself; reuse of the sequence therefore requires checking the source terms. Table 4.1 gives the measured properties.

**Table 4.1: Properties of the evaluation video.**

| Property | Value |
|---|---|
| Resolution | 634 × 360 px |
| Frame rate | 13.09 frames per second (probe: 13.093) |
| Number of frames | 1 283 |
| Duration | about 98 s (97.99 s) |
| Camera | fixed CCTV view |
| File | `legacy/cctv_heatmap/HD_CCTV.mp4`, 8 854 990 bytes (8.4 MiB), H.264 |
| SHA-256 | `2e2b3f67d1ac594d31a78fb775501212079057b4cd178493f4e7ff2ef2a2cfc6` |

The low resolution and frame rate are typical of real surveillance streams. They also make the task harder: persons occupy few pixels, and motion between two consecutive frames is larger than at 25 fps. For the same reason, the legacy `track_buffer = 90`, described as “3 s at 30 fps”, corresponded to 6.9 s at 13.09 fps; the delivered configuration uses 26 frames, about 1.99 s.

### 4.2.2 Zone annotation

The store view is represented by two independent layers of three polygons each. The polygons were drawn manually on the first frame with the legacy annotation tool, migrated to the version-2 schema, and stored in `config/zones.json`. The functional layer contains `caisse` (checkout), `centre` (central aisle) and `entree` (entrance). The commercial layer contains `point_de_vente`, `zone_produits` and `sas_entree`, with the same geometry mapped to commercial categories. There are therefore six zones in total, not three: the two layers are resolved independently and may assign different commercial and functional labels to the same tracking point.

Each zone is a polygon in image coordinates, as defined in Section 2.3. The earlier `employee_zone` rule on `caisse` was removed (decision D-40); no track is now classified as personnel or excluded from the indicators, and all tracks are counted. This is a deliberate change from the exploratory design, where a single confirmed observation in the checkout zone could remove a whole track.

No reference line is stored in `zones.json`. A separate optional geometry, `config/shelf_segments_reel.json`, contains five shelf segments whose coordinates were validated geometrically and confirmed visually. It supports a pixel-distance diagnostic between the foot point and the nearest shelf segment; it is not a zone reference line and is not injected into the engagement model. In M3, proximity is computed from the distance between the foot point and the zone centroid, normalised by the zone radius, where the radius is that of the disc with the same area as the polygon.

### 4.2.3 Ground truth

The video has no public ground truth with stable person identities. The V01 annotations available in the project are detection boxes only: 99 annotated images, 1 330 boxes, about one image per second, with no tracking identity. As a result:

- the true number of distinct persons in the whole clip, `Ntrue`, is not available (`PENDING`);
- no MOT-format segment with bounding boxes and identities exists, so ID switches, fragmentation, MOTA, MOTP, IDF1 and HOTA cannot be computed for the store clip; these quantities remain `PENDING`;
- E1, the planned control on 40 randomly sampled frames (fixed seed, Wilson confidence interval, manual person count versus detections), was not executed because no human count was provided; it remains `PENDING`;
- no annotator and no second annotator are reported, because no manual MOT file or 40-frame ground-truth file was produced. The protocol expected by the project is an MOTChallenge `gt.txt` with one stable identity per person, 1-based frames, at least 5 continuous minutes and at least two simultaneous persons (D-20);
- the MS4 control is also `PENDING`: the 5-minute manual zone-entry count. `scripts/audit_spatial.py` is ready to compare a CSV (`layer,zone_id,entries`) with a 5 % tolerance, but no human count has been supplied.

A separate public MOT17 benchmark is used only as an external tracking sanity check, not as store ground truth; it is reported in Section 5.2 with its own scope.

## 4.3 Preprocessing and Augmentation

**Preprocessing.** Frames are read one by one with OpenCV. For detection, Ultralytics resizes each frame to `imgsz = 640` and applies its internal normalisation. Only COCO class 0 (person) is kept, with confidence threshold 0.35 and NMS IoU threshold 0.45. The production weights are `models/best.pt`, a fine-tuned YOLO11n of about 2.6 M parameters and 5.48 MB, with SHA-256 `a097ec742a5babc58e0edc525f75dc62ec0b84dade77616a212adf8a0047d98b`; `models/yolo11n.pt` (COCO) is the documented fallback.

Tracklet appearance is described by a deterministic HSV histogram computed on three horizontal bands of the crop (head, torso, legs), with 12 × 8 × 4 bins per band (1 152 dimensions), L2-normalised. Crops narrower than 32 px or with confidence below 0.5 are rejected. Crops are not stored; only the per-track mean descriptor is written to `reid.parquet`.

**Augmentation.** No augmentation is applied at inference, and no training or fine-tuning is performed in this work. The provided weights were obtained earlier on Colab. The Roboflow v1 preprocessing used auto-orientation and a 640 × 640 “Fit (black edges)” resize. Training augmentations reported in the source export were: horizontal flip (50 %), rotation (±10°), brightness (±15 %), Gaussian blur (0–1.7 px) and salt-and-pepper noise (0.1 %). These augmentations belong to the history of the weights, not to an evaluated pipeline stage. The original notebook used dataset v2 while only v1 is archived, so its metrics are not reproducible from the delivered archive and are kept as “same clip, in distribution”.

## 4.4 Data Partitioning

The delivered system is not trained in this work, so there is no train/validation/test split for the complete pipeline. The full 1 283-frame sequence is used as the test set. Thresholds were set empirically on this same sequence, which creates an optimistic bias; Section 5.7 returns to this point. The run manifest therefore carries `evaluation_scope = "same_clip"` (D-11), and no generalisation of the full pipeline is claimed.

A separate video-level split exists only for detector benchmarking (D-16): training uses the beginning of V01 plus V02, and testing uses the whole of V03 (197 images, including 64 explicit negatives). The 99-image V01 annotated subset is reported as a same-clip reference, not as a generalisation test. With `models/best.pt` unchanged, this gives mAP50 0.912 and mAP50-95 0.558 on V03. V01 and V03 mAP values are not directly comparable because V01 is denser and has smaller boxes (median area 1.28 % versus 9.7 % on V03). This split measures the detector only and was not used to tune tracking, spatial logic or M3. A stricter pipeline protocol — tuning on one part of a video or one store and evaluating on another — was not performed.

## 4.5 Hardware and Software Configuration

The system is written in Python and uses Ultralytics (YOLO11 and the integrated ByteTrack tracker), OpenCV, NumPy, SciPy (Gaussian filtering and Hungarian assignment), pandas and matplotlib. The dashboard uses Streamlit. Table 4.2 summarises the execution environment documented in the project record.

**Table 4.2: Hardware and software configuration.**

| Component | Configuration |
|---|---|
| Operating system | Windows 10 Pro 22H2, build 19045 |
| CPU | Intel Core i7-7500U, 2 cores / 4 threads |
| RAM | 16 GB (15.88 GB reported) |
| GPU | Intel HD Graphics 620, 1 GB shared, no CUDA |
| Python | 3.13.18 |
| PyTorch | 2.15.0, CPU wheel |
| torchvision | 0.29.2 |
| Ultralytics | 8.4.202 |
| OpenCV | 4.12.0.88 |
| NumPy | 2.2.6 |
| pandas | 3.1.0 |
| SciPy | 1.18.1 |
| Streamlit | 1.66.1 |
| Device | `cpu` (default in `DetectorConfig`) |

Versions are locked in `requirements.lock.txt` and `conda-explicit.txt`. Inference is offline and batch-based: the reference run processes 98 s of video in 280.15 s (0.35× real time). A later regenerated run, on the same machine and with the same 1 283 frames, processes the clip in 166.65 s (7.70 fps, 0.59× real time); it also performs the Re-ID/linking stage. The difference in wall time therefore reflects machine load and run conditions (warm caches, background processes), not a change of protocol. No real-time claim is made. A separate streaming prototype exists, but it is outside the evaluated batch protocol and produces no canonical artefact used in this chapter.

## 4.6 Parameters

**Table 4.3: Main parameters of the implementation (`config.py`, `config/bytetrack.yaml`, M3 and linkage settings).**

| Module | Parameter | Value |
|---|---|---|
| Detection (`models/best.pt`, YOLO11n) | confidence threshold | 0.35 |
| Detection | NMS IoU threshold | 0.45 |
| Detection | input size | 640 |
| Detection | class kept | person (COCO class 0) |
| Detection | maximum detections | 100 |
| Detection | device | `cpu` |
| Tracking (ByteTrack) | high / low score threshold | 0.35 / 0.10 |
| Tracking | new-track threshold | 0.45 |
| Tracking | track buffer | 26 frames (1.99 s at 13.09 fps) |
| Tracking | IoU matching threshold | 0.80 |
| Tracking | fuse score | true |
| Tracking | tracker config SHA-256 | `f1b0c21c98e9f6071859111671d2f4792ebf351eb075e36049e831de7e857197` |
| Appearance (Re-ID) | descriptor | HSV histogram, 3 bands × 12 × 8 × 4 = 1 152 dims, L2-normalised |
| Appearance (Re-ID) | crop gates | width ≥ 32 px, confidence ≥ 0.5 |
| Post-hoc linking | gap window | 0.5 s to 600 s |
| Post-hoc linking | maximum normalised distance | 0.5 of image diagonal |
| Post-hoc linking | cosine similarity threshold | 0.75 |
| Post-hoc linking | score weights (similarity / time / distance) | 0.70 / 0.20 / 0.10 |
| Post-hoc linking | time constant | 60 s |
| Post-hoc linking | selection | greedy, one successor/predecessor max, no cycle, no overlap |
| Zone assignment | geometric / entry / exit hysteresis | 6 px / 3 frames / 3 frames |
| Zone assignment | minimum absence for a revisit | 3.0 s |
| Heatmap | Gaussian σ | 25 px |
| Heatmap | overlay opacity | 0.55 |
| Heatmap | temporal decay | not implemented; raw counts are accumulated |
| Heatmap | coverage mask | optional manual polygon; disabled in the evaluated runs |
| Shelf distance | point / segments | `bottom_center` / 5 validated segments |
| Shelf distance | normalisation / unit | image diagonal / pixels; no metric calibration |
| Shelf distance | use | diagnostic only; not injected into M3 |
| Metric calibration | pixels per metre | `None` by default; distances remain in pixels unless `--ppm` is supplied |
| Engagement M3 | evidence weights T / D / V | 0.50 / 0.30 / 0.20 |
| Engagement M3 | reliabilities rT / rD / rV | 0.85 / 0.75 / 0.70 |
| Engagement M3 | dwell saturation τ | 10 s |
| Engagement M3 | reach coefficient k | 1.5 |
| Engagement M3 | engaged belief / margin | 0.50 / 0.10 |
| Engagement M3 | indeterminacy guard `u_max` | 0.50 |

Some parameters from the early draft are intentionally absent. The legacy `I` source (product interaction) was removed because no data observes it. The delivered product does not use a default 100 px/m calibration (that value belongs to a rejected external archive, D-29). M3 also has no 5 m proximity range, no stop-speed rule and no minimum-duration rule.

The implemented M3 uses three evidences only. The dwell evidence is `v_T = t / (t + τ)`, where `t` is the time spent in the zone and `τ = 10 s` is the half-saturation point; this value is close to the 75th percentile of observed dwell times (11.4 s) and places the neutral point between a passage (median 3.9 s) and a stop. The distance evidence is `v_D = exp(-k · d_norm)`, where `d_norm` is the distance to the zone centroid divided by the zone radius and `k = 1.5`. The revisit evidence is `v_V = 1 − exp(−revisits)`. `V` is unilateral: a revisit supports engagement, but the absence of a revisit does not prove non-engagement, so a zero-revisit observation receives an empty mass rather than a mass for `N`. The weighted score is the normalised sum `0.50 v_T + 0.30 v_D + 0.20 v_V`. Dempster–Shafer fusion uses masses `m(E) = r v`, `m(N) = r (1 − v)` and `m(Θ) = 1 − r`, with the reliabilities above. The decision is tri-state: `engaged` if `Bel(E) ≥ 0.50` and `Bel(E) − Bel(N) ≥ 0.10`; `not_engaged` if the symmetric condition holds; otherwise `undecided`. The `u_max = 0.50` guard turns any decision into `undecided` when ignorance exceeds that threshold. The output is therefore not a `HIGH` / `MEDIUM` / `LOW` ordinal scale, and it does not measure purchase intention.

**Reproducibility.** With the same video and parameters, the delivered modules are deterministic. Temporal quantities use the frame index and the effective frame rate, with no wall-clock dependency. Two identical reference runs produced nine identical artefacts (E3), and later run pairs kept the counters identical with 0.0 % maximum deviation. No random seed is involved because no training is performed in this work; determinism is not the same as correctness.

## 4.7 Evaluation Protocol

**Metrics.** Following Chapter 1, evaluation focuses on identity continuity and on the reliability of behavioural indicators:

- **Customer count error:** `CCE = |Nest − Ntrue| / Ntrue`, where `Nest` is the number of unique identities produced by the system. Since `Ntrue` is unavailable, CCE is `PENDING`. The product reports 97 tracklets and 82 reconstructed visits, which are not counts of unique persons.
- **Identity switches (IDS) and fragmentation:** to be counted on an annotated segment. No such segment exists for the store clip; `PENDING`.
- **MOTA, MOTP, IDF1 and HOTA:** CLEAR-MOT and IDF1 are implemented in `src/shopsight/tracking_metrics.py`; HOTA, MOTA and IDF1 are also available through the optional TrackEval 1.3.0 backend (`src/shopsight/mot_eval.py`). `scripts/evaluate_tracking.py` evaluates a run against an MOTChallenge `gt.txt`. Without store ground truth, the tool writes `metrics = null`, `status = PENDING` and exit code 2. The MS3 gate is IDF1 ≥ 0.65, MOTA ≥ 0.60 and IDSW ≤ 15 % of GT identities.
- **Dwell-time error per customer:** mean absolute difference between estimated and true time in the field of view. This requires per-customer ground truth; `PENDING`. Internal consistency is checked instead (E2: 17/17 checks, aggregate dwell deviation at most 1.14 × 10⁻¹³ s in the regenerated run).
- **Processing speed:** frames per second for the whole pipeline and by stage. Measured on the reference run: 4.58 fps overall (263.9 s detection/tracking, 2.0 s spatial, 0.14 s fusion). The regenerated run reaches 7.70 fps.

**Experiments E1–E6.** E1 (manual 40-frame count) is defined but not executed. E2 (internal coherence) passes 17/17. E3 (reproducibility) gives 9/9 identical artefacts on the reference pair; the later run pair keeps all 16 common artefacts identical and adds one new artefact (`shelf_distance.parquet`) by construction. E4 (CPU cost) is measured as above. E5 (M3 ablation) is executed and reported in Section 5.3. E6 is a detector-only cross-video benchmark, separate from the full pipeline.

**Configurations compared.** The A–D tracking ablation from the early draft is a planned protocol, not a completed identity study. A is detection + ByteTrack only (97 tracks, 14 586 observations). B adds HSV descriptors (77 tracks with a descriptor). C (post-hoc linking alone) is not runnable because the linker consumes descriptors. D is the complete system (97 tracklets, 77 descriptors, 15 accepted links, 82 reconstructed visits). A and B are component counts observed within D, not separate end-to-end runs. Identity metrics for A–D remain `PENDING` for the store clip. The executed ablation is E5, which compares the weighted score, DST and a conservative consensus on the same 220 reference observations.

## 4.8 Conclusion

This chapter described the evaluation video, the two-layer zone annotation, the available and missing ground truth, the module parameters and the evaluation protocol. The main constraint is a single short sequence without MOT identities or engagement labels, and with a detector trained on frames from the same clip. Chapter 5 reports the measured results, keeps unmeasurable quantities as `PENDING`, and discusses the limits of this protocol.

---

# Chapter 5 — Results and Analysis

**Note.** Unless stated otherwise, values below come from the reference run `20261105T090422Z_171ff1`, the run tied to E1–E5. Where the delivered Re-ID/linking or shelf geometry changes a counter, the regenerated run `20261206T121243Z_c262d4` is cited explicitly. The two runs are never pooled. Quantities that require unavailable ground truth are marked `PENDING`. The scope remains `evaluation_scope = "same_clip"`.

## 5.1 Results by Module

### 5.1.1 Detection

**Table 5.1: Person detection on the annotated benchmarks and in the full pipeline.**

| Metric | V01, same clip (99 images, 1 330 boxes) | V03, cross-video (197 images, 163 boxes + 64 negatives) | Pipeline on full V01 |
|---|---:|---:|---:|
| Precision | 0.858 | 0.992 | not computed for the whole clip |
| Recall | 0.819 | 0.812 | not computed for the whole clip |
| mAP50 | 0.846 | 0.912 | not computed for the whole clip |
| mAP50-95 | 0.464 | 0.558 | not computed for the whole clip |
| Annotated boxes per image | 13.4 | 0.83 (1.23 over the 133 images with persons) | — |
| Detections per processed frame (pipeline) | — | — | 11.37 (14 586 observations / 1 283 frames) |
| Processing speed | 113 ms per image (99-image benchmark) | 104 ms per image (144-image benchmark) | 0.35× real time overall |

The older 144-image V03 benchmark gave P 0.986, R 0.805, mAP50 0.915 and mAP50-95 0.558. The 197-image split, which adds 64 negatives, gives the values shown in Table 5.1. V01 and V03 mAP values are not directly comparable because V01 is denser and has smaller boxes (median area 1.28 % versus 9.7 % on V03). The V03 result measures the detector only, not tracking or M3.

### 5.1.2 Tracking and re-identification

**Table 5.2: Contribution of each module on the same video and with the same parameters.** Identity metrics are `PENDING` because no store MOT ground truth exists. A and B are component counts observed within D, not separate end-to-end runs.

| Configuration | Tracks | Descriptors | Links | Visits | CCE | IDS | IDF1 | HOTA |
|---|---:|---:|---:|---:|---|---|---|---|
| A: detection + tracking | 97 | 0 | 0 | 97 (by construction) | PENDING | PENDING | PENDING | PENDING |
| B: A + HSV descriptors | 97 | 77 | 0 | 97 (by construction) | PENDING | PENDING | PENDING | PENDING |
| C: A + post-hoc linking only | not runnable without descriptors | — | — | — | PENDING | PENDING | PENDING | PENDING |
| D: complete system | 97 | 77 | 15 | 82 | PENDING | PENDING | PENDING | PENDING |

The link and visit counters come from the regenerated run `20261206T121243Z_c262d4`, which writes `links.parquet` and `visits.parquet`; the reference run predates these Re-ID/linking artefacts, and without linking each of the 97 tracklets is a visit by construction. The 15 accepted links have similarity 0.767 to 0.970, gap 0.99 s to 60.80 s, normalised distance 0.001 to 0.414 and final score 0.686 to 0.976 (mean 0.866). The 82 reconstructed visits contain 69 single-tracklet visits, 11 two-tracklet visits and 2 three-tracklet visits. Visits satisfy the implementation invariants: every tracklet belongs to one visit, linked tracklets do not overlap in time, and each tracklet has at most one predecessor and one successor. The link rate is 15.46 % (15/97); this is a reconstructed fragmentation rate, not identity accuracy. Of the 97 tracklets, 77 receive a descriptor; the other 20 do not receive one under the crop gates (width or confidence). No annotated same-camera pair exists, so Rank-1, mAP, precision and recall remain `PENDING` (D-22). Counter reproducibility is verified (0.0 % maximum deviation), but determinism is not correctness.

### 5.1.3 Heatmaps and zone indicators

The cumulative heatmap is stored as a raw 634 × 360 count matrix in `heatmap.npz` (14 586 foot points, one per observation). The PNG is only a rendering with Gaussian smoothing (σ = 25 px) and overlay opacity 0.55. No temporal decay is applied and the coverage mask is disabled, so all 14 586 points are retained. No figure is inserted here because `runs/` is not versioned.

**Table 5.3: Zone-level indicators on the reference run.** Engagement rates are reported for the commercial layer; the functional and commercial layers share the same geometry.

| Functional zone | Commercial counterpart | Tracks | Visits | Mean dwell (s) | Engagement rate |
|---|---|---:|---:|---:|---:|
| `caisse` | `point_de_vente` | 62 | 160 | 4.13 | 42.6 % |
| `centre` | `zone_produits` | 37 | 78 | 3.86 | 28.6 % |
| `entree` | `sas_entree` | 11 | 16 | 2.96 | 11.1 % |

The engagement rate is `n_engaged / (n_engaged + n_not_engaged)`; undecided observations are excluded from the denominator. The reference run contains 254 segments per layer and 220 M3 observations. After the Re-ID/linking stage, the regenerated run contains 245 segments per layer and 82 reconstructed visits, with 155, 74 and 16 zone visits and engagement rates of 29.1 %, 25.0 % and 0.0 % respectively. Linking merges tracklets before the M3 observation set is built, so the two runs are reported separately and are not directly comparable. The 5-minute manual entry count needed to validate zone indicators remains `PENDING`.

The shelf-distance diagnostic, computed on the regenerated run, uses 14 586 observations, of which 13 036 are assigned to a zone. Only these 13 036 points receive a distance; the remaining 1 550 foot points lie outside every polygon. Five segments are active, all geometrically validated and visually confirmed: two in `point_de_vente`, two in `zone_produits` and one in `sas_entree`. The mean distance to the nearest segment of the point's zone is 80.04 px (median 82.31 px, minimum 0.08 px, maximum 271.00 px), with a mean normalised distance of 0.1098 of the image diagonal. These values are in pixels: no metric calibration is applied, and the distance is not used by M3.

### 5.1.4 Engagement score

**Table 5.4: Engagement decisions on the 220 M3 observations of the reference run.**

| Decision | DST | Weighted score |
|---|---:|---:|
| `engaged` (`Bel(E) ≥ 0.50`, margin ≥ 0.10) | 68 | 50 |
| `not_engaged` | 128 | 136 |
| `undecided` | 24 | 34 |

The global DST engagement rate is 34.69 % (68 / 196 decided observations). These are observations, not customers. The implemented model uses three cues (T, D, V); the fourth cue of the early design, product interaction `I`, was removed because no data observes it. The output is tri-state and is not a `HIGH` / `MEDIUM` / `LOW` scale: `not_engaged` is a decision, not a medium level, and `undecided` is an explicit abstention. No ground-truth label for customer interest exists, so the score is checked only indirectly through internal agreement (Section 5.3): 196 agree, 22 partial and 2 disagree, agreement 0.8909. AUC and Brier remain `PENDING` because no `observation_id,label` file with at least 50 labels in both classes was provided. The score measures observed presence in a zone, not purchase intention.

On the regenerated run with Re-ID/linking (210 observations), DST gives 48 `engaged`, 146 `not_engaged` and 16 `undecided` (24.74 %), while the weighted score gives 10, 168 and 32 (5.62 %). The agreement is 0.752 (158 agree, 44 partial, 8 disagree). This difference is analysed in Section 5.3.

### 5.1.5 Explainability

The delivered product does not produce relevance maps. LRP and saliency existed in the legacy prototype (`legacy/cctv_heatmap/core/lrp_explainability.py`) but were removed from the product scope (D-06): they were not requested and `zennit` is not a dependency. The auditable evidence is the M3 table in `observations.parquet` (written by the regenerated run; the reference run stores the equivalent columns in `engagement.parquet`), with indices T, D, V, weighted score, masses, Bel, Pl, U, K and decision codes. Each decision can therefore be traced to its three inputs and to the fusion arithmetic, but no spatial heat map of model attention is claimed.

## 5.2 Evaluation of the Complete System

**Table 5.5: End-to-end results on the evaluation video (`Ntrue` unavailable).**

| Metric | Value | Comment |
|---|---|---|
| Unique customers `Nest` | 97 tracklets; 82 reconstructed visits | Not a count of unique persons |
| Customer count error | `PENDING` | `Ntrue` was never annotated |
| Dwell-time error (s) | `PENDING` | No per-customer ground truth |
| Pipeline speed (fps) | 4.58 fps, 280.15 s for 97.99 s of video | 0.35× real time, CPU, reference run |
| Regenerated run | 7.70 fps, 166.65 s | `20261206T121243Z_c262d4`, same 1 283 frames |
| Internal coherence (E2) | 17/17 checks green | Aggregate dwell deviation 0.00 s (reference); ≤ 1.14 × 10⁻¹³ s (regenerated) |
| Reproducibility (E3) | 9/9 identical artefacts | Two reference runs, SHA-256 comparison |
| Reproducibility after Re-ID | 16/16 common artefacts identical | One new `shelf_distance.parquet` in the later run |

The complete system is stable and auditable, but identity and count accuracy are not measured. This distinction is kept throughout the project record (D-28).

**External identity control.** Because the store clip has no MOT ground truth, an exploratory run on the public MOT17 `train` split, sequence `MOT17-04-FRCNN` (dev set), was used only as a sanity check. It uses `yolo11n.pt`, `imgsz = 1280`, `conf = 0.25` and the pinned ByteTrack configuration, over 1 050 frames with 83 GT identities and 30 658 predicted boxes. TrackEval 1.3.0 gives HOTA 0.483, MOTA 0.479, IDF1 0.574, 74 ID switches and 289 fragmentations (IDSW rate 0.892 of GT identities). These values fail the MS3 gate (IDF1 ≥ 0.65, MOTA ≥ 0.60, IDSW ≤ 15 %) and are not a store result: they measure a single public dev sequence, not the retail clip, the Re-ID stage or a customer count. They are reported to show that the identity limitation is not only a missing-label problem; the current tracker is also insufficiently accurate on a standard benchmark.

## 5.3 Ablation Study

The executed ablation is E5 (`scripts/evaluate.py::ablation()`), run on the same 220 M3 observations of the reference run. It compares three readings built from the same evidence: the weighted additive score alone, DST alone, and a conservative consensus that keeps a firm decision only when both readings agree.

**Table 5.6: E5 — M3 ablation on the same tracks and the same 220 observations.**

| Mode | Engaged | Not engaged | Undecided | Undecided rate | Agreement with DST | Mean conflict |
|---|---:|---:|---:|---:|---:|---:|
| Weighted only | 50 | 136 | 34 | 15.5 % | 0.891 | 0.4209 |
| DST only | 68 | 128 | 24 | 10.9 % | 1.000 | 0.4209 |
| Consensus | 50 | 128 | 42 | 19.1 % | 0.918 | 0.4209 |

`mean_conflict = 0.4209` is identical in all rows by construction: it is the mean of the same conflict column and does not discriminate between modes. DST alone is the most decisive reading (10.9 % undecided) and is used as the agreement reference. The consensus is the most conservative reading (19.1 % undecided). It keeps a firm decision only where the two readings agree: 178 observations (50 engaged and 128 not engaged). The remaining 42 combine 22 partial agreements, 2 disagreements and 18 cases where both readings are undecided. The `u_max = 0.50` guard changes 0 decisions because observed uncertainty peaks at 0.0689 (mean 0.0376). The 17 internal-coherence checks pass, and zone engagement rates are unchanged.

On the regenerated run with Re-ID/linking (210 observations), the same ablation gives 10/168/32 (15.2 % undecided) for the weighted score, 48/146/16 (7.6 %) for DST and 10/146/54 (25.7 %) for the consensus, with agreement rates of 0.752, 1.000 and 0.819 and a mean conflict of 0.297. The uncertainty guard remains inactive: the maximum observed uncertainty is 0.0693, no observation is flagged as high-uncertainty, and the indeterminacy rate is 0.0. The drop in weighted/DST agreement from 0.891 to 0.752 shows that E5 is sensitive to the observation set: linking changes which tracklets and zones enter the ablation. It does not show that the regenerated decisions are less correct, because no engagement label exists.

The planned A–D tracking ablation from Section 4.7 remains `PENDING` for IDS, IDF1, MOTA, HOTA and CCE. No sensitivity study was run on the delivered linker gates. The draft's 0.45 cost threshold is not used by the implemented linker; the implemented gate is a cosine similarity of at least 0.75, with the score and gap rules of Table 4.3.

**Table 5.7: Sensitivity of the linking to an acceptance threshold — not executed.**

| Cost threshold | 0.35 | 0.45 | 0.55 | 0.65 |
|---|---|---|---|---|
| `Nest` | PENDING | PENDING | PENDING | PENDING |
| IDF1 | PENDING | PENDING | PENDING | PENDING |

## 5.4 Comparison with the State of the Art

**Table 5.8: Functional comparison with representative works.**

| Work | Detector | Tracker | Identity recovery | Engagement score |
|---|---|---|---|---|
| Shili et al. [7] | YOLOv5 | Deep SORT | no | no |
| Zangana [9] | YOLOv8 + Mask R-CNN | SORT | no | no |
| Adi et al. [8] | YOLOv9s | frame skipping | no | no |
| This thesis | YOLO11n (`best.pt`) | ByteTrack | HSV Re-ID + post-hoc linking | Dempster–Shafer with weighted reference |

A numerical comparison is meaningful only on the same data. The works in Table 5.8 do not publish the code or evaluation video needed for the quantities measured here, so the comparison is functional, not numerical. The only quantitative external benchmark available is the detector-only V03 result (mAP50 0.912, mAP50-95 0.558), which does not evaluate tracking or M3. The exploratory MOT17 result (HOTA 0.483, MOTA 0.479, IDF1 0.574) is a tracker-only sanity check on a public dev sequence; it is not a store KPI and does not establish superiority over the cited works.

## 5.5 Error Analysis and Limit Cases

The planned error analysis consists of inspecting `output_tracked.mp4` around each identity switch and false merge, then classifying the cause. This inspection was not carried out because no MOT ground truth and no annotated error list exist. The categories are therefore defined but not counted.

**Table 5.9: Classification of tracking errors in configuration D — planned, not executed.**

| Cause | Number of errors |
|---|---|
| Occlusion between two customers | PENDING |
| Exit and re-entry through the entrance | PENDING |
| Similar appearance (false merge) | PENDING |
| Missed detection of small or partially visible persons | PENDING |

Known risk factors are documented: an HSV colour histogram cannot separate similar clothing reliably, a short gap can correspond to occlusion or to a real re-entry, and low resolution increases missed detections. These are risk factors, not measured error counts. The MOT17 result in Section 5.2 confirms that identity fragmentation is substantial even on a standard benchmark, but it does not attribute the errors of the store clip.

## 5.6 Critical Discussion

Three design choices structure the result. First, appearance is encoded with an HSV histogram rather than a learned embedding such as OSNet. The choice is simple, deterministic and transparent, but it is sensitive to lighting and weak when two persons wear similar colours. Second, M3 combines three evidences (T, D, V) with fixed weights and reliabilities selected from observed behaviour. This makes the score readable, but not learned. The legacy `I` source was removed because no annotation observes product interaction. Third, DST makes uncertainty explicit through Bel, Pl and U, but the agreement between the weighted score and DST measures internal coherence between two heuristics on the same evidence, not correctness against reality.

Two project decisions also matter for interpretation. The earlier `employee_zone` rule (D-31) was revoked by D-40: no track is now classified as personnel, and the indicators count all tracks, including those passing through the checkout. The shelf-distance diagnostic is reported in pixels and is not injected into M3; it is a geometric descriptor, not an engagement cue. The dashboard is read-only, shows the evaluation scope in its traceability block, and does not claim person identity or purchase intent. None of these choices supports a claim of unique-customer counting or of engagement validity.

## 5.7 Limitations and Perspectives

**Limitations.**

- Single short sequence (98 s, one camera, 634 × 360 px, 13.09 fps): the results do not establish generality across stores, lighting conditions or crowd densities. The full pipeline remains `same_clip`.
- Parameters were tuned on the evaluation video: no independent validation set for the pipeline, hence an optimistic bias. The video-level split exists for the detector only.
- The production detector was fine-tuned on frames from the same clip. The V03 benchmark is honest for the detector but does not transfer to tracking or M3.
- No camera calibration: distances remain in pixels. The product sets `pixels_per_meter = None`; it emits `distance_m` only when `--ppm` is provided explicitly. The shelf distance is also in pixels.
- Store MOT ground truth is absent: IDF1, MOTA, IDSW, fragmentation and HOTA are `PENDING` for the retail clip. The evaluation tool and the ±1 % reproducibility checks are delivered, not identity accuracy. The exploratory MOT17 run fails the MS3 gate and does not close this limitation.
- No Re-ID pair annotation: Rank-1, mAP, precision and recall are `PENDING`. The 15.46 % link rate measures reconstructed fragmentation, not identity.
- No engagement labels: AUC and Brier are `PENDING`; 0.891 agreement measures coherence, not validity.
- The manual 5-minute zone-entry count is `PENDING`; zone indicators are internally consistent but not field-validated.
- Dashboard performance is proven only on synthetically tiled 1-hour artefacts (median 0.4427 s, maximum 0.4566 s). A real 1-hour video, browser painting and the signed acceptance checklist remain `PENDING`.
- The system is not real time: 0.35× real time on the reference run and 0.59× on the regenerated run, on two CPU cores. The separate streaming prototype is outside the evaluated protocol.
- Privacy: no face recognition, no demographic inference, no nominal identity and no persisted crops are used. Appearance histograms are still personal-data-adjacent; a legal basis under Regulation (EU) 2016/679 (GDPR) and a DPIA must be documented before deployment.

**Perspectives.** Evaluate on public MOT benchmarks and on several stores; annotate a stable-identity segment to close MS3; collect 5-minute manual zone counts to close MS4; annotate at least 100 same-camera pairs to close MS5; label at least 50 M3 observations in both classes to close calibration; replace colour histograms with learned embeddings; learn linking weights; extend to multi-camera tracking; calibrate the camera in metres or with a ground-plane homography; and validate the engagement score against sales data. None of these items is claimed as done.

## 5.8 Conclusion

This chapter reported the measured behaviour of the system on a single 98 s CCTV clip. The detector reaches mAP50 0.846 on V01 and 0.912 on the cross-video V03 benchmark. On the full clip, the pipeline produced 97 tracks, 77 appearance descriptors, 15 accepted links and 82 reconstructed visits, with 17/17 internal coherence checks and 9/9 reproducible reference artefacts at 4.58 fps on CPU. For M3, DST classified 68/128/24 reference observations as engaged/not engaged/undecided and agreed with the weighted score at 0.891, while the consensus kept 178 firm decisions and left 42 undecided. The regenerated run with Re-ID/linking gives 48/146/16 decisions and an agreement of 0.752, which shows the sensitivity of the ablation to the observation set. The main result is therefore a stable, auditable offline prototype; identity accuracy, count accuracy and engagement validity remain `PENDING` until ground truth is available.
