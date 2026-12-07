"""Etat live du moteur de streaming, en memoire et thread-safe.

Cet etat est volatil : il sert au pilotage et a l'affichage pendant une
session de streaming. Les artefacts durables restent produits par le mode
batch ; rien ici n'est persiste. Les compteurs distinguent les frames
recues (capture), traitees (worker), supprimees (buffer drop-oldest) et
les echecs d'inference, afin que l'identite

    received = processed + inference_errors + dropped + pending

soit verifiable a tout instant.
"""

from __future__ import annotations

import threading
import time

#: Statuts possibles d'une session de streaming.
STATUSES: tuple[str, ...] = (
    "idle",
    "streaming",
    "draining",
    "done",
    "stopped",
    "failed",
)

#: Raisons de fin de capture connues.
CAPTURE_END_REASONS: tuple[str, ...] = ("eof", "stopped", "error")


class LiveState:
    """Compteurs et dernier resultat connu, proteges par un verrou.

    ``status`` suit le cycle de vie ``idle -> streaming -> draining ->
    done | stopped | failed``. ``ts_wall`` n'est utilise que pour des
    durees de pilotage (fin - debut) : aucune valeur semantique (dwell,
    series) n'est derivee de l'horloge murale.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.status = "idle"
        self.error: str | None = None
        self.capture_end_reason: str | None = None
        self.frames_received = 0
        self.frames_processed = 0
        self.frames_dropped = 0
        self.inference_errors = 0
        self.last_frame_idx: int | None = None
        self.last_ts_video: float | None = None
        self.last_n_detections: int | None = None
        self.started_wall: float | None = None
        self.finished_wall: float | None = None

    def start(self) -> None:
        with self._lock:
            if self.status != "idle":
                raise RuntimeError(f"session deja demarree : {self.status}")
            self.status = "streaming"
            self.started_wall = time.monotonic()

    def record_received(self) -> None:
        with self._lock:
            self.frames_received += 1

    def record_dropped(self) -> None:
        with self._lock:
            self.frames_dropped += 1

    def record_processed(self, frame_idx: int, ts_video: float, n_detections: int) -> None:
        with self._lock:
            self.frames_processed += 1
            self.last_frame_idx = frame_idx
            self.last_ts_video = ts_video
            self.last_n_detections = n_detections

    def record_inference_error(self, message: str) -> None:
        with self._lock:
            self.inference_errors += 1
            self.error = message

    def set_status(self, status: str) -> None:
        if status not in STATUSES:
            raise ValueError(f"statut inconnu : {status}")
        with self._lock:
            self.status = status

    def note_capture_end(self, reason: str) -> None:
        if reason not in CAPTURE_END_REASONS:
            raise ValueError(f"raison de fin de capture inconnue : {reason}")
        with self._lock:
            self.capture_end_reason = reason
            if self.status == "streaming":
                self.status = "draining"

    def note_capture_error(self, message: str) -> None:
        with self._lock:
            self.error = message
            self.capture_end_reason = "error"

    def finish(self) -> None:
        """Clot la session : statut final calcule depuis la fin de capture."""
        with self._lock:
            if self.finished_wall is None:
                self.finished_wall = time.monotonic()
            if self.capture_end_reason == "stopped":
                self.status = "stopped"
            elif self.capture_end_reason == "error":
                self.status = "failed"
            else:
                self.status = "done"

    @property
    def pending(self) -> int:
        """Frames recues mais ni traitees, ni echouees, ni supprimees."""
        with self._lock:
            return (
                self.frames_received
                - self.frames_processed
                - self.inference_errors
                - self.frames_dropped
            )

    def snapshot(self) -> dict[str, object]:
        """Vue plate et thread-safe de l'etat, prete pour l'affichage."""
        with self._lock:
            return {
                "status": self.status,
                "error": self.error,
                "capture_end_reason": self.capture_end_reason,
                "frames_received": self.frames_received,
                "frames_processed": self.frames_processed,
                "frames_dropped": self.frames_dropped,
                "inference_errors": self.inference_errors,
                "pending": max(
                    0,
                    self.frames_received
                    - self.frames_processed
                    - self.inference_errors
                    - self.frames_dropped,
                ),
                "last_frame_idx": self.last_frame_idx,
                "last_ts_video": self.last_ts_video,
                "last_n_detections": self.last_n_detections,
            }
