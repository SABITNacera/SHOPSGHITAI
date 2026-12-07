"""Capture d'une video locale en paquets de frames horodatees.

Le ``CaptureManager`` lit un fichier (aucun flux RTSP/webcam en V1, par
decision DEC-02) et depose des ``FramePacket`` dans le ``FrameBuffer``.
Chaque paquet porte :

- ``cap_seq`` : compteur monotone de la capture, base de la detection des
  frames perdues (ecart avec ``frame_idx``) ;
- ``ts_video`` : temps du flux, ``frame_idx / fps`` — seule horloge
  utilisee pour les valeurs semantiques ;
- ``ts_wall`` : horloge de capture (``time.monotonic``), reservee au
  diagnostic de latence, jamais aux durees.

La lecture reutilise ``shopsight.video`` (``probe`` puis ``iter_frames``)
sans le modifier : l'echec d'ouverture d'une video invalide est leve
immediatement et enregistre un statut ``failed``, pas un blocage.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from shopsight.streaming.buffer import FrameBuffer
from shopsight.streaming.state import LiveState
from shopsight.video import iter_frames, probe

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FramePacket:
    """Une frame capturee, avec ses deux horloges et son rang de capture."""

    cap_seq: int
    frame_idx: int
    ts_video: float
    ts_wall: float
    frame: np.ndarray


def iter_packets(path: str | Path) -> Iterator[FramePacket]:
    """Genere les paquets d'un fichier video, dans l'ordre du fichier.

    ``probe`` valide le fichier (existence, resolution, fps, frames) et
    fournit le fps reel ; ``iter_frames`` fournit les frames et leurs
    index reels.
    """
    info = probe(path)
    for cap_seq, (frame_idx, ts_video, frame) in enumerate(iter_frames(path, info.fps)):
        yield FramePacket(
            cap_seq=cap_seq,
            frame_idx=frame_idx,
            ts_video=ts_video,
            ts_wall=time.monotonic(),
            frame=frame,
        )


class CaptureManager:
    """Lecture en thread d'un fichier vers le buffer, avec arret propre.

    ``start`` lance un thread daemon ; la lecture s'arrete sur fin de
    fichier (raison ``eof``), sur ``stop_event`` (raison ``stopped``) ou
    sur erreur (raison ``error`` + statut ``failed``). Dans tous les cas
    le buffer est ferme : le worker draine puis s'arrete.

    ``pace`` cadence la lecture sur le temps video (replay au rythme de
    la source) ; par defaut ``False`` : replay aussi vite que le disque,
    comportement historique conserve. Les deadlines sont absolues
    (``debut + ts_video``) : aucune derive cumulee ne s'accumule.
    """

    def __init__(
        self,
        path: str | Path,
        buffer: FrameBuffer,
        state: LiveState,
        *,
        stop_event: threading.Event | None = None,
        pace: bool = False,
    ) -> None:
        self._path = Path(path)
        self._buffer = buffer
        self._state = state
        self._stop_event = stop_event if stop_event is not None else threading.Event()
        self._pace = bool(pace)
        self._thread: threading.Thread | None = None

    @property
    def stop_event(self) -> threading.Event:
        return self._stop_event

    def start(self) -> threading.Thread:
        """Lance la lecture dans un thread daemon ; retourne le thread."""
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("capture deja demarree")
        self._thread = threading.Thread(
            target=self._run, name="streaming-capture", daemon=True
        )
        self._thread.start()
        return self._thread

    def stop(self, *, timeout: float | None = None) -> None:
        """Demande l'arret et attend la fin du thread de lecture."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def _run(self) -> None:
        try:
            self._state.start()
        except RuntimeError:
            # Session deja terminee par ailleurs : rien a lire.
            self._buffer.close()
            return
        try:
            packets = iter_packets(self._path)
            if self._pace:
                packets = self._pace_packets(packets)
            for packet in packets:
                if self._stop_event.is_set():
                    self._state.note_capture_end("stopped")
                    break
                self._buffer.put(packet)
                self._state.record_received()
            else:
                self._state.note_capture_end("eof")
        except Exception as exc:  # noqa: BLE001 - tout echec de capture est trace
            log.warning("capture en erreur : %s", exc, extra={"event": "capture_error"})
            self._state.note_capture_error(str(exc))
        finally:
            self._buffer.close()

    def run_blocking(self) -> None:
        """Lit tout le fichier dans le thread courant (usage de test)."""
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("capture deja demarree")
        self._run()

    @staticmethod
    def _pace_packets(packets: Iterator[FramePacket]) -> Iterator[FramePacket]:
        """Cadence les paquets sur le temps video, sans derive cumulee.

        Chaque frame attend ``debut_reel + (ts_video - ts_premiere)``,
        calcule depuis une origine absolue : un retard pris sur une frame
        ne s'ajoute pas aux suivantes (l'attente suivante est nulle tant
        que la lecture est en avance sur son horloge).
        """
        started: float | None = None
        origin: float | None = None
        for packet in packets:
            if origin is None:
                origin = packet.ts_video
                started = time.monotonic()
            deadline = started + (packet.ts_video - origin)
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            yield packet
