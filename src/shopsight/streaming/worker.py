"""Worker d'inference du moteur de streaming.

Le worker consomme les paquets du buffer, appelle le detecteur existant
(``PersonDetector`` en production, doublure dans les tests unitaires)
frame par frame et met a jour l'etat live. Le detecteur et le tracker ne
sont pas modifies : le worker respecte le contrat ``track(frame,
frame_idx, ts) -> list[Detection]`` de ``shopsight.perception``.

Regles d'arret et d'erreur :

- la sentinelle ``STOP`` du buffer termine la boucle apres drainage des
  paquets restants (arret propre) ;
- une exception d'inference est comptee (``inference_errors``) et la
  frame suivante est traitee : un echec isole n'arrete pas la session ;
- le statut final est calcule depuis la raison de fin de capture
  (``done`` / ``stopped`` / ``failed``), jamais devine.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from shopsight.perception import Detection
from shopsight.streaming.buffer import STOP, FrameBuffer
from shopsight.streaming.capture import CaptureManager, FramePacket
from shopsight.streaming.state import LiveState

log = logging.getLogger(__name__)

#: Callback de collecte des resultats : (paquet, detections).
Sink = Callable[[FramePacket, list[Detection]], None]

#: Taille par defaut du buffer (frames), calibre pour une latence bornee.
DEFAULT_BUFFER_MAXSIZE = 8


class InferenceWorker:
    """Consomme le buffer et alimente l'etat live, frame par frame."""

    def __init__(
        self,
        buffer: FrameBuffer,
        detector: object,
        state: LiveState,
        *,
        sink: Sink | None = None,
    ) -> None:
        self._buffer = buffer
        self._detector = detector
        self._state = state
        self._sink = sink

    def run(self, *, poll_timeout: float = 0.2) -> dict[str, object]:
        """Boucle principale, jusqu'a la sentinelle STOP inclusivement.

        Retourne l'instantane final de l'etat (statut ``done``,
        ``stopped`` ou ``failed``).
        """
        while True:
            packet = self._buffer.get(timeout=poll_timeout)
            if packet is None:
                continue
            if packet is STOP:
                break
            self._process(packet)
        self._state.finish()
        return self._state.snapshot()

    def _process(self, packet: FramePacket) -> None:
        try:
            detections = self._detector.track(  # type: ignore[attr-defined]
                packet.frame, packet.frame_idx, packet.ts_video
            )
        except Exception as exc:  # noqa: BLE001 - un echec isole est compte
            log.warning(
                "inference en erreur (frame %s) : %s",
                packet.frame_idx,
                exc,
                extra={"event": "inference_error", "frame_idx": packet.frame_idx},
            )
            self._state.record_inference_error(str(exc))
            return
        self._state.record_processed(
            packet.frame_idx, packet.ts_video, len(detections)
        )
        if self._sink is not None:
            self._sink(packet, detections)


def run_file_session(
    video_path: str,
    detector: object,
    *,
    maxsize: int = DEFAULT_BUFFER_MAXSIZE,
    policy: str = "drop_oldest",
    stop_event: threading.Event | None = None,
    sink: Sink | None = None,
    pace: bool = False,
) -> dict[str, object]:
    """Session complete sur un fichier local, dans le thread courant.

    Orchestration : ``CaptureManager`` en thread + ``FrameBuffer`` borne +
    ``InferenceWorker`` dans le thread appelant. Retourne l'instantane
    final de l'etat live. Une video invalide produit un statut
    ``failed`` avec le message d'erreur, pas une exception non geree.

    ``pace`` cadence la capture sur le temps video (replay au rythme de
    la source) ; par defaut la lecture est non throttlée, comme en B1.

    Cet orchestrateur reste volontairement minimal : CLI, comptage et
    dashboard live arrivent aux phases ulterieures (B2-B4).
    """
    state = LiveState()
    buffer = FrameBuffer(maxsize, policy=policy, state=state)
    capture = CaptureManager(
        video_path, buffer, state, stop_event=stop_event, pace=pace
    )
    thread = capture.start()
    try:
        worker = InferenceWorker(buffer, detector, state, sink=sink)
        snapshot = worker.run()
    finally:
        capture.stop(timeout=5.0)
        if thread.is_alive():
            thread.join(timeout=5.0)
    return snapshot
