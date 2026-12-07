"""Moteur de streaming V1 : capture, buffer borne, worker, etat live.

Phase B1 de l'architecture cible (``docs/STREAMING_ARCHITECTURE.md``) :
socle uniquement. Le mode batch reste le produit de reference ; aucun
module existant n'est modifie. Sources limitees aux fichiers locaux
(DEC-02 : pas de RTSP en V1). Le comptage, la fusion DST par fenetre et
le dashboard live arrivent en B2-B4.
"""

from shopsight.streaming.buffer import (
    POLICIES,
    STOP,
    BufferFullError,
    FrameBuffer,
)
from shopsight.streaming.capture import CaptureManager, FramePacket, iter_packets
from shopsight.streaming.state import (
    CAPTURE_END_REASONS,
    STATUSES,
    LiveState,
)
from shopsight.streaming.worker import (
    DEFAULT_BUFFER_MAXSIZE,
    InferenceWorker,
    run_file_session,
)

__all__ = [
    "BufferFullError",
    "CAPTURE_END_REASONS",
    "CaptureManager",
    "DEFAULT_BUFFER_MAXSIZE",
    "FrameBuffer",
    "FramePacket",
    "InferenceWorker",
    "LiveState",
    "POLICIES",
    "STATUSES",
    "STOP",
    "iter_packets",
    "run_file_session",
]
