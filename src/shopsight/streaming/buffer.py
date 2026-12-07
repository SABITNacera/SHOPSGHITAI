"""Buffer borne de paquets de frames, avec politique drop-oldest.

Le buffer protege le moteur contre une derive memoire : sa capacite est
bornee et la politique par defaut supprime la frame la plus ancienne
(``drop_oldest``) plutot que de bloquer la capture. L'alternative
``block`` applique une contre-pression : la capture attend qu'une place
se libere (avec timeout). Toute suppression est comptee dans l'etat live,
jamais silencieuse.
"""

from __future__ import annotations

import threading
import time
from collections import deque

from shopsight.streaming.state import LiveState

#: Politiques acceptees.
POLICIES: tuple[str, ...] = ("drop_oldest", "block")

#: Sentinelle de fin de flux : le worker s'arrete proprement en la lisant.
class _Stop:
    """Sentinelle privee : aucun paquet ne peut lui ressembler."""

    def __repr__(self) -> str:
        return "STOP"


STOP = _Stop()


class BufferFullError(RuntimeError):
    """Le buffer est plein et la politique l'interdit d'y remedier."""


class FrameBuffer:
    """File bornee FIFO, thread-safe, entre la capture et le worker.

    ``put`` respecte la politique ; ``close`` pousse la sentinelle STOP
    meme si le buffer est plein, afin de garantir l'arret du worker.
    """

    def __init__(
        self,
        maxsize: int,
        *,
        policy: str = "drop_oldest",
        state: LiveState | None = None,
    ) -> None:
        if maxsize < 1:
            raise ValueError(f"maxsize invalide : {maxsize}")
        if policy not in POLICIES:
            raise ValueError(f"politique inconnue : {policy}")
        self._maxsize = int(maxsize)
        self._policy = policy
        self._state = state
        self._queue: deque = deque()
        self._condition = threading.Condition()
        self._closed = False
        self._dropped = 0

    @property
    def maxsize(self) -> int:
        return self._maxsize

    @property
    def policy(self) -> str:
        return self._policy

    @property
    def n_dropped(self) -> int:
        """Suppressions comptees localement (l'etat live en compte aussi)."""
        return self._dropped

    def __len__(self) -> int:
        with self._condition:
            return len(self._queue)

    def put(self, packet: object, *, timeout: float | None = None) -> bool:
        """Depose un paquet ; retourne False si le timeout a expire.

        Avec ``drop_oldest`` et buffer plein, la frame la plus ancienne est
        supprimee (et comptee) puis le paquet est depose : le retour est
        toujours True. Avec ``block``, l'attente est bornee par ``timeout``.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            if self._closed and packet is not STOP:
                raise BufferFullError("buffer ferme : plus aucune frame acceptee")
            while True:
                if len(self._queue) < self._maxsize or packet is STOP:
                    self._queue.append(packet)
                    self._condition.notify_all()
                    return True
                if self._policy == "drop_oldest":
                    self._queue.popleft()
                    self._dropped += 1
                    if self._state is not None:
                        self._state.record_dropped()
                    continue
                remaining = (
                    None if deadline is None else deadline - time.monotonic()
                )
                if remaining is not None and remaining <= 0:
                    return False
                self._condition.wait(
                    timeout=remaining if remaining is not None else 0.1
                )

    def get(self, timeout: float | None = None) -> object | None:
        """Retire un paquet, la sentinelle STOP, ou None si timeout."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while True:
                if self._queue:
                    packet = self._queue.popleft()
                    self._condition.notify_all()
                    return packet
                remaining = (
                    None if deadline is None else deadline - time.monotonic()
                )
                if remaining is not None and remaining <= 0:
                    return None
                self._condition.wait(
                    timeout=remaining if remaining is not None else 0.1
                )

    def close(self) -> None:
        """Pousse STOP (meme plein) : le worker drainera puis s'artera."""
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._queue.append(STOP)
            self._condition.notify_all()

    @property
    def closed(self) -> bool:
        return self._closed
