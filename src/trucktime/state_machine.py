"""Dispatch bay stay state machine with exit grace-period handling."""

from __future__ import annotations

from datetime import datetime

from trucktime.repository import DispatchRepository, StayRecord


class TruckStateMachine:
    """Manages truck arrival, provisional exit, and grace-period reversal transitions."""

    def __init__(
        self, repo: DispatchRepository, confirmation_seconds: int = 900
    ) -> None:
        if confirmation_seconds <= 0:
            raise ValueError("confirmation_seconds must be greater than 0")
        self.repo = repo
        self.confirmation_seconds = confirmation_seconds

    def process_scan(
        self,
        detected_plate: str | None,
        now: datetime,
        is_high_confidence: bool = False,
    ) -> None:
        """Advance dispatch stay state for a single scan observation."""
        self.repo.confirm_expired_exits(now, self.confirmation_seconds)

        open_stay = self.repo.get_open_stay()
        if open_stay is not None:
            self._handle_open_stay(open_stay, detected_plate, now)
        elif detected_plate is not None:
            self._handle_arrival(detected_plate, now)

        if detected_plate is not None and is_high_confidence:
            self.repo.upsert_known_plate(detected_plate, now)

    def _handle_open_stay(
        self, open_stay: StayRecord, detected_plate: str | None, now: datetime
    ) -> None:
        if detected_plate is None:
            self.repo.mark_exit(open_stay.id, now, confirmed=False)
            return

        if detected_plate == open_stay.patente:
            return

        # A distinct plate confirms the outgoing truck and any pending exits before opening a stay.
        self.repo.mark_exit(open_stay.id, now, confirmed=True)
        self.repo.confirm_all_pending_exits()
        self.repo.insert_arrival(detected_plate, now)

    def _handle_arrival(self, detected_plate: str, now: datetime) -> None:
        reversible = self.repo.get_reversible_exit(
            detected_plate, now, self.confirmation_seconds
        )
        if reversible is not None:
            self.repo.clear_exit(reversible.id)
            return

        self.repo.confirm_all_pending_exits()
        self.repo.insert_arrival(detected_plate, now)
