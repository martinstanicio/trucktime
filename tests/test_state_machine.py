"""Unit tests for the dispatch stay state machine."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from trucktime.repository import DispatchRepository, StayRecord
from trucktime.state_machine import TruckStateMachine


class FakeRepository:
    """In-memory implementation of DispatchRepository for unit tests."""

    def __init__(self) -> None:
        self.stays: list[StayRecord] = []
        self.known_plates: dict[str, tuple[int, datetime]] = {}
        self._next_id = 1
        self.mark_exit_calls: list[tuple[int, datetime, bool]] = []
        self.clear_exit_calls: list[int] = []
        self.insert_arrival_calls: list[tuple[str, datetime]] = []
        self.upsert_known_plate_calls: list[tuple[str, datetime]] = []

    def get_open_stay(self) -> StayRecord | None:
        open_stays = [
            stay
            for stay in self.stays
            if not stay.confirmacion and stay.hora_salida is None
        ]
        if not open_stays:
            return None
        return max(open_stays, key=lambda s: (s.hora_llegada, s.id))

    def get_reversible_exit(
        self, patente: str, now: datetime, confirmation_seconds: int
    ) -> StayRecord | None:
        candidates: list[StayRecord] = []
        for stay in self.stays:
            if (
                stay.patente != patente
                or stay.confirmacion
                or stay.hora_salida is None
            ):
                continue
            elapsed = (now - stay.hora_salida).total_seconds()
            if elapsed >= confirmation_seconds:
                continue
            has_newer = any(
                other.id != stay.id
                and (other.hora_llegada > stay.hora_salida or other.id > stay.id)
                for other in self.stays
            )
            if not has_newer:
                candidates.append(stay)
        if not candidates:
            return None
        return max(candidates, key=lambda s: (s.hora_salida or s.hora_llegada, s.id))

    def insert_arrival(self, patente: str, now: datetime) -> int:
        stay_id = self._next_id
        self._next_id += 1
        self.stays.append(
            StayRecord(
                id=stay_id,
                patente=patente,
                hora_llegada=now,
                hora_salida=None,
                confirmacion=False,
            )
        )
        self.insert_arrival_calls.append((patente, now))
        return stay_id

    def mark_exit(
        self, stay_id: int, now: datetime, confirmed: bool = False
    ) -> None:
        self.mark_exit_calls.append((stay_id, now, confirmed))
        for stay in self.stays:
            if stay.id == stay_id:
                stay.hora_salida = now
                stay.confirmacion = confirmed
                return

    def clear_exit(self, stay_id: int) -> None:
        self.clear_exit_calls.append(stay_id)
        for stay in self.stays:
            if stay.id == stay_id:
                stay.hora_salida = None
                stay.confirmacion = False
                return

    def confirm_expired_exits(
        self, now: datetime, confirmation_seconds: int
    ) -> int:
        confirmed_count = 0
        for stay in self.stays:
            if (
                not stay.confirmacion
                and stay.hora_salida is not None
                and (now - stay.hora_salida).total_seconds() >= confirmation_seconds
            ):
                stay.confirmacion = True
                confirmed_count += 1
        return confirmed_count

    def confirm_all_pending_exits(self) -> int:
        confirmed_count = 0
        for stay in self.stays:
            if not stay.confirmacion and stay.hora_salida is not None:
                stay.confirmacion = True
                confirmed_count += 1
        return confirmed_count

    def get_known_plates(self) -> list[str]:
        return sorted(self.known_plates.keys())

    def upsert_known_plate(self, patente: str, now: datetime) -> None:
        self.upsert_known_plate_calls.append((patente, now))
        if patente in self.known_plates:
            count, _ = self.known_plates[patente]
            self.known_plates[patente] = (count + 1, now)
        else:
            self.known_plates[patente] = (1, now)


def _ts(minutes: int = 0) -> datetime:
    return datetime(2026, 5, 1, 10, 0, 0, tzinfo=timezone.utc) + timedelta(
        minutes=minutes
    )


def test_fake_repository_implements_protocol() -> None:
    assert isinstance(FakeRepository(), DispatchRepository)


def test_new_arrival_inserts_open_stay() -> None:
    repo = FakeRepository()
    sm = TruckStateMachine(repo, confirmation_seconds=900)

    sm.process_scan("AA123BB", _ts(0))

    assert len(repo.stays) == 1
    stay = repo.stays[0]
    assert stay.patente == "AA123BB"
    assert stay.hora_llegada == _ts(0)
    assert stay.hora_salida is None
    assert stay.confirmacion is False


def test_same_plate_keeps_stay_open() -> None:
    repo = FakeRepository()
    sm = TruckStateMachine(repo, confirmation_seconds=900)

    sm.process_scan("AA123BB", _ts(0))
    sm.process_scan("AA123BB", _ts(2))

    assert len(repo.stays) == 1
    assert repo.stays[0].hora_salida is None
    assert repo.stays[0].confirmacion is False
    assert repo.mark_exit_calls == []


def test_no_plate_marks_provisional_exit() -> None:
    repo = FakeRepository()
    sm = TruckStateMachine(repo, confirmation_seconds=900)

    sm.process_scan("AA123BB", _ts(0))
    sm.process_scan(None, _ts(5))

    assert len(repo.stays) == 1
    stay = repo.stays[0]
    assert stay.hora_salida == _ts(5)
    assert stay.confirmacion is False
    assert repo.mark_exit_calls == [(stay.id, _ts(5), False)]


def test_same_plate_within_grace_clears_exit() -> None:
    repo = FakeRepository()
    sm = TruckStateMachine(repo, confirmation_seconds=900)

    sm.process_scan("AA123BB", _ts(0))
    sm.process_scan(None, _ts(5))
    sm.process_scan("AA123BB", _ts(15))  # 10 min after exit at t=5

    assert len(repo.stays) == 1
    stay = repo.stays[0]
    assert stay.hora_salida is None
    assert stay.confirmacion is False
    assert repo.clear_exit_calls == [stay.id]
    assert len(repo.insert_arrival_calls) == 1


def test_same_plate_after_grace_expires_creates_new_stay() -> None:
    repo = FakeRepository()
    sm = TruckStateMachine(repo, confirmation_seconds=900)

    sm.process_scan("AA123BB", _ts(0))
    sm.process_scan(None, _ts(5))
    sm.process_scan("AA123BB", _ts(21))  # 16 min after exit at t=5

    assert len(repo.stays) == 2
    first, second = repo.stays
    assert first.patente == "AA123BB"
    assert first.hora_salida == _ts(5)
    assert first.confirmacion is True
    assert second.patente == "AA123BB"
    assert second.hora_llegada == _ts(21)
    assert second.hora_salida is None
    assert second.confirmacion is False
    assert repo.clear_exit_calls == []


def test_distinct_plate_during_grace_confirms_previous_and_prevents_reversal() -> None:
    repo = FakeRepository()
    sm = TruckStateMachine(repo, confirmation_seconds=900)

    sm.process_scan("AA123BB", _ts(-5))
    sm.process_scan(None, _ts(0))  # AA123BB exits at t=0
    sm.process_scan("CC456DD", _ts(3))  # CC456DD arrives at t=3m -> confirms AA123BB
    sm.process_scan(None, _ts(6))  # CC456DD exits at t=6m
    sm.process_scan("AA123BB", _ts(10))  # AA123BB returns at t=10m (<15m from t=0)

    assert len(repo.stays) == 3
    first, second, third = repo.stays

    assert first.patente == "AA123BB"
    assert first.hora_salida == _ts(0)
    assert first.confirmacion is True

    assert second.patente == "CC456DD"
    assert second.hora_salida == _ts(6)
    assert second.confirmacion is True

    assert third.patente == "AA123BB"
    assert third.hora_llegada == _ts(10)
    assert third.hora_salida is None
    assert third.confirmacion is False

    assert repo.clear_exit_calls == []


def test_direct_plate_swap_confirms_old_and_opens_new() -> None:
    repo = FakeRepository()
    sm = TruckStateMachine(repo, confirmation_seconds=900)

    sm.process_scan("AA123BB", _ts(0))
    sm.process_scan("CC456DD", _ts(4))

    assert len(repo.stays) == 2
    first, second = repo.stays
    assert first.patente == "AA123BB"
    assert first.hora_salida == _ts(4)
    assert first.confirmacion is True
    assert second.patente == "CC456DD"
    assert second.hora_llegada == _ts(4)
    assert second.hora_salida is None
    assert second.confirmacion is False
    assert repo.mark_exit_calls == [(first.id, _ts(4), True)]


def test_high_confidence_updates_known_plates() -> None:
    repo = FakeRepository()
    sm = TruckStateMachine(repo, confirmation_seconds=900)

    sm.process_scan("AA123BB", _ts(0), is_high_confidence=False)
    assert repo.upsert_known_plate_calls == []
    assert repo.get_known_plates() == []

    sm.process_scan("AA123BB", _ts(1), is_high_confidence=True)
    assert repo.upsert_known_plate_calls == [("AA123BB", _ts(1))]
    assert repo.get_known_plates() == ["AA123BB"]

    sm.process_scan(None, _ts(2), is_high_confidence=True)
    assert repo.upsert_known_plate_calls == [("AA123BB", _ts(1))]


def test_no_plate_when_bay_empty_is_noop() -> None:
    repo = FakeRepository()
    sm = TruckStateMachine(repo, confirmation_seconds=900)

    sm.process_scan(None, _ts(0))

    assert repo.stays == []
    assert repo.mark_exit_calls == []
    assert repo.insert_arrival_calls == []
    assert repo.clear_exit_calls == []
