"""CLI entrypoint for running the TruckTime LPR monitoring service."""

from __future__ import annotations

import signal
import threading
from types import FrameType

from trucktime.config import Settings
from trucktime.service import build_service, configure_logging


def main() -> None:
    """Load settings, configure logging, wire signal handlers, and run the service."""
    settings = Settings()
    configure_logging(settings.log_level)

    stop_event = threading.Event()

    def _handle_stop(_signum: int, _frame: FrameType | None) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_stop)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _handle_stop)

    service = build_service(settings)
    service.run_forever(stop_event)


if __name__ == "__main__":
    main()
