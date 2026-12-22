"""CLI entrypoint for running the TruckTime LPR service and Andon dashboard."""

from __future__ import annotations

import signal
import threading
from types import FrameType

import uvicorn

from src.config import Settings
from src.dashboard.app import create_app
from src.service import build_service, configure_logging


def start_dashboard_server(settings: Settings) -> tuple[uvicorn.Server, threading.Thread]:
    """Start the FastAPI Andon dashboard on a background daemon thread."""
    app = create_app(settings)
    config = uvicorn.Config(
        app,
        host=settings.dashboard_host,
        port=settings.dashboard_port,
        log_config=None,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="trucktime-dashboard", daemon=True)
    thread.start()
    return server, thread


def main() -> None:
    """Load settings, configure logging, start dashboard, and run the scan loop."""
    settings = Settings()
    configure_logging(
        settings.log_level,
        log_file=settings.log_file,
        log_retention_days=settings.log_retention_days,
    )

    stop_event = threading.Event()

    def _handle_stop(_signum: int, _frame: FrameType | None) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_stop)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _handle_stop)

    server, dashboard_thread = start_dashboard_server(settings)
    service = build_service(settings)
    try:
        service.run_forever(stop_event)
    finally:
        server.should_exit = True
        dashboard_thread.join(timeout=5.0)


if __name__ == "__main__":
    main()
