"""Entry point: `python -m server` (CRT_MODE=worker|gateway)."""
import logging
import signal
import sys

from .config import Config
from .http_base import Server


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    cfg = Config.from_env()
    if cfg.mode == "worker":
        from .worker import WorkerApp, WorkerHandler
        app, handler = WorkerApp(cfg), WorkerHandler
    else:
        from .gateway import GatewayApp, GatewayHandler
        app, handler = GatewayApp(cfg), GatewayHandler

    srv = Server((cfg.host, cfg.port), handler, cfg, app)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    logging.getLogger("crt").info("CUDA Ray Tracer API (%s mode) listening on %s:%d; CORS origins: %s",
                                  cfg.mode, cfg.host, cfg.port, ",".join(cfg.cors_origins))
    try:
        srv.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
