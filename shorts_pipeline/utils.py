"""Small helpers: retry with backoff (network only), per-niche lock, logging."""
from __future__ import annotations

import contextlib
import logging
import os
import time
from pathlib import Path
from typing import Callable, Iterator, TypeVar

T = TypeVar("T")
log = logging.getLogger("shorts_pipeline")


def retry_network(fn: Callable[[], T], attempts: int = 4, base_delay: float = 1.0,
                  exceptions: tuple[type[BaseException], ...] = (OSError,),
                  sleep: Callable[[float], None] = time.sleep) -> T:
    """Call fn(); on a network-type exception retry with exponential backoff (1, 2, 4 ... s)."""
    last: BaseException | None = None
    for i in range(attempts):
        try:
            return fn()
        except exceptions as e:
            last = e
            if i == attempts - 1:
                break
            delay = base_delay * (2 ** i)
            log.warning("network error (%s); retry %d/%d in %.1fs", e, i + 1, attempts - 1, delay)
            sleep(delay)
    assert last is not None
    raise last


class LockHeld(RuntimeError):
    pass


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


@contextlib.contextmanager
def niche_lock(locks_dir: Path, niche: str) -> Iterator[Path]:
    """Exclusive per-niche lock file; stale locks (dead pid) are taken over."""
    locks_dir.mkdir(parents=True, exist_ok=True)
    path = locks_dir / f"{niche}.lock"
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                pid = int(path.read_text().strip() or "0")
            except (ValueError, OSError):
                pid = 0
            if pid and pid != os.getpid() and _pid_alive(pid):
                raise LockHeld(f"niche {niche!r} is already running (pid {pid}, lock {path})") from None
            with contextlib.suppress(FileNotFoundError):
                path.unlink()
            continue
        with os.fdopen(fd, "w") as f:
            f.write(str(os.getpid()))
        break
    else:  # pragma: no cover
        raise LockHeld(f"could not acquire lock {path}")
    try:
        yield path
    finally:
        with contextlib.suppress(FileNotFoundError):
            path.unlink()


def setup_run_logging(logs_dir: Path, name: str) -> Path:
    """One log file per run; also logs to stderr. Returns the log path."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = logs_dir / f"{name}-{stamp}.log"
    root = logging.getLogger("shorts_pipeline")
    for h in list(root.handlers):
        root.removeHandler(h)
        h.close()
    root.setLevel(logging.INFO)
    root.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)
    return path


def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
