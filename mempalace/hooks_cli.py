"""
Hook logic for MemPalace — Python implementation of session-start, stop, session-end, and precompact hooks.

Reads JSON from stdin, outputs JSON to stdout.
Supported hooks: session-start, stop, session-end, precompact
Supported harnesses: claude-code, codex, dsh (extensible to cursor, gemini, etc.)

``dsh`` (the DeepSeek Harness) cannot hand a hook its own transcript: DSH stores
sessions zstd-compressed, and its hook bridge passes an empty
``transcript_path``. The MemPalace DSH plugin (``.dsh-plugin/``) therefore keeps
an append-only JSONL transcript per session, in the Claude Code record shape
with ``cwd`` on every record, and passes that file's path here.
"""

import hashlib
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from mempalace.config import MempalaceConfig
from mempalace.write_routing import (
    ResolvedWriteRoutingPolicy,
    WriteRoutingDecision,
    WriteRoutingError,
    WriteRoutingPolicy,
    choose_write_route,
)

SAVE_INTERVAL = 15
STATE_DIR = Path.home() / ".mempalace" / "hook_state"
PALACE_ROOT = Path.home() / ".mempalace"


def _detached_popen_kwargs() -> dict:
    """Kwargs that give a Popen child a hidden console so the hook can exit.

    Without these, Windows holds the parent open until the child closes the
    inherited stdout/stderr handles — manifesting as "Stop hook hangs" at
    session end (#1268). On POSIX the parent can already exit (orphan
    reparents to init), but ``start_new_session`` makes the boundary
    explicit so signals to the hook don't propagate to the background mine.
    """
    kwargs: dict = {"stdin": subprocess.DEVNULL, "close_fds": True}
    if os.name == "nt":
        flags = 0
        for name in ("CREATE_NO_WINDOW", "CREATE_NEW_PROCESS_GROUP", "CREATE_BREAKAWAY_FROM_JOB"):
            flags |= getattr(subprocess, name, 0)
        if flags:
            kwargs["creationflags"] = flags
    else:
        kwargs["start_new_session"] = True
    return kwargs


def _config_root() -> Path:
    """The directory this install keeps its config in (XDG-aware since #148)."""
    from .config import _default_config_dir

    return _default_config_dir()


def _palace_root_exists() -> bool:
    """User-removable kill-switch.

    If neither ~/.mempalace/ nor the install's config directory exists, the
    user has explicitly cleared it. All hook side effects (logging, state dir
    creation, mining, ingestion) must respect this and short-circuit BEFORE
    touching disk — including before logging the short-circuit itself.

    Since #148 a fresh install keeps its config and palace in the XDG config
    directory (``~/.config/mempalace`` by default) and never creates
    ``~/.mempalace``, so checking only the legacy path silently disabled every
    hook on new installs. The legacy directory still passes on its own, which
    leaves every existing install exactly as it was. On an XDG install
    ``~/.mempalace`` can appear later (hook state, mine locks), so removing
    only the config directory is not enough to disable hooks there.

    Uses ``is_dir()`` rather than ``exists()`` so a stray regular file at
    either path (or a broken symlink) is treated as absent — otherwise the
    kill-switch would be bypassed and ``STATE_DIR.mkdir()`` would later crash
    on ``NotADirectoryError``.
    """
    if PALACE_ROOT.is_dir():
        return True
    try:
        return _config_root().is_dir()
    except (OSError, ValueError):
        return False


def _mempalace_python() -> str:
    """Return the python interpreter that has mempalace installed.

    When hooks are invoked by Claude Code, sys.executable may be the system
    python which lacks chromadb and other deps.  Resolution order:
    1. MEMPALACE_PYTHON env var (explicit override)
    2. Venv python from package install path
    3. Editable install: venv/ sibling to mempalace/
    4. sys.executable fallback
    """
    # Honor explicit override (used by shell hook wrappers)
    env_python = os.environ.get("MEMPALACE_PYTHON", "")
    if env_python and os.path.isfile(env_python) and os.access(env_python, os.X_OK):
        return env_python
    # This file lives at <venv>/lib/pythonX.Y/site-packages/mempalace/hooks_cli.py
    # or <project>/mempalace/hooks_cli.py (editable install).
    #
    # ``parents[3]`` / ``parents[1]`` would raise IndexError when the package
    # lives at a shallow filesystem path — Docker containers mounting at
    # ``/work``, ``/opt/app``, or other minimal-prefix installs don't have 4
    # (or sometimes even 2) parent directories. Use ``len(parents)`` to
    # check the depth before indexing; LBYL is the standard Python idiom
    # for bounded-integer lookups. Per PR #1580 review (gemini-code-assist,
    # medium priority).
    parents = Path(__file__).resolve().parents
    if len(parents) > 3:
        venv_bin = parents[3] / "bin" / "python"
        if venv_bin.is_file():
            return str(venv_bin)
    # Editable install: assumes project root has a venv/ sibling to mempalace/
    if len(parents) > 1:
        project_venv = parents[1] / "venv" / "bin" / "python"
        if project_venv.is_file():
            return str(project_venv)
    return sys.executable


_RECENT_MSG_COUNT = 30  # how many recent user messages to summarize

STOP_BLOCK_REASON = (
    "MemPalace auto-save checkpoint. "
    "Use mempalace_diary_write (session summary) and mempalace_add_drawer "
    "(quotes, decisions, code) to save session content. "
    "Do NOT use native auto-memory files."
)

PRECOMPACT_BLOCK_REASON = (
    "MemPalace emergency save — compaction imminent. "
    "Use mempalace_diary_write (thorough summary) and mempalace_add_drawer "
    "(ALL quotes, decisions, code, context) to save ALL content before context is lost. "
    "Do NOT use native auto-memory files."
)


def _sanitize_session_id(session_id: str) -> str:
    """Only allow alnum, dash, underscore to prevent path traversal."""
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "", session_id)
    return sanitized or "unknown"


def _validate_transcript_path(transcript_path: str) -> Path:
    """Validate and resolve a transcript path, rejecting paths outside expected roots.

    Returns a resolved Path if valid, or None if the path should be rejected.
    Accepted paths must:
    - Have a .jsonl or .json extension
    - Not contain '..' after resolution (path traversal prevention)
    """
    if not transcript_path:
        return None
    path = Path(transcript_path).expanduser().resolve()
    if path.suffix not in (".jsonl", ".json"):
        return None
    # Reject if the original input contained '..' traversal components
    if ".." in Path(transcript_path).parts:
        return None
    return path


def _count_human_messages(transcript_path: str) -> int:
    """Count human messages in a JSONL transcript, skipping command-messages."""
    path = _validate_transcript_path(transcript_path)
    if path is None:
        if transcript_path:
            _log(f"WARNING: transcript_path rejected by validator: {transcript_path!r}")
        return 0
    if not path.is_file():
        return 0
    count = 0
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    msg = entry.get("message", {})
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        content = msg.get("content", "")
                        if isinstance(content, str):
                            if "<command-message>" in content:
                                continue
                        elif isinstance(content, list):
                            text = " ".join(
                                b.get("text", "") for b in content if isinstance(b, dict)
                            )
                            if "<command-message>" in text:
                                continue
                        count += 1
                    # Also handle Codex CLI transcript format
                    # {"type": "event_msg", "payload": {"type": "user_message", "message": "..."}}
                    elif entry.get("type") == "event_msg":
                        payload = entry.get("payload", {})
                        if isinstance(payload, dict) and payload.get("type") == "user_message":
                            msg_text = payload.get("message", "")
                            if isinstance(msg_text, str) and "<command-message>" not in msg_text:
                                count += 1
                except (json.JSONDecodeError, AttributeError):
                    pass
    except OSError:
        return 0
    return count


_state_dir_initialized = False


def _log(message: str):
    """Append to hook state log file."""
    if not _palace_root_exists():
        return  # User removed the palace; do not recreate by logging
    global _state_dir_initialized
    try:
        if not _state_dir_initialized:
            STATE_DIR.mkdir(parents=True, exist_ok=True)
            try:
                STATE_DIR.chmod(0o700)
            except (OSError, NotImplementedError):
                pass
            _state_dir_initialized = True
        log_path = STATE_DIR / "hook.log"
        is_new = not log_path.exists()
        timestamp = datetime.now().strftime("%H:%M:%S")
        with open(log_path, "a") as f:
            f.write(f"[{timestamp}] {message}\n")
        if is_new:
            try:
                log_path.chmod(0o600)
            except (OSError, NotImplementedError):
                pass
    except OSError:
        pass


def _output(data: dict):
    """Print JSON to stdout without importing modules that may redirect streams.

    If mempalace.mcp_server is already loaded, reuse its saved real stdout fd.
    Otherwise, write directly to fd 1 so hook responses still go to stdout even
    if sys.stdout has been redirected elsewhere.
    """
    payload = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

    real_stdout_fd: int | None = None
    mcp_mod = sys.modules.get("mempalace.mcp_server") or sys.modules.get(
        f"{__package__}.mcp_server" if __package__ else "mcp_server"
    )
    if mcp_mod is not None:
        real_stdout_fd = getattr(mcp_mod, "_REAL_STDOUT_FD", None)

    fd = real_stdout_fd if real_stdout_fd is not None else 1
    offset = 0
    try:
        while offset < len(payload):
            try:
                offset += os.write(fd, payload[offset:])
            except InterruptedError:
                continue
        return
    except OSError:
        pass

    sys.stdout.buffer.write(payload)
    sys.stdout.buffer.flush()


def _get_mine_targets() -> list[tuple[str, str]]:
    """Return the list of ``(dir, mode)`` targets for auto-ingest.

    MEMPAL_DIR (when set and resolvable) contributes a ``"projects"``
    target. Transcript ingestion is handled separately by
    ``_ingest_transcript`` — emitting it here too would double-mine the
    same JSONL into a different wing on every hook fire (#1231 review).

    An empty list means no MEMPAL_DIR ingest should run.
    """
    targets: list[tuple[str, str]] = []
    mempal_dir = os.environ.get("MEMPAL_DIR", "")
    if mempal_dir:
        resolved = Path(mempal_dir).expanduser().resolve()
        if resolved.is_dir():
            targets.append((str(resolved), "projects"))
    return targets


# Per-target PID guard.
#
# Hook fires ingest mines in the background. If a previous fire's child is
# still running for the *same* target (same source dir, mode, wing), the new
# fire should skip rather than pile up — multiple concurrent mines against the
# same source corrupt the HNSW index and exhaust disk via duplicate upserts
# (#1212, #1206). But mines targeting *different* sources / modes must remain
# independent so the user can have e.g. project-mining and transcript-ingest
# running in parallel.
#
# The single ``mine.pid`` global file used previously failed both ways: the
# guard was rebuilt every spawn (so two near-simultaneous fires both passed
# the check before either wrote), and the file was unconditionally overwritten
# (so the second spawn lost the first PID, orphaning it). The replacement is
# a directory of per-target slots, claimed via ``O_CREAT | O_EXCL`` so the
# claim is atomic and per-target.
_MINE_PID_DIR = STATE_DIR / "mine_pids"

# The per-process PID file path is communicated to the mine subprocess via
# this env var so the child's cleanup hook (in miner.py) can remove its
# own slot on exit without scanning the whole directory.
_MINE_PID_FILE_ENV = "MEMPALACE_MINE_PID_FILE"

# Maximum wall-clock hours a mine subprocess is allowed to run before its
# PID slot is treated as stale (even if the process is still alive).  A
# wedged mine — e.g. one that is blocking indefinitely on ChromaDB
# cold-init under concurrent Windows load (#1552) — would otherwise hold
# its slot forever.  Set MEMPALACE_MINE_TIMEOUT_HOURS=0 to disable the
# timeout (slots are reclaimed only when the PID is dead).
_MINE_TIMEOUT_HOURS_ENV = "MEMPALACE_MINE_TIMEOUT_HOURS"
_MINE_TIMEOUT_HOURS_DEFAULT = 2.0


def _mine_slot_timeout_secs() -> float:
    """Return the configured mine-slot timeout in seconds.

    Reads ``MEMPALACE_MINE_TIMEOUT_HOURS`` from the environment (float).
    Returns 0 if the env var is set to 0 or is not parseable.
    """
    raw = os.environ.get(_MINE_TIMEOUT_HOURS_ENV, "")
    if raw:
        try:
            hours = float(raw)
            return max(0.0, hours) * 3600
        except ValueError:
            return 0.0
    return _MINE_TIMEOUT_HOURS_DEFAULT * 3600


def _pid_file_for_cmd(cmd: list[str]) -> Path:
    """Return the per-target PID file path for a mine subcommand.

    The key is derived from the mine arguments (everything after ``mine``)
    so different (dir, mode, wing) combinations get independent slots.
    Two fires with the same arguments collapse to the same slot — which is
    exactly the dedup we want.
    """
    try:
        idx = cmd.index("mine")
        key = " ".join(cmd[idx:])
    except ValueError:
        key = " ".join(cmd)
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return _MINE_PID_DIR / f"mine_{digest}.pid"


def _pid_alive(pid: int) -> bool:
    """Cross-platform existence check for a PID.

    On POSIX, ``os.kill(pid, 0)`` is the well-known no-op existence probe.
    On Windows, ``os.kill`` maps to ``TerminateProcess(handle, sig)`` and
    would *terminate* the target process with exit code ``sig`` — using
    it here would kill our own mine child (or worse, the caller itself).
    Use ``OpenProcess`` + ``GetExitCodeProcess`` via ctypes instead.
    """
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


def _mine_already_running(cmd: list[str]) -> bool:
    """Return True if a previous mine for ``cmd``'s target is still alive.

    The PID file format is ``{pid} {unix_timestamp}`` (timestamp added in
    #1552 to detect wedged subprocesses).  Old-format files (bare ``{pid}``)
    use the PID file's mtime as the approximate start time so a still-running
    pre-upgrade mine is not immediately misclassified as stale.

    A process is considered stale (and this function returns False) when:
    - the PID is dead, OR
    - the configured mine timeout is > 0 AND the process has been running
      longer than the timeout.
    """
    pid_file = _pid_file_for_cmd(cmd)
    try:
        recorded = pid_file.read_text().strip()
    except OSError:
        return False
    if not recorded:
        return False
    parts = recorded.split(None, 1)
    if not parts[0].isdigit():
        return False
    pid = int(parts[0])
    if not _pid_alive(pid):
        return False
    timeout_secs = _mine_slot_timeout_secs()
    if timeout_secs > 0:
        if len(parts) > 1 and parts[1]:
            try:
                start_ts = float(parts[1])
            except ValueError:
                return False
        else:
            try:
                start_ts = pid_file.stat().st_mtime
            except OSError:
                return True
        if time.time() - start_ts > timeout_secs:
            return False
    return True


def _create_mine_slot_with_placeholder(pid_file: Path) -> Path:
    """Atomically create a mine PID slot and write this hook PID into it.

    The slot body is ``{pid} {unix_timestamp}`` so that stale-by-age
    detection in ``_mine_already_running`` can determine how long the
    recorded process has been running (#1552).
    """
    fd = os.open(str(pid_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="ascii") as f:
            f.write(f"{os.getpid()} {int(time.time())}")
    except OSError:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            pid_file.unlink()
        except OSError:
            pass
        raise
    return pid_file


def _claim_mine_slot(cmd: list[str]) -> Optional[Path]:
    """Atomically reserve the per-target PID slot for ``cmd``.

    Returns the slot path on success, or ``None`` if the target is
    already being mined by a live process. The reservation is done via
    ``O_CREAT | O_EXCL`` so two simultaneous hook fires can never both
    pass the check; one wins, the other returns None.

    A stale slot (file exists but the recorded PID is dead) is reclaimed
    transparently — orphan miners that crashed without cleanup do not
    block future hook fires forever.
    """
    pid_file = _pid_file_for_cmd(cmd)
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        return _create_mine_slot_with_placeholder(pid_file)
    except FileExistsError:
        pass

    # Slot exists. If the holder is alive, defer.
    if _mine_already_running(cmd):
        return None

    # Stale entry; reclaim. The unlink+create is racy against another hook
    # firing right now, but the second create's O_EXCL will fail and that
    # caller will see the live PID via the next round.
    try:
        pid_file.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        return None

    try:
        return _create_mine_slot_with_placeholder(pid_file)
    except FileExistsError:
        return None


def _spawn_mine(cmd: list, pid_file: Optional[Path] = None) -> bool:
    """Spawn a mine subprocess if no live mine is already targeting it.

    The PID slot is claimed atomically *before* the spawn, so two near-
    simultaneous hook fires can't both proceed — the second sees the
    claimed slot and silently skips. The spawned process inherits a
    ``MEMPALACE_MINE_PID_FILE`` env var so its cleanup hook can remove
    the slot on exit without scanning the directory.

    ``pid_file`` is a slot the caller already claimed with
    ``_claim_mine_slot``; the spawn then runs in it. On a spawn failure
    that slot stays the caller's to release, after its own cleanup.

    Returns True when the target's work is in flight after the call —
    either this call spawned it, or a live mine already held the slot.
    Callers use this to advance throttling markers (#2403 defect 4):
    "already running" must count as dispatched, or every hook fire
    during a long mine re-arms itself.
    """
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    log_path = STATE_DIR / "hook.log"
    claimed_here = pid_file is None
    if claimed_here:
        pid_file = _claim_mine_slot(cmd)
    if pid_file is None:
        _log(f"Skipping mine: target already running ({' '.join(cmd[-3:])})")
        return True
    child_env = os.environ.copy()
    child_env[_MINE_PID_FILE_ENV] = str(pid_file)
    with open(log_path, "a") as log_f:
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=log_f,
                stderr=log_f,
                env=child_env,
                **_detached_popen_kwargs(),
            )
        except OSError:
            # Spawn failed; release the slot we just claimed so the next
            # hook fire can try again rather than skipping forever.
            if claimed_here:
                try:
                    pid_file.unlink()
                except OSError:
                    pass
            raise
    try:
        pid_file.write_text(f"{proc.pid} {int(time.time())}")
    except OSError:
        pass
    return True


def _hooks_daemon_enabled() -> bool:
    """Legacy compatibility helper for the pre-policy hook setting.

    New hook write paths use ``resolve_write_routing("hooks")``. This
    helper remains for callers/tests that still inspect ``hooks.daemon``.
    """
    try:
        return MempalaceConfig().hook_use_daemon is True
    except Exception:
        return False


def _daemon_mine_dedupe_key(source: str, mode: str) -> str:
    try:
        source_key = str(Path(source).expanduser().resolve())
    except OSError:
        source_key = str(Path(source).expanduser())
    return f"hook:mine:{mode}:{source_key}"


def _daemon_available() -> bool:
    """True iff a daemon is already running for the configured palace.

    This is a fast localhost health check, not a spawn: the hook time budget
    forbids cold-starting a long-lived daemon. ``prefer`` may fall back to the
    direct path when this returns false; ``require`` must block the write.
    """
    from .daemon import HOOK_PROBE_TIMEOUT, get_client_if_running

    try:
        return (
            get_client_if_running(MempalaceConfig().palace_path, health_timeout=HOOK_PROBE_TIMEOUT)
            is not None
        )
    except Exception:
        return False


@dataclass(frozen=True)
class HookWriteRouting:
    """One hook invocation's resolved routing state."""

    decision: Optional[WriteRoutingDecision]
    source: str
    error: Optional[str] = None

    @property
    def use_daemon(self) -> bool:
        return self.decision is not None and self.decision.use_daemon

    @property
    def blocked(self) -> bool:
        return self.error is not None or (self.decision is not None and self.decision.blocked)

    @property
    def notice(self) -> str:
        if self.error is not None:
            return (
                "MemPalace hook writes were skipped because write-routing "
                f"configuration is invalid: {self.error}. No direct ChromaDB "
                "fallback was attempted."
            )
        if self.blocked:
            return (
                "MemPalace hook writes were skipped because routing is set to "
                "'require' but the local daemon is unavailable. Start it with "
                "`mempalace daemon start`; no direct ChromaDB fallback was attempted."
            )
        return ""


_HOOK_WRITE_ROUTING_CONTEXT = ContextVar(
    "mempalace_hook_write_routing",
    default=None,
)


def _resolve_configured_hook_policy() -> ResolvedWriteRoutingPolicy:
    """Resolve the new policy, with legacy-object compatibility."""

    config = MempalaceConfig()
    resolver = getattr(config, "resolve_write_routing", None)
    if callable(resolver):
        resolved = resolver("hooks")
        if isinstance(resolved, ResolvedWriteRoutingPolicy):
            return resolved

    # Compatibility for older/custom config objects and existing tests that
    # expose only the pre-policy ``hook_use_daemon`` property.
    policy = (
        WriteRoutingPolicy.PREFER
        if getattr(config, "hook_use_daemon", False) is True
        else WriteRoutingPolicy.DIRECT
    )
    return ResolvedWriteRoutingPolicy(
        policy=policy,
        source="legacy hook_use_daemon",
    )


def _compute_hook_write_routing() -> HookWriteRouting:
    """Resolve hook policy and probe daemon liveness at most once."""

    try:
        resolved = _resolve_configured_hook_policy()
    except WriteRoutingError as exc:
        routing = HookWriteRouting(
            decision=None,
            source="configuration-error",
            error=str(exc),
        )
        _log(routing.notice)
        return routing
    except Exception as exc:
        # Preserve the historical save-on-config-read-failure behavior. An
        # explicitly invalid routing value raises WriteRoutingError above and
        # fails closed; an unrelated config I/O/runtime failure falls back to
        # direct so a final checkpoint is not silently lost.
        _log(f"WARNING: could not resolve hook write routing: {exc}; defaulting to direct")
        resolved = ResolvedWriteRoutingPolicy(
            policy=WriteRoutingPolicy.DIRECT,
            source="config-unavailable fallback",
        )

    daemon_available = False
    if resolved.policy is not WriteRoutingPolicy.DIRECT:
        daemon_available = _daemon_available()

    decision = choose_write_route(
        resolved.policy,
        daemon_available=daemon_available,
        daemon_can_start=False,
    )
    routing = HookWriteRouting(
        decision=decision,
        source=resolved.source,
    )

    if decision.policy is not WriteRoutingPolicy.DIRECT:
        _log(
            "Hook write routing: "
            f"policy={decision.policy.value} source={resolved.source} "
            f"target={decision.target.value} reason={decision.reason}"
        )

    return routing


def _current_hook_write_routing() -> HookWriteRouting:
    routing = _HOOK_WRITE_ROUTING_CONTEXT.get()
    if routing is not None:
        return routing
    return _compute_hook_write_routing()


@contextmanager
def _hook_write_routing_context():
    """Share one policy resolution and one daemon probe across a hook fire."""

    routing = _compute_hook_write_routing()
    token = _HOOK_WRITE_ROUTING_CONTEXT.set(routing)
    try:
        yield routing
    finally:
        _HOOK_WRITE_ROUTING_CONTEXT.reset(token)


def _log_hook_write_blocked(routing: HookWriteRouting, operation: str) -> None:
    _log(f"{routing.notice} Operation skipped: {operation}.")


def _blocked_hook_output(routing: HookWriteRouting) -> dict:
    return {"systemMessage": routing.notice}


def _submit_daemon_job(
    kind: str,
    payload: dict,
    *,
    dedupe_key: str = None,
    priority: int = 0,
    wait: bool = False,
    timeout: float = 60.0,
):
    """Submit to an already-running daemon. Never auto-starts (see _daemon_available).

    Raises DaemonError on a real failure (job rejected, timeout, daemon died
    mid-submit). Callers must NOT fall back to the direct path on such errors —
    the daemon may already have accepted the job, and re-running it would
    duplicate verbatim content. Only an absent daemon (handled by the caller's
    _daemon_available() precheck) should fall back.
    """
    from .daemon import submit_job

    palace_path = MempalaceConfig().palace_path
    return submit_job(
        kind,
        payload,
        palace_path=palace_path,
        dedupe_key=dedupe_key,
        priority=priority,
        wait=wait,
        auto_start=False,
        timeout=timeout,
        # A job refused the palace lock is deferred, not failed (#2014), so it
        # is never terminal while the holder lives. The waiting callers below
        # wait on purpose, but a parked job cannot reach the state they wait
        # for: they would burn the whole timeout and then report a failure that
        # did not happen. Take the parked job back instead; the daemon still
        # runs it once the lock frees.
        stop_on_lock_deferral=True,
    )


def _job_deferred_by_lock(job: dict) -> bool:
    """True when the daemon parked this job behind the palace write lock.

    Imported lazily like ``submit_job`` above: only callers that actually reach
    the daemon pay for the module, and by this point it is already loaded.
    """
    from .daemon import job_deferred_by_lock

    return job_deferred_by_lock(job)


def _lock_deferral_reason(job: dict) -> str:
    """Operator-facing reason a job is parked, for the hook log."""
    reason = (job.get("error") or {}).get("message") or "the palace write lock is held"
    return f"{reason} (job {job.get('id')} stays queued and runs when the holder exits)"


def _maybe_auto_ingest():
    """Background-mine MEMPAL_DIR (project files) if set.

    Transcript convos are ingested separately via ``_ingest_transcript``
    in the hook handlers — this function does not handle them, to avoid
    asymmetric interpreter handling and PID-file overwrite when both
    targets fire from a single hook call (#1231 review).

    Per-target dedup is done by ``_spawn_mine`` itself: each (dir, mode)
    target gets its own PID slot, so distinct targets never block each
    other but a re-fire of the same target while the previous one is
    still running is silently skipped.
    """
    targets = _get_mine_targets()
    if not targets:
        return

    routing = _current_hook_write_routing()
    if routing.blocked:
        _log_hook_write_blocked(routing, "project auto-ingest")
        return

    for mine_dir, mode in targets:
        try:
            if routing.use_daemon:
                try:
                    _submit_daemon_job(
                        "mine",
                        {"source": mine_dir, "mode": mode, "agent": "mempalace"},
                        dedupe_key=_daemon_mine_dedupe_key(mine_dir, mode),
                        wait=False,
                    )
                except Exception as exc:
                    # Daemon accepted context — don't fall back (would double-mine).
                    _log(f"Daemon mine submission failed: {exc}")
                continue
            _spawn_mine([_mempalace_python(), "-m", "mempalace", "mine", mine_dir, "--mode", mode])
        except OSError:
            pass
        except Exception as exc:
            # Non-daemon spawn path failed. Hooks must never crash the user's
            # shell — log and continue. Do not label this a daemon failure: the
            # daemon block above handles its own errors with its own message.
            _log(f"mine hook failed: {exc}")


def _mine_sync():
    """Synchronously mine MEMPAL_DIR (precompact path).

    Transcript convos are ingested separately via ``_ingest_transcript``
    in ``hook_precompact`` — keeping them out of this function avoids
    timeout stacking against the harness 30s ceiling (#1231 review).
    """
    targets = _get_mine_targets()
    if not targets:
        return

    routing = _current_hook_write_routing()
    if routing.blocked:
        _log_hook_write_blocked(routing, "synchronous project mine")
        return

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    log_path = STATE_DIR / "hook.log"
    for mine_dir, mode in targets:
        try:
            if routing.use_daemon:
                try:
                    job = _submit_daemon_job(
                        "mine",
                        {"source": mine_dir, "mode": mode, "agent": "mempalace"},
                        dedupe_key=_daemon_mine_dedupe_key(mine_dir, mode),
                        wait=True,
                        timeout=60,
                    )
                    result = job.get("result") or {}
                    if _job_deferred_by_lock(job):
                        # Parked behind the palace lock, not failed: the daemon
                        # runs it once the holder exits. Saying "failed" here
                        # would be the false report #2014 is about.
                        _log(f"Daemon sync mine deferred: {_lock_deferral_reason(job)}")
                    elif job.get("state") != "succeeded" or not result.get("success", True):
                        _log(f"Daemon sync mine failed: {result.get('error', job.get('error'))}")
                except Exception as exc:
                    # Daemon accepted context — don't fall back (would double-mine).
                    _log(f"Daemon sync mine submission failed: {exc}")
                continue
            with open(log_path, "a") as log_f:
                subprocess.run(
                    [
                        _mempalace_python(),
                        "-m",
                        "mempalace",
                        "mine",
                        mine_dir,
                        "--mode",
                        mode,
                    ],
                    stdout=log_f,
                    stderr=log_f,
                    timeout=60,
                    # Windows: hide the conhost window this sync mine would
                    # otherwise flash on every fire. Mirrors the async paths
                    # (_spawn_mine / _desktop_toast) via _detached_popen_kwargs().
                    # 0 is a no-op off-Windows.
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
        except (OSError, subprocess.TimeoutExpired):
            pass
        except Exception as exc:
            # Non-daemon sync spawn path failed. Hooks must never crash the
            # user's shell — log and continue (not a daemon failure; the daemon
            # block above handles its own errors).
            _log(f"mine hook failed: {exc}")


def _desktop_toast(body: str, title: str = "MemPalace"):
    """Send a desktop notification via notify-send. Fails silently."""
    try:
        subprocess.Popen(
            ["notify-send", "--app-name=MemPalace", "--icon=brain", title, body],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **_detached_popen_kwargs(),
        )
    except OSError:
        pass


#: Markers of harness-injected text that lands in the transcript with
#: ``role: "user"`` but was never typed by the user. A message opening with
#: any of them is skipped when composing the checkpoint's ``recent:`` line,
#: which otherwise fills with the same boilerplate in every session instead of
#: what the session was about. Literal substrings, deliberately: the wrappers
#: are fixed strings and a regex would cost more for no gain in the hook budget.
_HARNESS_BOILERPLATE_MARKERS = (
    "<command-message>",  # slash-command expansion
    "<command-name>",  # slash-command name, when it leads
    "<command-args>",  # slash-command arguments
    "<system-reminder>",  # injected reminders
    "<local-command-caveat>",  # local command output caveat block
    "<local-command-stdout>",  # local command output body
    "<task-notification>",  # background task completion notices
    "[SYSTEM NOTIFICATION",  # unbracketed notification banner
    "[Request interrupted by user",  # interruption record, carries no topic
    "[Image:",  # pasted-image placeholder, no words to summarize
    "Base directory for this skill:",  # skill preamble
)


def _is_harness_boilerplate(text: str) -> bool:
    """True when a ``role: user`` message is harness injection, not user words.

    Anchored at the opening of the message, after leading whitespace. Position
    is the whole discriminator: the harness emits a wrapper *as* the message,
    so an injection always opens one, while a wrapper appearing later is a
    human quoting the tooling. Matching anywhere in the body discarded real
    messages over text further in than the checkpoint ever keeps: someone
    writing "its events arrive as ``<task-notification>`` messages and wake the
    loop" thousands of characters into a design note lost the whole note, even
    though the leading 200 characters :func:`_extract_recent_messages` stores
    were pure prose.

    A bounded leading *window* was tried before the anchor and is not enough. A
    quote inside the first 200 characters is still a quote, and a window turns
    the rule into a tunable with a false-positive rate attached to its size.
    ``startswith`` has no such knob. Measured over 4,778 real ``role: "user"``
    text messages, the two agree on every message, so the anchor gives up no
    recall for the knob it removes.
    """
    return text.lstrip().startswith(_HARNESS_BOILERPLATE_MARKERS)


def _extract_recent_messages(transcript_path: str, count: int = _RECENT_MSG_COUNT) -> list[str]:
    """Extract the last N user messages from a JSONL transcript.

    Harness-injected messages are skipped (see
    :data:`_HARNESS_BOILERPLATE_MARKERS`) so the checkpoint summarizes the
    conversation rather than the tooling around it.
    """
    path = Path(transcript_path).expanduser()
    if not path.is_file():
        return []
    messages = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    # Claude Code format
                    msg = entry.get("message") or entry.get("event_message") or {}
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        content = msg.get("content", "")
                        if isinstance(content, list):
                            content = " ".join(
                                b.get("text", "") for b in content if isinstance(b, dict)
                            )
                        if not isinstance(content, str) or not content.strip():
                            continue
                        if _is_harness_boilerplate(content):
                            continue
                        messages.append(content.strip()[:200])
                    # Codex CLI format
                    elif entry.get("type") == "event_msg":
                        payload = entry.get("payload", {})
                        if isinstance(payload, dict) and payload.get("type") == "user_message":
                            text = payload.get("message", "")
                            if isinstance(text, str) and text.strip():
                                if not _is_harness_boilerplate(text):
                                    messages.append(text.strip()[:200])
                except (json.JSONDecodeError, AttributeError):
                    pass
    except OSError:
        return []
    return messages[-count:]


# ── Incremental transcript scan for the Stop hook ────────────────────────
#
# ``hook_stop`` needs two things from the transcript: the exchange count
# (:func:`_count_human_messages`) and the recent messages
# (:func:`_extract_recent_messages`). Each of those parses the whole file, a
# transcript reaches gigabytes, and the hook is killed 30 s after it starts
# (``"timeout": 30`` in ``.claude-plugin/hooks/hooks.json``). The scan below
# reads only the bytes appended since the last Stop and returns the same two
# answers in one pass. The two functions above are left alone: they are the
# reference the scan is tested against, and its fallback.

#: Seconds one Stop may spend scanning. The first scan of a multi-gigabyte
#: transcript does not fit in one hook run; when the box runs out the scan
#: saves how far it got and the next Stop carries on from there, so it is
#: never killed half-way with nothing kept.
_SCAN_TIME_BOX_S = 10.0
#: Leading bytes hashed to recognise the file a saved offset belongs to.
_SCAN_FINGERPRINT_BYTES = 4096
_SCAN_STATE_VERSION = 1


@dataclass
class _TranscriptScan:
    """What the Stop hook reads from a transcript.

    ``count`` and ``recent`` equal ``_count_human_messages`` and
    ``_extract_recent_messages`` for the same bytes when ``complete`` is true.
    When it is false the time box ran out first: the numbers are partial and
    must not be acted on. ``offset`` of ``size`` bytes are consumed.
    """

    count: int
    recent: list
    complete: bool = True
    offset: int = 0
    size: int = 0


def _scan_state_path(path: Path) -> Path:
    """Where the scan keeps its place for one transcript, keyed by resolved path.

    Keyed by path and not by session id, so a resumed session finds the
    offset its earlier Stops reached instead of rescanning the whole file.
    """
    digest = hashlib.sha256(os.fsencode(str(path))).hexdigest()[:24]
    return STATE_DIR / f"scan_{digest}.json"


def _load_scan_state(state_file: Path) -> Optional[dict]:
    """The saved scan state, or None when there is none or it cannot be trusted.

    A missing, torn or wrong-shaped file is not an error: the scan starts
    again at byte zero and writes a good one. Any other ``OSError`` is raised,
    which sends :func:`_scan_transcript` to the full parse.
    """
    try:
        with open(state_file, encoding="utf-8") as f:
            state = json.load(f)
    except FileNotFoundError:
        return None
    except ValueError:  # bad JSON, or bytes that are not UTF-8
        return None
    if not isinstance(state, dict) or state.get("v") != _SCAN_STATE_VERSION:
        return None
    offset, count, recent = state.get("offset"), state.get("count"), state.get("recent")
    trusted = (
        type(offset) is int
        and offset >= 0
        and type(count) is int
        and count >= 0
        and isinstance(recent, list)
        and len(recent) <= _RECENT_MSG_COUNT
        and all(isinstance(message, str) for message in recent)
        and isinstance(state.get("fp"), str)
        and state.get("fp_len") == min(offset, _SCAN_FINGERPRINT_BYTES)
    )
    return state if trusted else None


def _save_scan_state(state_file: Path, state: dict) -> None:
    """Write the scan state whole or not at all: a temp file, then a rename."""
    state_file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=state_file.name + ".", suffix=".tmp", dir=str(state_file.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f)
        os.replace(tmp_name, state_file)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _scan_line(line: str) -> tuple:
    """What one transcript line adds: ``(exchanges, recent message or None)``.

    The two halves repeat the loop bodies of :func:`_count_human_messages` and
    :func:`_extract_recent_messages` rule for rule, and
    ``tests/test_stop_hook_incremental.py`` holds the three equal. A rule
    changed there must be changed here.
    """
    try:
        entry = json.loads(line)
    except json.JSONDecodeError:
        return 0, None

    counted = 0
    try:
        msg = entry.get("message", {})
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content", "")
            is_command = False
            if isinstance(content, str):
                is_command = "<command-message>" in content
            elif isinstance(content, list):
                text = " ".join(b.get("text", "") for b in content if isinstance(b, dict))
                is_command = "<command-message>" in text
            if not is_command:
                counted = 1
        elif entry.get("type") == "event_msg":
            payload = entry.get("payload", {})
            if isinstance(payload, dict) and payload.get("type") == "user_message":
                msg_text = payload.get("message", "")
                if isinstance(msg_text, str) and "<command-message>" not in msg_text:
                    counted = 1
    except AttributeError:
        pass

    recent = None
    try:
        msg = entry.get("message") or entry.get("event_message") or {}
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(b.get("text", "") for b in content if isinstance(b, dict))
            if isinstance(content, str) and content.strip():
                if not _is_harness_boilerplate(content):
                    recent = content.strip()[:200]
        elif entry.get("type") == "event_msg":
            payload = entry.get("payload", {})
            if isinstance(payload, dict) and payload.get("type") == "user_message":
                text = payload.get("message", "")
                if isinstance(text, str) and text.strip():
                    if not _is_harness_boilerplate(text):
                        recent = text.strip()[:200]
    except AttributeError:
        pass
    return counted, recent


def _scan_transcript_incremental(path: Path) -> _TranscriptScan:
    """Read the bytes appended since the last Stop. See :func:`_scan_transcript`."""
    deadline = time.monotonic() + _SCAN_TIME_BOX_S
    state_file = _scan_state_path(path)
    saved = _load_scan_state(state_file)
    offset, count, recent = 0, 0, []
    resumed = False
    complete = True
    tail = b""
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        # Carry on from the saved offset only when this is still the file it
        # was taken from: not shorter, the same leading bytes, and the offset
        # still sitting just after a newline. Otherwise start again at zero.
        # A file swapped for one with the same first bytes whose lines happen
        # to break at the same offset is not noticed. A Claude Code transcript
        # opens with its own session id, so that takes a deliberate copy.
        if saved is not None and saved["offset"] <= size:
            head = f.read(saved["fp_len"])
            f.seek(max(saved["offset"] - 1, 0))
            at_line_start = saved["offset"] == 0 or f.read(1) == b"\n"
            if at_line_start and hashlib.sha256(head).hexdigest() == saved["fp"]:
                offset, count, recent = saved["offset"], saved["count"], list(saved["recent"])
                resumed = True
        f.seek(offset)
        # Lines end at the newline byte and are decoded as UTF-8 with
        # errors="replace", which is what the reference functions' text-mode
        # read gives for a real transcript: every JSONL writer ends a line with
        # "\n", and "\r\n" parses the same because JSON ignores the trailing
        # "\r". Only a lone "\r" differs: text mode breaks the line there, this
        # read does not, so two records joined by a bare carriage return count
        # as two there and as one unparsable line (nothing) here.
        for raw in f:
            if not raw.endswith(b"\n"):
                tail = raw  # the last line has no newline yet: not consumed
                break
            offset += len(raw)
            added, message = _scan_line(raw.decode("utf-8", errors="replace"))
            count += added
            if message is not None:
                recent.append(message)
                del recent[:-_RECENT_MSG_COUNT]
            # Checked after a line, never before the first: every Stop moves on.
            if time.monotonic() >= deadline:
                complete = offset >= size
                break
        fp_len = min(offset, _SCAN_FINGERPRINT_BYTES)
        if resumed and saved["fp_len"] == fp_len:
            fingerprint = saved["fp"]
        else:
            f.seek(0)
            fingerprint = hashlib.sha256(f.read(fp_len)).hexdigest()

    state = {
        "v": _SCAN_STATE_VERSION,
        "path": str(path),
        "offset": offset,
        "count": count,
        "recent": recent,
        "fp": fingerprint,
        "fp_len": fp_len,
    }
    if state != saved:
        try:
            _save_scan_state(state_file, state)
        except OSError as exc:
            if not complete:
                # Progress that cannot be kept would be redone on every Stop
                # and never finish. The full parse is what the hook did before.
                raise
            _log(f"Transcript scan state not saved ({exc}); the next Stop reads the file again")

    if complete and tail:
        # The full parse counts a last line with no newline when it is valid
        # JSON, so the answer includes it. The saved state does not: the line
        # may still be growing, and the next Stop reads it again from `offset`.
        added, message = _scan_line(tail.decode("utf-8", errors="replace"))
        count += added
        if message is not None:
            recent = (recent + [message])[-_RECENT_MSG_COUNT:]
    return _TranscriptScan(count, recent, complete, offset, size)


#: Bytes read per step when reading a transcript backwards from its end.
_RECENT_TAIL_CHUNK = 1 << 20
#: How far back from the end the tail read goes for the recent messages. The
#: last 30 user messages sit far inside this in a real session; a transcript
#: whose last 256 MiB hold fewer gets only the ones found there.
_RECENT_TAIL_MAX_BYTES = 256 << 20


def _extract_recent_messages_tail(
    transcript_path: str, count: int = _RECENT_MSG_COUNT
) -> list[str]:
    """The last ``count`` user messages, read backwards from the end of the file.

    Returns what :func:`_extract_recent_messages` returns, without parsing the
    whole transcript: SessionEnd and PreCompact use it (sysop #373), and a
    whole parse of a 3 GB transcript took about as long as SessionEnd's 10 s
    limit. Lines are judged by :func:`_scan_line`, which the incremental scan's
    tests hold equal to the full parse; the one known difference, a lone
    carriage return between two records, is the scan's too. It reads at most
    ``_RECENT_TAIL_MAX_BYTES`` from the end.
    """
    path = Path(transcript_path).expanduser()
    if count <= 0 or not path.is_file():
        return []
    found: list[str] = []  # newest first
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        with open(fd, "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                return []
            pos = f.seek(0, os.SEEK_END)
            budget = _RECENT_TAIL_MAX_BYTES
            carry = b""  # the start of a line cut by the step boundary
            while pos > 0 and budget > 0 and len(found) < count:
                step = min(_RECENT_TAIL_CHUNK, pos, budget)
                pos -= step
                budget -= step
                f.seek(pos)
                lines = (f.read(step) + carry).split(b"\n")
                # lines[0] may continue further back, unless this is the file start
                carry = lines.pop(0) if pos > 0 else b""
                for raw in reversed(lines):
                    message = _scan_line(raw.decode("utf-8", errors="replace"))[1]
                    if message is not None:
                        found.append(message)
                        if len(found) >= count:
                            break
    except OSError:
        return []
    found.reverse()
    return found


def _scan_transcript(transcript_path: str) -> _TranscriptScan:
    """Exchange count and recent messages for the Stop hook, from new bytes only.

    One pass over what the transcript gained since the last Stop gives both
    answers: ``count`` equals :func:`_count_human_messages` and ``recent``
    equals :func:`_extract_recent_messages`. The place reached is kept per
    transcript in ``STATE_DIR``.

    The pass is time-boxed (:data:`_SCAN_TIME_BOX_S`). A scan that runs out of
    time returns ``complete=False`` after saving its progress, and the caller
    must not save on those partial numbers. A finished scan is exact.

    Any error on this path falls back to the two full-parse functions, so the
    worst case is what the hook did before.
    """
    path = _validate_transcript_path(transcript_path)
    if path is None:
        if transcript_path:
            _log(f"WARNING: transcript_path rejected by validator: {transcript_path!r}")
        return _TranscriptScan(0, [])
    # A FIFO or a device node is never opened: the open would block the hook.
    if not path.is_file():
        return _TranscriptScan(0, [])
    try:
        return _scan_transcript_incremental(path)
    except Exception as exc:
        _log(f"Incremental transcript scan failed ({exc!r}); falling back to a full parse")
        return _TranscriptScan(
            _count_human_messages(transcript_path), _extract_recent_messages(transcript_path)
        )


_THEME_STOPWORDS = frozenset(
    "the a an and or but in on at to for of is it i me my you your we our "
    "this that with from by was were be been are not no yes can do did dont "
    "will would should could have has had lets let just also like so if then "
    "ok okay sure yeah hey hi here there what when where how why which some "
    "all any each every about into out up down over after before between "
    "get got make made need want use used using check look see run try "
    "know think right now still already really very much more most too "
    "file files code one two new first last next thing things way well".split()
)


def _extract_themes(messages: list[str], max_themes: int = 3) -> list[str]:
    """Pull 2-3 distinctive topic words from recent messages.

    Note: stopword list is English-only; non-English corpora will produce noisy themes.
    """
    from collections import Counter

    words: Counter[str] = Counter()
    for msg in messages:
        for word in msg.lower().split():
            # Strip punctuation, keep words 4+ chars
            clean = word.strip(".,;:!?\"'`()[]{}#<>/\\-_=+@$%^&*~")
            if len(clean) >= 4 and clean not in _THEME_STOPWORDS and clean.isalpha():
                words[clean] += 1
    return [w for w, _ in words.most_common(max_themes)]


# A long-lived hub (``mempalace serve``) holds the palace writer lease for its
# whole lifetime, so an in-process write from a hook is refused on every machine
# running one — which is the documented shared-brain setup. The transcript mine
# already survives that (it spawns the CLI, and ``cli._forward_mine_to_hub``
# hands the job to the hub); the diary checkpoint did not, so on a hub machine
# hooks archived the entire transcript and lost the one compressed entry that
# continuity actually reads back. Shares the CLI forwarder's kill switch.
_HUB_FORWARD_ENV = "MEMPALACE_HUB_FORWARD"
_HUB_HEALTH_TIMEOUT_S = 2.0
_HUB_DIARY_TIMEOUT_S = 60.0
#: A hub wait is never cut below this, so a late save still gets one real try.
_HUB_DIARY_MIN_TIMEOUT_S = 1.0


def _forward_diary_to_hub(
    agent_name: str, entry: str, topic: str, wing: str, timeout: Optional[float] = None
):
    """File one diary checkpoint inside the palace hub, if a live one serves us.

    Returns True when the hub filed it, False when there is no usable hub
    (the caller then writes in-process, as before), and None when the hub
    answered but the write failed — the entry may already be filed, so the
    caller must not retry locally.

    ``timeout`` bounds the whole exchange, health probe included, for a caller
    with a deadline of its own. Without it the probe and the write keep their
    fixed waits.
    """
    import urllib.error
    import urllib.request

    from . import server_registry

    if os.environ.get(_HUB_FORWARD_ENV, "").strip().lower() in {"0", "false", "no", "off"}:
        return False
    started = time.monotonic()
    try:
        palace_path = MempalaceConfig().palace_path
        info = server_registry.read_live_serverinfo(palace_path)
        if not info or info.get("read_only") or info.get("pid") == os.getpid():
            return False
        base_url = server_registry.client_base_url(info)
        headers = {"Content-Type": "application/json"}
        token = server_registry.load_server_token(palace_path)
    except Exception as exc:
        _log(f"Hub discovery failed ({exc}); writing diary checkpoint directly")
        return False
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        health = urllib.request.Request(f"{base_url}/healthz", headers=headers)
        health_timeout = _HUB_HEALTH_TIMEOUT_S
        if timeout is not None:
            health_timeout = min(health_timeout, timeout)
        with urllib.request.urlopen(health, timeout=health_timeout) as resp:
            if resp.status != 200:
                return False
    except (urllib.error.URLError, OSError, ValueError):
        return False

    body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "mempalace_diary_write",
                "arguments": {
                    "agent_name": agent_name,
                    "entry": entry,
                    "topic": topic,
                    "wing": wing,
                },
            },
        },
        ensure_ascii=False,
    ).encode("utf-8")

    write_timeout = _HUB_DIARY_TIMEOUT_S
    if timeout is not None:
        # What the discovery and the health probe used comes out of the same allowance.
        write_timeout = max(_HUB_DIARY_MIN_TIMEOUT_S, timeout - (time.monotonic() - started))
    try:
        request = urllib.request.Request(f"{base_url}/mcp", data=body, headers=headers)
        with urllib.request.urlopen(request, timeout=write_timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        _log(f"Hub rejected diary checkpoint ({exc.code} {exc.reason})")
        return None
    except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
        # Never fall back here: the hub may have filed it already, and a
        # second write would duplicate verbatim content.
        _log(f"Hub at {base_url} did not complete the diary checkpoint ({exc})")
        return None

    if payload.get("error"):
        _log(f"Hub refused diary checkpoint: {payload['error'].get('message', 'unknown')}")
        return None
    try:
        result = json.loads(payload["result"]["content"][0]["text"])
    except (KeyError, IndexError, TypeError, ValueError):
        _log("Hub returned an unrecognized diary response")
        return None
    if not result.get("success"):
        _log(f"Hub diary checkpoint failed: {result.get('error', 'unknown')}")
        return None
    _log(f"Diary checkpoint saved via hub: {result.get('entry_id', '?')}")
    return True


# The Stop hook hands its diary checkpoint to a detached child instead of
# waiting for the hub. Claude Code kills the hook 30 s after it starts
# (``.claude-plugin/hooks/hooks.json``), so the hook used to cut its hub wait
# to about 22 s, and a slow hub held the end of the reply for that long. The
# child has no such limit: it gives the hub its full wait, then starts the
# mines and moves the save marker. One child per session runs at a time (its
# PID slot), and its payload is never replaced while it runs.


def _diary_checkpoint_path(session_id: str) -> Path:
    return STATE_DIR / f"diary_checkpoint_{_sanitize_session_id(session_id)}.json"


def _package_root() -> str:
    """The folder this hook's ``mempalace`` package was imported from."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _diary_checkpoint_argv(payload_path: Path) -> list:
    # The messages stay in the payload file: they never appear on argv.
    # ``-c`` puts the working directory on sys.path, and the child inherits
    # the session's, so a mempalace checkout there would shadow this copy.
    # The child drops the cwd entries and imports from this hook's package
    # folder, adding it only when it is not already on its path.
    return [
        _mempalace_python(),
        "-c",
        "import sys; root = sys.argv[1]; "
        "sys.path[:] = [p for p in sys.path if p not in ('', '.')]; "
        "root in sys.path or sys.path.insert(0, root); "
        "from mempalace.hooks_cli import run_detached_diary_checkpoint; "
        "run_detached_diary_checkpoint(sys.argv[2])",
        _package_root(),
        str(payload_path),
    ]


def _diary_checkpoint_slot(payload_path: Path) -> list:
    # The slot belongs to the payload file, not to the child's command line,
    # so a changed interpreter or program text still finds a running child.
    return ["diary-checkpoint", str(payload_path)]


def _write_private_json(path: Path, data: dict) -> None:
    """Replace ``path`` with ``data`` in one step, readable only by its owner."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.unlink()
    except FileNotFoundError:
        pass
    fd = os.open(str(tmp), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _release_slot(pid_file: Path) -> None:
    try:
        pid_file.unlink()
    except OSError:
        pass


def _queue_diary_checkpoint(payload: dict) -> str:
    """Start a detached child that files ``payload``.

    Returns ``"queued"`` when a child was started; ``"running"`` when the
    child for this session still holds its slot (its payload is left alone;
    it mines and moves the marker itself); ``"covered"`` when a child moved
    the marker after this Stop read it, so no save is due any more; and
    ``"failed"`` when nothing started.
    """
    exchange_count = payload.get("exchange_count")
    if not isinstance(exchange_count, int) or isinstance(exchange_count, bool):
        _log("Diary checkpoint not queued: no exchange count")
        return "failed"
    session_id = payload["session_id"]
    payload_path = _diary_checkpoint_path(session_id)
    cmd = _diary_checkpoint_argv(payload_path)
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        # The slot is claimed first (O_EXCL): only the Stop that holds it may
        # write the payload and start the child, so a payload is never replaced.
        pid_file = _claim_mine_slot(_diary_checkpoint_slot(payload_path))
    except OSError as exc:
        _log(f"Diary checkpoint not queued: {type(exc).__name__}: {exc}")
        return "failed"
    if pid_file is None:
        _log("Diary checkpoint not queued: this session's last one is still running")
        return "running"
    # A child moves the marker before it frees the slot. Read it again under
    # the slot: one that finished after this Stop read it may cover this save.
    if exchange_count - _read_last_save(session_id) < SAVE_INTERVAL:
        _release_slot(pid_file)
        _log("Diary checkpoint not queued: an earlier checkpoint already covers this Stop")
        return "covered"
    try:
        _write_private_json(payload_path, payload)
    except (OSError, TypeError, ValueError) as exc:
        _release_slot(pid_file)
        _log(f"Diary checkpoint not queued: {type(exc).__name__}: {exc}")
        return "failed"
    try:
        _spawn_mine(cmd, pid_file=pid_file)
    except OSError as exc:
        _log(f"Diary checkpoint not queued: {exc}")
        # The payload goes before the slot: freed first, a retry could claim
        # the slot and write a payload that this cleanup would then delete.
        try:
            payload_path.unlink()
        except OSError:
            pass
        _release_slot(pid_file)
        return "failed"
    _log("Diary checkpoint queued")
    return "queued"


def _read_last_save(session_id: str) -> int:
    try:
        return int((STATE_DIR / f"{session_id}_last_save").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return 0


def _advance_last_save(session_id: str, exchange_count: int) -> None:
    """Move the session's save marker forward to ``exchange_count``, never back."""
    if exchange_count > _read_last_save(session_id):
        try:
            (STATE_DIR / f"{session_id}_last_save").write_text(
                str(exchange_count), encoding="utf-8"
            )
        except OSError:
            pass


def _file_queued_checkpoint(payload) -> None:
    """File one queued Stop checkpoint, then mine, then move the marker."""
    if not isinstance(payload, dict):
        payload = {}
    session_id = payload.get("session_id")
    transcript_path = payload.get("transcript_path")
    recent = payload.get("recent")
    exchange_count = payload.get("exchange_count")
    agent_name = payload.get("agent_name")
    wing = payload.get("wing", "")
    if not (
        isinstance(session_id, str)
        and session_id
        and isinstance(transcript_path, str)
        and transcript_path
        and isinstance(recent, list)
        and recent
        and all(isinstance(message, str) for message in recent)
        and isinstance(exchange_count, int)
        and not isinstance(exchange_count, bool)
        and exchange_count > 0
        and isinstance(agent_name, str)
        and agent_name
        and isinstance(wing, str)
    ):
        _log("Diary checkpoint payload invalid; nothing filed")
        return

    with _hook_write_routing_context() as routing:
        if routing.blocked:
            _log_hook_write_blocked(routing, "queued diary checkpoint")
            return
        result = _save_diary_direct(
            transcript_path,
            session_id,
            wing=wing,
            toast=payload.get("toast") is True,
            agent_name=agent_name,
            recent_messages=recent,
        )
        ingest_dispatched = _ingest_transcript(transcript_path)
        _maybe_auto_ingest()
    # The #2403 rule: move the marker when the checkpoint landed OR the
    # transcript mine is in flight. When nothing succeeded, the next Stop retries.
    if result.get("count", 0) > 0 or ingest_dispatched:
        _advance_last_save(session_id, exchange_count)


def run_detached_diary_checkpoint(payload_path: str) -> None:
    """Child entry: file the queued Stop checkpoint, start the mines, move the marker.

    The mines start only after the diary write, so they never hold the palace
    while that write needs it. The payload and the PID slot go last, so no
    second checkpoint for the session is queued before the marker moves.
    """
    from .miner import _cleanup_mine_pid_file

    path = Path(payload_path)
    try:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            _log(f"Diary checkpoint payload unreadable: {type(exc).__name__}")
            return
        _file_queued_checkpoint(payload)
    finally:
        try:
            path.unlink()
        except OSError:
            pass
        _cleanup_mine_pid_file()


def _save_diary_direct(
    transcript_path: str,
    session_id: str,
    wing: str = "",
    toast: bool = False,
    *,
    agent_name: str,
    recent_messages: Optional[list] = None,
    detach: bool = False,
    exchange_count: Optional[int] = None,
) -> dict:
    """Write a diary checkpoint by calling the tool function directly (no MCP roundtrip).

    The entry is filed under `agent_name` so the agent that later calls
    `mempalace_diary_read(agent_name=...)` discovers it (#1693). If `wing` is
    set, the entry lands in that wing (typically the project wing derived from
    the transcript path); a `diary_read` with an empty wing spans every wing
    the agent wrote to, so project-derived wings stay discoverable.

    Returns {"count": N, "themes": [...]} on success, {"count": 0} on failure.
    A daemon lock deferral also returns {"count": 0}: nothing is filed yet, but
    the entry is queued and the daemon files it once the holder exits, so the
    checkpoint marker is deliberately not advanced.

    ``recent_messages`` hands over messages the caller already read from the
    transcript (the Stop hook's incremental scan), so the file is not parsed a
    second time; without it the last messages are read from the end of the
    transcript here, never the whole file (sysop #373).

    ``detach`` (the Stop hook) hands a direct write to a detached child
    (``run_detached_diary_checkpoint``) instead of waiting for the hub here.
    It then returns {"count": 0, "messages": N, "themes": [...],
    "checkpoint_queued": True}, or {"count": 0, "checkpoint_running": True}
    while this session's last child still runs, or {"count": 0,
    "checkpoint_covered": True} when a finished child already moved the
    marker past this save. In each case a child files the entry, starts the
    mines and moves the save marker, so the caller does none of that itself. The daemon
    route is unchanged.
    """
    if recent_messages is None:
        messages = _extract_recent_messages_tail(transcript_path)
    else:
        messages = recent_messages
    if not messages:
        _log("No recent messages to save")
        return {"count": 0}

    routing = _current_hook_write_routing()
    if routing.blocked:
        _log_hook_write_blocked(routing, "diary checkpoint")
        return {
            "count": 0,
            "routing_blocked": True,
            "routing_message": routing.notice,
        }

    themes = _extract_themes(messages)

    # Build a compressed diary entry from recent conversation
    now = datetime.now()
    topics = "|".join(m[:80] for m in messages[-10:])
    entry = (
        f"CHECKPOINT:{now.strftime('%Y-%m-%d')}|session:{session_id}"
        f"|msgs:{len(messages)}|recent:{topics}"
    )

    try:
        if routing.use_daemon:
            try:
                job = _submit_daemon_job(
                    "diary_write",
                    {
                        "agent_name": agent_name,
                        "entry": entry,
                        "topic": "checkpoint",
                        "wing": wing,
                    },
                    priority=10,
                    wait=True,
                    timeout=30,
                )
            except Exception as exc:
                # Daemon accepted context — don't fall back (would double-write).
                _log(f"Daemon diary checkpoint failed: {exc}")
                return {"count": 0}
            result = job.get("result") or {}
            if job.get("state") == "succeeded" and result.get("success"):
                _log(f"Diary checkpoint saved: {result.get('entry_id', '?')}")
                try:
                    ack_file = STATE_DIR / "last_checkpoint"
                    ack_file.write_text(
                        json.dumps({"msgs": len(messages), "ts": now.isoformat()}),
                        encoding="utf-8",
                    )
                except OSError:
                    pass
                if toast:
                    _desktop_toast(f"Checkpoint saved - {len(messages)} messages archived")
                return {"count": len(messages), "themes": themes}
            if _job_deferred_by_lock(job):
                # Queued behind the palace lock: the entry is held and the daemon
                # files it once the holder exits. Not a failure, and not a reason
                # to re-file it here -- that would duplicate verbatim content.
                _log(f"Daemon diary checkpoint deferred: {_lock_deferral_reason(job)}")
                return {"count": 0}
            _log(f"Daemon diary checkpoint failed: {result.get('error', job.get('error'))}")
            return {"count": 0}

        if detach:
            state = _queue_diary_checkpoint(
                {
                    "session_id": session_id,
                    "transcript_path": transcript_path,
                    "wing": wing,
                    "toast": bool(toast),
                    "agent_name": agent_name,
                    "recent": list(messages),
                    "exchange_count": exchange_count,
                }
            )
            if state == "queued":
                return {
                    "count": 0,
                    "messages": len(messages),
                    "themes": themes,
                    "checkpoint_queued": True,
                }
            if state == "running":
                return {"count": 0, "checkpoint_running": True}
            if state == "covered":
                return {"count": 0, "checkpoint_covered": True}
            return {"count": 0}

        # Prefer the hub: it owns the writer lease, so an in-process write
        # loses to it. No hub means no contention, and we write directly.
        hub_status = _forward_diary_to_hub(agent_name, entry, "checkpoint", wing)
        if hub_status is None:
            return {"count": 0}
        if hub_status:
            try:
                ack_file = STATE_DIR / "last_checkpoint"
                ack_file.write_text(
                    json.dumps({"msgs": len(messages), "ts": now.isoformat()}),
                    encoding="utf-8",
                )
            except OSError:
                pass
            if toast:
                _desktop_toast(f"Checkpoint saved \u2014 {len(messages)} messages archived")
            return {"count": len(messages), "themes": themes}

        from .mcp_server import tool_diary_write

        result = tool_diary_write(
            agent_name=agent_name,
            entry=entry,
            topic="checkpoint",
            wing=wing,
        )
        if result.get("success"):
            _log(f"Diary checkpoint saved: {result.get('entry_id', '?')}")
            # Write state for ack tool to read
            try:
                ack_file = STATE_DIR / "last_checkpoint"
                ack_file.write_text(
                    json.dumps({"msgs": len(messages), "ts": now.isoformat()}),
                    encoding="utf-8",
                )
            except OSError:
                pass
            if toast:
                _desktop_toast(f"Checkpoint saved \u2014 {len(messages)} messages archived")
            return {"count": len(messages), "themes": themes}
        else:
            _log(f"Diary checkpoint failed: {result.get('error', 'unknown')}")
    except Exception as e:
        _log(f"Diary checkpoint error: {e}")
    return {"count": 0}


def _ingest_transcript(transcript_path: str) -> bool:
    """Mine a Claude Code session transcript into the palace as a conversation.

    Returns True when no ingest work is left pending for this transcript —
    the mine was dispatched (spawned, already in flight, or handed to the
    daemon), or ingest is deliberately off (``hooks.mine_transcript``
    false, nothing to mine). Returns False when work exists but could not
    be dispatched (blocked routing, spawn failure), so the caller keeps its
    throttling marker and retries at the next fire (#2403 defect 4).
    """
    path = _validate_transcript_path(transcript_path)
    if path is None:
        return True
    try:
        if not path.is_file() or path.stat().st_size < 100:
            return True
    except OSError:
        return True

    try:
        # Also validates that config loads at all.
        if not MempalaceConfig().hooks_mine_transcript:
            _log("Transcript ingest skipped (hooks.mine_transcript is false)")
            return True
    except Exception:
        return True

    routing = _current_hook_write_routing()
    if routing.blocked:
        _log_hook_write_blocked(routing, "transcript ingest")
        return False

    try:
        if routing.use_daemon:
            try:
                _submit_daemon_job(
                    "mine",
                    {
                        "source": str(path),
                        "mode": "convos",
                        "wing": "sessions",
                        "agent": "mempalace",
                    },
                    dedupe_key=_daemon_mine_dedupe_key(str(path), "convos"),
                    wait=False,
                )
                _log(f"Transcript ingest submitted to daemon: {path.name}")
            except Exception as exc:
                # Daemon accepted context — don't fall back (would double-mine),
                # and count the attempt as dispatched for the same reason: the
                # daemon may hold the job, so an eager local retry loop is the
                # worse failure mode.
                _log(f"Daemon transcript ingest failed: {exc}")
            return True

        # Route through ``_spawn_mine`` so the per-target PID guard kicks
        # in here too — repeated Stop/PreCompact fires for the same
        # transcript should not stack up parallel ingest mines.
        dispatched = _spawn_mine(
            [
                _mempalace_python(),
                "-m",
                "mempalace",
                "mine",
                str(path),
                "--mode",
                "convos",
                "--wing",
                "sessions",
            ]
        )
        _log(f"Transcript ingest started: {path.name}")
        return dispatched
    except OSError:
        return False
    except Exception as exc:
        # Non-daemon ingest spawn path failed. Hooks must never crash the
        # user's shell — log and continue (not a daemon failure; the daemon
        # block above handles its own errors).
        _log(f"transcript ingest hook failed: {exc}")
        return False


SUPPORTED_HARNESSES = {"claude-code", "codex", "dsh"}


def _diary_agent_for_harness(harness: str) -> str:
    """Return the diary ``agent_name`` a session in ``harness`` reads under.

    Stop-hook checkpoints must be filed beside the agent's own entries so
    ``mempalace_diary_read(agent_name=...)`` surfaces them. The old code filed
    them under a fixed ``"session-hook"`` identity that no reader ever queried,
    hiding every checkpoint (#1693). A ``claude-code`` session reads its diary
    as ``"claude"``; every other harness already reads under its own name, so
    returning the harness name keeps a newly supported harness discoverable
    instead of silently invisible again.
    """
    return "claude" if harness == "claude-code" else harness


def _parse_harness_input(data: dict, harness: str) -> dict:
    """Parse stdin JSON according to the harness type."""
    if harness not in SUPPORTED_HARNESSES:
        print(f"Unknown harness: {harness}", file=sys.stderr)
        sys.exit(1)
    return {
        "session_id": _sanitize_session_id(str(data.get("session_id", "unknown"))),
        "stop_hook_active": data.get("stop_hook_active", False),
        "transcript_path": str(data.get("transcript_path", "")),
    }


# Common parent-dir tokens stripped from the encoded folder when no
# explicit ``-Projects-`` segment is present. Order matters: only the
# first match strips. These cover the bulk of Unix layouts; cwd-from-JSONL
# (the primary path) handles the long tail correctly without heuristics.
_ENCODED_PARENT_PREFIXES = (
    "git-",
    "dev-",
    "projects-",
    "Projects-",
    "src-",
    "code-",
    "work-",
    "Documents-",
)


def _safe_wing_slug(name: str) -> str:
    """Normalize a project directory name into a wing slug ``sanitize_name`` accepts.

    Builds on the historical space/hyphen handling: map characters outside
    ``sanitize_name``'s set to ``_`` while keeping ``.`` and ``'`` so existing wings
    for names like ``my.app`` are preserved (renaming a wing would orphan diary
    entries already filed under it), collapse ``..`` which the validator rejects as
    path traversal, trim edge separators it won't accept, and cap the length so
    ``wing_<slug>`` stays within ``sanitize_name``'s 128-character limit. Without
    this a folder containing e.g. a leading ``+`` produced ``wing_+project``, which
    ``sanitize_name`` rejects — silently breaking diary auto-save. Falls back to
    ``sessions`` when a name reduces to nothing (e.g. ``+``).
    """
    slug = name.lower().replace(" ", "_").replace("-", "_")
    slug = re.sub(r"[^\w.']+", "_", slug)
    slug = re.sub(r"\.{2,}", ".", slug)
    slug = slug[:120].strip("_.'")
    return slug or "sessions"


def _wing_from_jsonl_cwd(transcript_path: str) -> Optional[str]:
    """Read ``cwd`` from the first JSONL line that records it.

    Claude Code stores the absolute working directory on most message
    types (tool_use, tool_result, user/assistant turns), but not all
    (e.g. queue-operation lines lack it). Scan up to 200 lines to find
    the first record that includes a non-empty cwd, then derive the
    wing from its leaf path segment. Returns ``None`` if the file is
    unreadable, empty, or contains no cwd.
    """
    try:
        path = Path(transcript_path).expanduser()
        if not path.is_file():
            return None
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if i >= 200:
                    break
                line = line.strip()
                if not line or '"cwd"' not in line:
                    continue
                try:
                    data = json.loads(line)
                except (json.JSONDecodeError, ValueError):
                    continue
                cwd = data.get("cwd")
                if not cwd or not isinstance(cwd, str):
                    continue
                cwd_norm = cwd.replace("\\", "/").rstrip("/")
                if not cwd_norm:
                    continue
                # A cwd inside "<project>/.claude/worktrees/<wt>" (a git
                # worktree) belongs to <project>, not the ephemeral worktree
                # directory -- otherwise every worktree spawns its own wing.
                _wt_marker = "/.claude/worktrees/"
                if _wt_marker in cwd_norm:
                    cwd_norm = cwd_norm.split(_wt_marker, 1)[0]
                project = cwd_norm.rsplit("/", 1)[-1]
                if project:
                    return f"wing_{_safe_wing_slug(project)}"
    except OSError:
        pass
    return None


def _wing_from_transcript_path(transcript_path: str) -> str:
    """Derive a project wing name from a Claude Code transcript path.

    Strategy (in priority order):

    1. PRIMARY — Read ``cwd`` from the JSONL transcript. Claude Code records
       the absolute working directory on most message types, so the project
       name is whatever the leaf path segment of cwd is. This is the
       canonical answer when present.

    2. FALLBACK — Decode the encoded folder under ``.claude/projects/``.
       Claude Code flattens path separators to dashes (``/Users/me/code/foo``
       → ``-Users-me-code-foo``), so the original directory boundaries are
       lost. We strip the platform user-home prefix (``Users-<user>-`` or
       ``home-<user>-``) and one common parent-dir token (``git-``, ``dev-``,
       ``projects-``, etc.), then convert the remaining dashes to
       underscores. Unlike the previous "last token only" heuristic, this
       never silently truncates a hyphenated project folder name like
       ``claude-code``, ``react-native``, or ``customer-portal``.

    3. LEGACY — Match an explicit ``-Projects-<name>`` segment for
       transcripts not under the standard Claude Code projects dir.

    4. DEFAULT — ``wing_sessions``.

    Closes #1410.
    """
    # 1. Primary — cwd from JSONL is the canonical source of truth
    cwd_wing = _wing_from_jsonl_cwd(transcript_path)
    if cwd_wing:
        return cwd_wing

    # Normalize path separators for cross-platform (Windows backslashes)
    normalized = transcript_path.replace("\\", "/")

    # 2. Fallback — encoded project folder under .claude/projects/
    match = re.search(r"/\.claude/projects/-([^/]+)", normalized)
    if match:
        encoded = match.group(1)
        # "<project>/.claude/worktrees/<wt>" flattens to "-<project>--claude-worktrees-<wt>"
        # here; collapse it to <project> like _wing_from_jsonl_cwd already does for cwd,
        # or every worktree spawns its own wing.
        _wt_marker = "-claude-worktrees-"
        if _wt_marker in encoded:
            encoded = encoded.split(_wt_marker, 1)[0]
        # Strip platform user-home prefix so the wing isn't dominated by
        # /Users/<user>/ or /home/<user>/.
        m = re.match(r"(?:Users|home)-[^-]+-(.+)", encoded)
        if m:
            encoded = m.group(1)
        # Strip one common parent-dir token if present, keeping the rest as
        # the project path. Hyphens become underscores to preserve
        # uniqueness for hyphenated project folder names.
        for prefix in _ENCODED_PARENT_PREFIXES:
            if encoded.startswith(prefix):
                encoded = encoded[len(prefix) :]
                break
        return f"wing_{_safe_wing_slug(encoded)}"

    # 3. Legacy — explicit -Projects-<name> segment
    match = re.search(r"-Projects-([^/]+?)(?:/|$)", normalized)
    if match:
        return f"wing_{_safe_wing_slug(match.group(1))}"

    # 4. Default
    return "wing_sessions"


def hook_stop(data: dict, harness: str):
    """Stop hook: block every N messages for auto-save."""
    if not _palace_root_exists():
        _output({})
        return
    parsed = _parse_harness_input(data, harness)
    session_id = parsed["session_id"]
    stop_hook_active = parsed["stop_hook_active"]
    transcript_path = parsed["transcript_path"]

    # Respect auto_save config toggle (clean opt-out)
    if not MempalaceConfig().hooks_auto_save:
        _output({})
        return

    # If already in a block-mode save cycle, let through (infinite-loop prevention).
    # Silent mode saves directly without returning {"decision":"block"}, so there's
    # no loop to prevent — and Claude Code's plugin dispatch sets this flag on every
    # fire after the first, which would otherwise suppress all subsequent auto-saves.
    if str(stop_hook_active).lower() in ("true", "1", "yes"):
        # Safe default: assume silent mode on any config-read failure so saves
        # proceed rather than being silently dropped. Silent mode is the default
        # (v3.3.0+), so if we can't read config, behave as if it's still on.
        silent_guard = True
        try:
            silent_guard = MempalaceConfig().hook_silent_save
        except AttributeError as exc:
            _log(f"WARNING: could not read hook_silent_save: {exc}; defaulting to silent mode")
        if not silent_guard:
            _output({})
            return

    # Count human messages, reading only what the transcript gained since the
    # last Stop. The same pass collects the recent messages a save needs.
    scan = _scan_transcript(transcript_path)
    if not scan.complete:
        # The time box ran out part-way through a large transcript. The scan
        # kept its place and the next Stop carries on; a save now would act on
        # a partial count, so this Stop saves nothing and leaves the marker.
        _log(
            f"Session {session_id}: transcript scan unfinished "
            f"({scan.offset} of {scan.size} bytes read); no save this Stop"
        )
        _output({})
        return
    exchange_count = scan.count

    # Track last save point
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    last_save_file = STATE_DIR / f"{session_id}_last_save"
    last_save = 0
    if last_save_file.is_file():
        try:
            last_save = int(last_save_file.read_text().strip())
        except (ValueError, OSError):
            last_save = 0

    since_last = exchange_count - last_save

    _log(f"Session {session_id}: {exchange_count} exchanges, {since_last} since last save")

    if since_last >= SAVE_INTERVAL and exchange_count > 0:
        with _hook_write_routing_context() as routing:
            if routing.blocked:
                _log_hook_write_blocked(routing, "stop-hook checkpoint")
                _output(_blocked_hook_output(routing))
                return

            _log(f"TRIGGERING SAVE at exchange {exchange_count}")

            # Read hook settings from config
            try:
                config = MempalaceConfig()
                silent = config.hook_silent_save
                toast = config.hook_desktop_toast
            except Exception:
                silent = True
                toast = False

            project_wing = _wing_from_transcript_path(transcript_path)

            if silent:
                # Save directly via Python API — systemMessage renders in terminal
                result = {"count": 0}
                ingest_dispatched = False
                if transcript_path:
                    result = _save_diary_direct(
                        transcript_path,
                        session_id,
                        wing=project_wing,
                        toast=toast,
                        agent_name=_diary_agent_for_harness(harness),
                        recent_messages=scan.recent,
                        detach=True,
                        exchange_count=exchange_count,
                    )
                # A queued checkpoint's child files the diary, then starts the
                # mines and moves the marker; a running child does the same for
                # an earlier Stop, and a covered Stop's save was done by one.
                # None is repeated here, so this hook never waits on the hub
                # (that wait held replies for up to 22 s).
                handed_off = bool(
                    result.get("checkpoint_queued")
                    or result.get("checkpoint_running")
                    or result.get("checkpoint_covered")
                )
                if not handed_off:
                    if transcript_path:
                        ingest_dispatched = _ingest_transcript(transcript_path)
                    _maybe_auto_ingest()
                # Advance the save marker when the diary checkpoint landed OR
                # the transcript ingest is in flight. Gating it on the diary
                # alone (#2403 defect 4) meant a machine whose diary write
                # kept failing — e.g. refused in-process by a hub holding the
                # writer lease — re-fired the unconditional, expensive
                # transcript mine on EVERY subsequent Stop: the mine occupied
                # the write path, which kept the diary failing, which kept
                # re-triggering the mine. Observed live as `TRIGGERING SAVE
                # at exchange 5193` repeating turn after turn on a 75 MB
                # transcript. Only when NOTHING succeeded does the marker
                # stay put for a full retry at the next fire.
                count = result.get("count", 0)
                if count > 0 or ingest_dispatched:
                    try:
                        last_save_file.write_text(str(exchange_count), encoding="utf-8")
                    except OSError:
                        pass
                themes = result.get("themes", [])
                if themes:
                    tag = " \u2014 " + ", ".join(themes)
                else:
                    tag = ""
                if count > 0:
                    _output(
                        {
                            "systemMessage": f"\u2726 {count} memories woven into the palace{tag}",
                        }
                    )
                elif result.get("checkpoint_queued"):
                    queued = result.get("messages", 0)
                    _output(
                        {
                            "systemMessage": (
                                f"\u2726 checkpoint queued \u2014 {queued} messages "
                                f"being woven into the palace{tag}"
                            ),
                        }
                    )
                else:
                    _output({})
            else:
                # Legacy: block and ask Claude to save via MCP tools.
                # Marker advances before confirmed save — best-effort; if Claude
                # fails to save, the checkpoint is lost but won't retry endlessly.
                try:
                    last_save_file.write_text(str(exchange_count), encoding="utf-8")
                except OSError:
                    pass
                if transcript_path:
                    _ingest_transcript(transcript_path)
                _maybe_auto_ingest()
                reason = STOP_BLOCK_REASON + f" Write diary entry to wing={project_wing}."
                _output({"decision": "block", "reason": reason})
    else:
        _output({})


def hook_session_start(data: dict, harness: str):
    """Session start hook: initialize session tracking state."""
    if not _palace_root_exists():
        _output({})
        return
    parsed = _parse_harness_input(data, harness)
    session_id = parsed["session_id"]

    _log(f"SESSION START for session {session_id}")

    # Initialize session state directory
    STATE_DIR.mkdir(parents=True, exist_ok=True)

    # Surface a required-daemon problem at session start instead of waiting
    # until the first save is due. Hooks still never cold-start the daemon.
    with _hook_write_routing_context() as routing:
        if routing.blocked:
            _log_hook_write_blocked(routing, "session-start readiness check")
            _output(_blocked_hook_output(routing))
            return

    # Pass through — no blocking on session start
    _output({})


def _clear_session_last_save(session_id: str) -> None:
    """Drop the per-session save marker once a session has ended.

    ``hook_stop`` writes ``{session_id}_last_save`` but never had a clean-exit
    cleanup path, so the marker lingered. The session is over by the time
    ``hook_session_end`` runs, so removing it here keeps ``hook_state/`` from
    accumulating dead markers. OS errors (including a missing marker, since
    ``FileNotFoundError`` is an ``OSError``) are swallowed — this is best-effort
    cleanup, never a reason to fail the hook.
    """
    try:
        (STATE_DIR / f"{session_id}_last_save").unlink()
    except OSError:
        pass


def hook_session_end(data: dict, harness: str):
    """Session end hook: one final flush when a session exits cleanly.

    Closes the gap (#1341) where a session that never crosses ``SAVE_INTERVAL``
    on ``Stop`` and never triggers ``PreCompact`` exits with nothing saved —
    the common case for short, useful sessions.

    Why background instead of mine inline: Claude Code's hooks reference
    documents a default SessionEnd timeout of 1.5 seconds, and "timeouts set on
    plugin-provided hooks do not raise the budget"
    (https://code.claude.com/docs/en/hooks). A cold ``mempalace`` start alone
    exceeds 1.5s, so this handler must never mine in the hook foreground. The
    shell wrapper backgrounds it and returns immediately; the heavy capture is
    spawned *detached* via ``_ingest_transcript`` / ``_maybe_auto_ingest`` (both
    route through ``_spawn_mine`` / ``_detached_popen_kwargs``). On POSIX that
    detached child reliably outlives the session (verified). On Windows only the
    mine grandchild (spawned with detached-process flags) is designed to break
    away from the session; the backgrounded hook process and the in-process
    diary write are best-effort there (no Windows CI coverage yet). This
    honors the "background everything / hooks under 500ms" budget. SessionEnd
    has no decision control, so this only ever saves; it never emits a block
    payload.
    """
    if not _palace_root_exists():
        _output({})
        return

    # Parse inside the try so a malformed payload (e.g. non-dict stdin that
    # makes _parse_harness_input raise) still runs the finally cleanup below.
    session_id = "unknown"
    try:
        parsed = _parse_harness_input(data, harness)
        session_id = parsed["session_id"]
        transcript_path = parsed["transcript_path"]

        # Read config defensively (mirror hook_stop): a corrupt or unreadable
        # config must not lose the final save, so default to auto-save on and
        # toasts off rather than crashing the hook.
        try:
            config = MempalaceConfig()
            auto_save = config.hooks_auto_save
            toast = config.hook_desktop_toast
        except Exception:
            auto_save = True
            toast = False

        # Respect auto_save config toggle (clean opt-out)
        if not auto_save:
            _output({})
            return

        _log(f"SESSION END for session {session_id}")

        # Validate the harness-provided transcript path before touching it
        # (extension + ".." traversal check), mirroring the read path that
        # already runs through _validate_transcript_path. A rejected path skips
        # the transcript captures but still lets the independent MEMPAL_DIR mine
        # run.
        valid_transcript = ""
        if transcript_path:
            try:
                validated = _validate_transcript_path(transcript_path)
            except OSError:
                validated = None
            if validated is None:
                _log(f"WARNING: transcript_path rejected by validator: {transcript_path!r}")
            else:
                valid_transcript = str(validated)

        # Flush. The diary checkpoint (in-process ChromaDB write) runs FIRST,
        # before any detached mine is spawned, so it never contends for the
        # palace lock; this handler is already backgrounded by the wrapper, so it
        # is not under the SessionEnd budget and has time to finish. The detached
        # transcript ingest follows; re-mining a transcript ``Stop`` already
        # captured is a near no-op (deterministic convo IDs + ``file_already_mined``
        # short-circuit + upsert). ``reason`` is intentionally not branched on:
        # every clean-exit reason (incl. ``/clear`` / ``resume``) warrants the
        # flush. Order matches ``hook_stop``.
        with _hook_write_routing_context() as routing:
            if routing.blocked:
                _log_hook_write_blocked(routing, "session-end flush")
                _output(_blocked_hook_output(routing))
                return

            if valid_transcript:
                _save_diary_direct(
                    valid_transcript,
                    session_id,
                    wing=_wing_from_transcript_path(valid_transcript),
                    toast=toast,
                    agent_name=_diary_agent_for_harness(harness),
                )
                _ingest_transcript(valid_transcript)
            _maybe_auto_ingest()

        _output({})
    finally:
        _clear_session_last_save(session_id)


def hook_precompact(data: dict, harness: str):
    """Precompact hook: mine transcript synchronously, then allow compaction.

    Respects the ``hooks.auto_save`` config toggle — when disabled, returns
    immediately without mining.
    """
    if not _palace_root_exists():
        _output({})
        return
    parsed = _parse_harness_input(data, harness)
    session_id = parsed["session_id"]
    transcript_path = parsed["transcript_path"]

    # Respect auto_save config toggle (clean opt-out)
    if not MempalaceConfig().hooks_auto_save:
        _output({})
        return

    _log(f"PRE-COMPACT triggered for session {session_id}")

    with _hook_write_routing_context() as routing:
        if routing.blocked:
            _log_hook_write_blocked(routing, "precompact flush")
            _output(_blocked_hook_output(routing))
            return

        try:
            config = MempalaceConfig()
            mine_transcript = config.hooks_mine_transcript
            toast = config.hook_desktop_toast
        except Exception:
            mine_transcript = True
            toast = False

        # Capture tool output via our normalize path before compaction loses it
        if transcript_path:
            if mine_transcript:
                _ingest_transcript(transcript_path)
            else:
                # Compaction is the moment context is dropped. With the
                # transcript mine off this hook would otherwise capture
                # nothing at all, so file the compressed checkpoint instead.
                _save_diary_direct(
                    transcript_path,
                    session_id,
                    wing=_wing_from_transcript_path(transcript_path),
                    toast=toast,
                    agent_name=_diary_agent_for_harness(harness),
                )

        # Mine MEMPAL_DIR synchronously so project data lands before
        # compaction proceeds. Transcript convos were already kicked off
        # above via _ingest_transcript.
        _mine_sync()

    _output({})


def run_hook(hook_name: str, harness: str):
    """Main entry point: read stdin JSON, dispatch to hook handler."""
    try:
        data = json.load(sys.stdin)
    except (json.JSONDecodeError, EOFError):
        _log("WARNING: Failed to parse stdin JSON, proceeding with empty data")
        data = {}

    hooks = {
        "session-start": hook_session_start,
        "stop": hook_stop,
        "session-end": hook_session_end,
        "precompact": hook_precompact,
    }

    handler = hooks.get(hook_name)
    if handler is None:
        print(f"Unknown hook: {hook_name}", file=sys.stderr)
        sys.exit(1)

    handler(data, harness)
