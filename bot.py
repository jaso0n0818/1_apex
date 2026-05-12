"""bot.py - First-in-queue submission bot for Apex competition.

Timing strategy:
  1. Server clock calibration on startup (HTTP Date header)
  2. Fine-grained 50ms polling for the final 30s before round end
  3. Immediate submission at round end — NO API confirmation wait
  4. 100ms retry interval (was 250ms)
  5. Continuous loop: never exits, always ready for the next round
  6. Reload solution file each round to pick up code changes

Root cause of previous 3.36s delay:
  Old code called wait_for_next_round_start() which polled the API at 0.5s
  intervals AFTER round end until the new round number appeared, then
  submitted. This API confirmation loop added 1-3s on top of network RTT.
  New code submits optimistically at end_at with no confirmation wait.
"""
import asyncio
import base64
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PYTHON = ROOT / ".venv" / "bin" / "python"
os.chdir(ROOT)

if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])

for src_path in (
    ROOT / "src" / "cli" / "src",
    ROOT / "shared" / "common" / "src",
    ROOT / "shared" / "competition" / "src",
):
    sys.path.insert(0, str(src_path))

import httpx

from cli.utils.config import Config
from cli.utils.client import Client
from cli.dashboard.time_utils import get_round_countdown
from common.models.api.submission import SubmitRequest


COMPETITION_ID = 7
SOLUTION_FILE = ROOT / "shared/competition/src/competition/energy_arbitrage/python/energy_solver_2.py"
BOT_PID_FILE = ROOT / ".bot.pid"

CHECK_INTERVAL_SECONDS = 10
AGGRESSIVE_PHASE_SECONDS = 30   # switch to fine-grained polling this many seconds before round end
FINE_POLL_SECONDS = 0.05        # 50ms polling during aggressive phase (20 Hz)
SUBMIT_RETRY_SECONDS = 0.1      # 100ms between submit retries
ROUND_EXT_CHECK_INTERVAL = 20   # check for round extension every N failed submit attempts
RATE_LIMIT_DEFAULT_SLEEP_SECONDS = 2.0
RATE_LIMIT_MAX_SLEEP_SECONDS = 15.0
ROUND_CACHE_FILE = ROOT / ".bot_round_cache.json"
BINARY_EXTENSIONS = {".pt", ".pth", ".onnx", ".pkl", ".pickle", ".bin", ".h5", ".hdf5", ".safetensors"}

_clock_offset: float = 0.0


def acquire_process_lock(pid_file: Path) -> None:
    """Prevent two instances of the same bot running simultaneously."""
    if pid_file.exists():
        try:
            old_pid = int(pid_file.read_text().strip())
            os.kill(old_pid, 0)
            print(f"[lock]  another instance (PID {old_pid}) is already running — exiting")
            sys.exit(1)
        except (ProcessLookupError, ValueError):
            pass
    pid_file.write_text(str(os.getpid()))
    import atexit
    atexit.register(lambda: pid_file.unlink(missing_ok=True))


def now_utc() -> datetime:
    """Wall clock adjusted by measured server offset."""
    return datetime.now(timezone.utc) + timedelta(seconds=_clock_offset)


def as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def load_cached_round(competition_id):
    try:
        data = json.loads(ROUND_CACHE_FILE.read_text())
        if data.get("competition_id") != competition_id or data.get("round_number") is None:
            return None
        end_at = as_utc(datetime.fromisoformat(data["round_end_at"]))
        if end_at <= now_utc():
            return None
        return {
            "competition_id": competition_id,
            "round_number": data["round_number"],
            "round_end_at": end_at,
        }
    except Exception:
        return None


def save_cached_round(competition_id, round_number, end_at):
    ROUND_CACHE_FILE.write_text(json.dumps({
        "competition_id": competition_id,
        "round_number": round_number,
        "round_end_at": as_utc(end_at).isoformat(),
        "cached_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2))


def load_config():
    config = Config.load_config(ROOT / ".apex.config.json")
    if not config.hotkey_file_path:
        raise RuntimeError("No hotkey file path found. Run `apex link` first.")
    return config


def retry_after_seconds(response):
    hdr = response.headers.get("Retry-After")
    if not hdr:
        return RATE_LIMIT_DEFAULT_SLEEP_SECONDS
    try:
        seconds = float(hdr)
    except ValueError:
        try:
            retry_at = as_utc(parsedate_to_datetime(hdr))
            seconds = (retry_at - datetime.now(timezone.utc)).total_seconds()
        except Exception:
            seconds = RATE_LIMIT_DEFAULT_SLEEP_SECONDS
    return min(RATE_LIMIT_MAX_SLEEP_SECONDS, max(FINE_POLL_SECONDS, seconds))


async def calibrate_clock(client) -> float:
    """Estimate local-to-server clock offset using HTTP Date header."""
    try:
        t0 = datetime.now(timezone.utc)
        resp = await client._make_request(
            "GET", "/miner/submission",
            params={"competition_id": COMPETITION_ID, "start_idx": 0, "count": 1,
                    "filter_mode": "all", "sort_mode": "time"},
        )
        t1 = datetime.now(timezone.utc)
        rtt = (t1 - t0).total_seconds()
        date_hdr = resp.headers.get("Date") or resp.headers.get("date")
        if not date_hdr:
            print("[clock] no Date header from server")
            return 0.0
        server_time = parsedate_to_datetime(date_hdr).astimezone(timezone.utc)
        offset = (server_time - (t0 + timedelta(seconds=rtt / 2))).total_seconds()
        print(f"[clock] offset={offset:+.3f}s  rtt={rtt*1000:.0f}ms")
        return offset
    except Exception as exc:
        print(f"[clock] calibration skipped: {exc}")
        return 0.0


async def fetch_round_snapshot(client, competition_id):
    while True:
        try:
            result = await client.list_competitions(id=competition_id)
            break
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 429:
                raise
            wait = retry_after_seconds(exc.response)
            print(f"[rate-limit] round fetch; waiting {wait:.2f}s")
            await asyncio.sleep(wait)
    if not result.competitions:
        raise RuntimeError(f"Competition {competition_id} not found")
    comp = result.competitions[0]
    if not comp.curr_round:
        return None
    end_at = as_utc(comp.curr_round.end_at)
    return {
        "competition_id": competition_id,
        "round_number": comp.curr_round.round_number,
        "round_end_at": end_at,
        "countdown": get_round_countdown(comp.curr_round.end_at),
    }


async def get_current_round(competition_id, client):
    cached = load_cached_round(competition_id)
    if cached is not None:
        remaining = (cached["round_end_at"] - now_utc()).total_seconds()
        print(f"[cache] round #{cached['round_number']} ends in {remaining:.1f}s")
        return cached
    snap = await fetch_round_snapshot(client, competition_id)
    if snap is None:
        return None
    save_cached_round(competition_id, snap["round_number"], snap["round_end_at"])
    print(f"[api]   round #{snap['round_number']}  {snap['countdown'] or 'ended'}")
    return snap


def build_submit_request():
    if not SOLUTION_FILE.exists():
        raise RuntimeError(f"Solution file not found: {SOLUTION_FILE}")
    ext = SOLUTION_FILE.suffix.lower() or ".py"
    if ext in BINARY_EXTENSIONS:
        raw = SOLUTION_FILE.read_bytes()
        req = SubmitRequest(competition_id=COMPETITION_ID, round_number=-1,
                            raw_binary=base64.b64encode(raw).decode("ascii"),
                            file_extension=ext)
        print(f"[prep]  {SOLUTION_FILE.name}  {len(raw)/1024:.1f} KB")
    else:
        code = SOLUTION_FILE.read_text(encoding="utf-8").strip()
        req = SubmitRequest(competition_id=COMPETITION_ID, round_number=-1,
                            raw_code=code, file_extension=ext)
        print(f"[prep]  {SOLUTION_FILE.name}  {len(code)} chars")
    return req


async def submit_once(client, req) -> bool:
    try:
        resp = await client._make_request("POST", "/miner/submission", body=req.model_dump())
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 429:
            wait = retry_after_seconds(exc.response)
            print(f"[rate-limit] submit; waiting {wait:.2f}s")
            await asyncio.sleep(wait)
        else:
            print(f"[error] submit rejected: {exc}")
        return False
    except httpx.RequestError as exc:
        print(f"[error] request failed: {exc}")
        return False
    if resp.status_code == 200:
        try:
            sid = resp.json().get("submission_id", "?")
        except Exception:
            sid = "?"
        print(f"[OK]    submission accepted  id={sid}")
        return True
    print(f"[warn]  submit status {resp.status_code}")
    return False


async def wait_and_submit(client, req, competition_id, current):
    """
    Wait for round end with sub-100ms precision, then submit immediately.
    Submits optimistically without waiting for new-round API confirmation.
    """
    watched_round = current["round_number"]
    end_at = current["round_end_at"]

    # --- Phase 1: coarse sleep until AGGRESSIVE_PHASE_SECONDS before end ---
    while True:
        remaining = (end_at - now_utc()).total_seconds()
        if remaining <= AGGRESSIVE_PHASE_SECONDS:
            break
        coarse = min(remaining - AGGRESSIVE_PHASE_SECONDS, CHECK_INTERVAL_SECONDS)
        print(f"[wait]  round #{watched_round} ends in {remaining:.0f}s  (sleep {coarse:.0f}s)")
        await asyncio.sleep(coarse)

    # --- Phase 2: 50ms polling until end_at ---
    print(f"[fine]  round #{watched_round}  {(end_at - now_utc()).total_seconds():.2f}s left  (50ms polling)")
    while True:
        remaining = (end_at - now_utc()).total_seconds()
        if remaining <= 0:
            break
        await asyncio.sleep(min(FINE_POLL_SECONDS, remaining))

    # --- Phase 3: immediate submission loop, no API confirmation wait ---
    stamp = datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3]
    print(f"[go!]   round #{watched_round} ended at {stamp}  retrying every {SUBMIT_RETRY_SECONDS}s")

    attempt = 0
    while True:
        attempt += 1
        if await submit_once(client, req):
            print(f"[done]  accepted on attempt #{attempt}")
            try:
                snap = await fetch_round_snapshot(client, competition_id)
                if snap and snap["round_number"] != watched_round:
                    save_cached_round(competition_id, snap["round_number"], snap["round_end_at"])
                    print(f"[cache] new round #{snap['round_number']} cached")
            except Exception:
                pass
            return

        # Periodically verify the round wasn't extended
        if attempt % ROUND_EXT_CHECK_INTERVAL == 0:
            try:
                snap = await fetch_round_snapshot(client, competition_id)
                if snap and snap["round_number"] == watched_round and snap["round_end_at"] > end_at:
                    print(f"[ext]   round #{watched_round} extended → {snap['round_end_at'].isoformat()}")
                    save_cached_round(competition_id, watched_round, snap["round_end_at"])
                    return await wait_and_submit(client, req, competition_id, snap)
            except Exception:
                pass

        await asyncio.sleep(SUBMIT_RETRY_SECONDS)


async def main():
    global _clock_offset
    acquire_process_lock(BOT_PID_FILE)
    config = load_config()
    async with Client(config.hotkey_file_path, timeout=config.timeout) as client:
        _clock_offset = await calibrate_clock(client)

        while True:
            req = build_submit_request()

            current = None
            while current is None:
                current = await get_current_round(COMPETITION_ID, client)
                if current is None:
                    print("[wait]  no active round; checking in 10s")
                    await asyncio.sleep(CHECK_INTERVAL_SECONDS)

            await wait_and_submit(client, req, COMPETITION_ID, current)
            await asyncio.sleep(1.0)
            print("[loop]  submission done, waiting for next round ...")


if __name__ == "__main__":
    asyncio.run(main())
