from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import lzma
import socket
import struct
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

BASE_URL = "https://datafeed.dukascopy.com/datafeed"


@dataclass
class Bar:
    open: float
    high: float
    low: float
    close: float
    volume: float


def symbol_scale(symbol: str) -> int:
    # JPY pairs are quoted with 3 decimals on Dukascopy, others with 5.
    return 1000 if symbol.endswith("JPY") else 100000


def hour_url(symbol: str, hour_start: dt.datetime) -> str:
    return (
        f"{BASE_URL}/{symbol}/{hour_start.year}/{hour_start.month - 1:02d}/"
        f"{hour_start.day:02d}/{hour_start.hour:02d}h_ticks.bi5"
    )


def try_lzma_decompress(payload: bytes) -> bytes:
    try:
        return lzma.decompress(payload)
    except lzma.LZMAError:
        # Dukascopy bi5 often uses LZMA1 raw stream settings.
        return lzma.decompress(
            payload,
            format=lzma.FORMAT_RAW,
            filters=[
                {
                    "id": lzma.FILTER_LZMA1,
                    "dict_size": 2**23,
                    "lc": 3,
                    "lp": 0,
                    "pb": 2,
                }
            ],
        )


def fetch_hour_ticks(
    symbol: str,
    hour_start: dt.datetime,
    timeout: float = 20.0,
    retries: int = 3,
) -> dict[dt.datetime, Bar]:
    url = hour_url(symbol, hour_start)
    request = urllib.request.Request(url, headers={"User-Agent": "python-fx-datacatch/1.0"})
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return {}
            last_exc = exc
            should_retry = True
        except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError) as exc:
            last_exc = exc
            should_retry = True
        else:
            if not payload:
                # Weekends/holidays can return an empty bi5 file.
                return {}
            try:
                raw = try_lzma_decompress(payload)
            except lzma.LZMAError as exc:
                last_exc = exc
                should_retry = True
            else:
                scale = symbol_scale(symbol)
                bars: dict[dt.datetime, Bar] = {}

                record_size = 20
                if len(raw) % record_size != 0:
                    raise ValueError(f"Unexpected bi5 payload length {len(raw)} for {url}")

                for ms, ask_raw, bid_raw, ask_vol, bid_vol in struct.iter_unpack(">iiiff", raw):
                    timestamp = hour_start + dt.timedelta(milliseconds=ms)
                    mid = ((ask_raw + bid_raw) / 2.0) / scale
                    volume = float(ask_vol + bid_vol)
                    bucket_start = timestamp.replace(
                        minute=(timestamp.minute // 5) * 5,
                        second=0,
                        microsecond=0,
                    )

                    bar = bars.get(bucket_start)
                    if bar is None:
                        bars[bucket_start] = Bar(
                            open=mid,
                            high=mid,
                            low=mid,
                            close=mid,
                            volume=volume,
                        )
                    else:
                        if mid > bar.high:
                            bar.high = mid
                        if mid < bar.low:
                            bar.low = mid
                        bar.close = mid
                        bar.volume += volume

                return bars

        if attempt >= retries or not should_retry:
            break

        # Exponential backoff to reduce burst retries against the datafeed.
        backoff = min(10.0, 0.5 * (2**attempt))
        time.sleep(backoff)

    if last_exc is None:
        raise RuntimeError(f"Failed to fetch {url}")
    raise last_exc


def hour_range(start: dt.datetime, end: dt.datetime) -> list[dt.datetime]:
    cursor = start
    out: list[dt.datetime] = []
    while cursor < end:
        out.append(cursor)
        cursor += dt.timedelta(hours=1)
    return out


def write_csv(path: str, bars: dict[dt.datetime, Bar]) -> int:
    count = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp_utc", "open", "high", "low", "close", "volume"])
        for ts in sorted(bars):
            row = bars[ts]
            writer.writerow(
                [
                    ts.strftime("%Y-%m-%d %H:%M:%S"),
                    f"{row.open:.6f}",
                    f"{row.high:.6f}",
                    f"{row.low:.6f}",
                    f"{row.close:.6f}",
                    f"{row.volume:.6f}",
                ]
            )
            count += 1
    return count


def fetch_hours(
    symbol: str,
    hours: list[dt.datetime],
    workers: int,
    timeout: float,
    retries: int,
    progress_every: int = 100,
    progress_prefix: str = "Progress",
) -> tuple[dict[dt.datetime, Bar], list[dt.datetime]]:
    bars_all: dict[dt.datetime, Bar] = {}
    failed_hours: list[dt.datetime] = []
    done = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(fetch_hour_ticks, symbol, h, timeout, retries): h for h in hours
        }
        total = len(futures)
        for future in concurrent.futures.as_completed(futures):
            h = futures[future]
            try:
                chunk = future.result()
                bars_all.update(chunk)
            except Exception as exc:  # noqa: BLE001
                failed_hours.append(h)
                print(f"Failed {h.isoformat()}: {exc}", file=sys.stderr, flush=True)

            done += 1
            if done % progress_every == 0 or done == total:
                print(f"{progress_prefix}: {done}/{total}", flush=True)

    return bars_all, failed_hours


def write_failed_hours(path: str, failed_hours: list[dt.datetime]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for hour in sorted(failed_hours):
            f.write(f"{hour.isoformat()}\n")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch 1 year of Dukascopy ticks and build 5-minute OHLCV CSV."
    )
    parser.add_argument("--symbol", default="USDJPY", help="Symbol (default: USDJPY)")
    span = parser.add_mutually_exclusive_group()
    span.add_argument(
        "--years", type=float, default=None, help="How many years back to fetch (e.g. 1.0)"
    )
    span.add_argument(
        "--months", type=float, default=None, help="How many months back to fetch (e.g. 1.0)"
    )
    parser.add_argument(
        "--workers", type=int, default=12, help="Concurrent hourly downloads (default: 12)"
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Retry count per hour for transient network errors (default: 3)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="Per-request timeout seconds (default: 10.0)",
    )
    parser.add_argument(
        "--output", default="ohlc.csv", help="Output CSV path (default: ohlc.csv)"
    )
    parser.add_argument(
        "--recovery-passes",
        type=int,
        default=2,
        help="How many extra passes to retry only failed hours (default: 2)",
    )
    parser.add_argument(
        "--recovery-workers",
        type=int,
        default=2,
        help="Workers used in recovery passes (default: 2)",
    )
    parser.add_argument(
        "--recovery-retries",
        type=int,
        default=6,
        help="Retries per hour in recovery passes (default: 6)",
    )
    parser.add_argument(
        "--failed-hours-out",
        default=None,
        help="Optional path to write remaining failed hours list (default: <output>_failed_hours.txt)",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    if args.months is not None:
        days_back = int(round(args.months * 30))
    elif args.years is not None:
        days_back = int(round(args.years * 365))
    else:
        days_back = 365

    start = now - dt.timedelta(days=days_back)
    hours = hour_range(start, now + dt.timedelta(hours=1))

    print(
        f"Fetching {args.symbol} ticks from {start.isoformat()} to {(now + dt.timedelta(hours=1)).isoformat()}",
        flush=True,
    )
    print(f"Hourly files: {len(hours)} / workers: {args.workers}", flush=True)
    print(f"Timeout: {args.timeout}s / retries per hour: {args.retries}", flush=True)

    bars_all, failed_hours = fetch_hours(
        symbol=args.symbol,
        hours=hours,
        workers=args.workers,
        timeout=args.timeout,
        retries=args.retries,
        progress_prefix="Progress",
    )

    remaining = sorted(set(failed_hours))
    for p in range(1, args.recovery_passes + 1):
        if not remaining:
            break

        print(
            f"Recovery pass {p}/{args.recovery_passes}: retrying {len(remaining)} failed hours "
            f"(workers={args.recovery_workers}, retries={args.recovery_retries})",
            flush=True,
        )
        recovered_bars, still_failed = fetch_hours(
            symbol=args.symbol,
            hours=remaining,
            workers=args.recovery_workers,
            timeout=args.timeout,
            retries=args.recovery_retries,
            progress_prefix=f"Recovery {p}",
            progress_every=20,
        )
        bars_all.update(recovered_bars)
        remaining = sorted(set(still_failed))

    written = write_csv(args.output, bars_all)
    print(f"Wrote {written} bars to {args.output}", flush=True)
    if remaining:
        failed_out = (
            args.failed_hours_out
            if args.failed_hours_out
            else str(Path(args.output).with_name(f"{Path(args.output).stem}_failed_hours.txt"))
        )
        write_failed_hours(failed_out, remaining)
        print(f"Failed hours after all passes: {len(remaining)}", file=sys.stderr, flush=True)
        print(f"Failed hour list written to: {failed_out}", file=sys.stderr, flush=True)
    else:
        print("No remaining failed hours after recovery passes.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
