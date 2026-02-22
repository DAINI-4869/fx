from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import json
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
    timeframe_minutes: int = 5,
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
                    minute_bucket = (timestamp.minute // timeframe_minutes) * timeframe_minutes
                    bucket_start = timestamp.replace(
                        minute=minute_bucket,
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


def init_csv(path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp_utc", "open", "high", "low", "close", "volume"])


def append_bars_csv(path: str, bars: dict[dt.datetime, Bar]) -> int:
    count = 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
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


def chunk_hours(hours: list[dt.datetime], chunk_size: int) -> list[list[dt.datetime]]:
    if chunk_size <= 0:
        return [hours]
    return [hours[i : i + chunk_size] for i in range(0, len(hours), chunk_size)]


def fetch_hours(
    symbol: str,
    hours: list[dt.datetime],
    workers: int,
    timeout: float,
    retries: int,
    timeframe_minutes: int,
    progress_every: int = 100,
    progress_prefix: str = "Progress",
    submit_all_futures: bool = False,
) -> tuple[dict[dt.datetime, Bar], list[dt.datetime]]:
    bars_all: dict[dt.datetime, Bar] = {}
    failed_hours: list[dt.datetime] = []
    done = 0
    total = len(hours)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        if submit_all_futures:
            futures = {
                executor.submit(fetch_hour_ticks, symbol, h, timeout, retries, timeframe_minutes): h
                for h in hours
            }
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
        else:
            in_flight: dict[concurrent.futures.Future[dict[dt.datetime, Bar]], dt.datetime] = {}
            hour_iter = iter(hours)

            while len(in_flight) < workers:
                try:
                    h = next(hour_iter)
                except StopIteration:
                    break
                future = executor.submit(fetch_hour_ticks, symbol, h, timeout, retries, timeframe_minutes)
                in_flight[future] = h

            while in_flight:
                done_set, _ = concurrent.futures.wait(
                    in_flight,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for future in done_set:
                    h = in_flight.pop(future)
                    try:
                        chunk = future.result()
                        bars_all.update(chunk)
                    except Exception as exc:  # noqa: BLE001
                        failed_hours.append(h)
                        print(f"Failed {h.isoformat()}: {exc}", file=sys.stderr, flush=True)

                    done += 1
                    if done % progress_every == 0 or done == total:
                        print(f"{progress_prefix}: {done}/{total}", flush=True)

                    try:
                        next_h = next(hour_iter)
                    except StopIteration:
                        continue
                    next_future = executor.submit(
                        fetch_hour_ticks,
                        symbol,
                        next_h,
                        timeout,
                        retries,
                        timeframe_minutes,
                    )
                    in_flight[next_future] = next_h

    return bars_all, failed_hours


def write_failed_hours(path: str, failed_hours: list[dt.datetime]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for hour in sorted(failed_hours):
            f.write(f"{hour.isoformat()}\n")


def parse_utc_datetime(value: str) -> dt.datetime:
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = dt.datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def to_hour_floor(ts: dt.datetime) -> dt.datetime:
    return ts.astimezone(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)


def summarize_quality(
    bars: dict[dt.datetime, Bar],
    timeframe_minutes: int,
    max_gap_examples: int = 10,
) -> dict[str, object]:
    gap_step = dt.timedelta(minutes=timeframe_minutes)
    if not bars:
        return {
            "bar_count": 0,
            "start": None,
            "end": None,
            "non_step_gaps": 0,
            "missing_bars_total": 0,
            "weekday_gaps_gt30m": 0,
            "weekday_missing_bars": 0,
            "gap_examples": [],
        }

    ts = sorted(bars.keys())
    non_5m_gaps = 0
    missing_bars_total = 0
    weekday_gaps_gt30m = 0
    weekday_missing_bars = 0
    gap_examples: list[dict[str, object]] = []

    for prev, cur in zip(ts, ts[1:]):
        delta = cur - prev
        if delta != gap_step:
            non_5m_gaps += 1
            missing = int(delta.total_seconds() // gap_step.total_seconds()) - 1
            if missing > 0:
                missing_bars_total += missing
                if len(gap_examples) < max_gap_examples:
                    gap_examples.append(
                        {
                            "from": prev.isoformat(),
                            "to": cur.isoformat(),
                            "delta_minutes": int(delta.total_seconds() // 60),
                            "missing_bars": missing,
                        }
                    )
            if delta > dt.timedelta(minutes=30) and prev.weekday() < 5 and cur.weekday() < 5:
                weekday_gaps_gt30m += 1
                if missing > 0:
                    weekday_missing_bars += missing

    return {
        "bar_count": len(ts),
        "start": ts[0],
        "end": ts[-1],
        "non_step_gaps": non_5m_gaps,
        "missing_bars_total": missing_bars_total,
        "weekday_gaps_gt30m": weekday_gaps_gt30m,
        "weekday_missing_bars": weekday_missing_bars,
        "gap_examples": gap_examples,
    }


def summarize_quality_from_timestamps(
    timestamps: list[dt.datetime],
    timeframe_minutes: int,
    max_gap_examples: int = 10,
) -> dict[str, object]:
    if not timestamps:
        return {
            "bar_count": 0,
            "start": None,
            "end": None,
            "non_step_gaps": 0,
            "missing_bars_total": 0,
            "weekday_gaps_gt30m": 0,
            "weekday_missing_bars": 0,
            "gap_examples": [],
        }

    ts = sorted(set(timestamps))
    gap_step = dt.timedelta(minutes=timeframe_minutes)
    non_step_gaps = 0
    missing_bars_total = 0
    weekday_gaps_gt30m = 0
    weekday_missing_bars = 0
    gap_examples: list[dict[str, object]] = []

    for prev, cur in zip(ts, ts[1:]):
        delta = cur - prev
        if delta != gap_step:
            non_step_gaps += 1
            missing = int(delta.total_seconds() // gap_step.total_seconds()) - 1
            if missing > 0:
                missing_bars_total += missing
                if len(gap_examples) < max_gap_examples:
                    gap_examples.append(
                        {
                            "from": prev.isoformat(),
                            "to": cur.isoformat(),
                            "delta_minutes": int(delta.total_seconds() // 60),
                            "missing_bars": missing,
                        }
                    )
            if delta > dt.timedelta(minutes=30) and prev.weekday() < 5 and cur.weekday() < 5:
                weekday_gaps_gt30m += 1
                if missing > 0:
                    weekday_missing_bars += missing

    return {
        "bar_count": len(ts),
        "start": ts[0],
        "end": ts[-1],
        "non_step_gaps": non_step_gaps,
        "missing_bars_total": missing_bars_total,
        "weekday_gaps_gt30m": weekday_gaps_gt30m,
        "weekday_missing_bars": weekday_missing_bars,
        "gap_examples": gap_examples,
    }


def write_quality_report(path: str, quality: dict[str, object]) -> None:
    serializable = dict(quality)
    if isinstance(serializable.get("start"), dt.datetime):
        serializable["start"] = serializable["start"].isoformat()
    if isinstance(serializable.get("end"), dt.datetime):
        serializable["end"] = serializable["end"].isoformat()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=True, indent=2)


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
        "--start",
        default=None,
        help="UTC start datetime (ISO-8601, e.g. 2025-01-01T00:00:00Z)",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="UTC end datetime (ISO-8601, e.g. 2026-01-01T00:00:00Z)",
    )
    parser.add_argument(
        "--workers", type=int, default=12, help="Concurrent hourly downloads (default: 12)"
    )
    parser.add_argument(
        "--chunk-hours",
        type=int,
        default=168,
        help="Fetch/write in hour chunks to cap memory (default: 168, set 0 for all-at-once)",
    )
    parser.add_argument(
        "--submit-all-futures",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Submit all hourly tasks at once (legacy behavior, default: False)",
    )
    parser.add_argument(
        "--timeframe-minutes",
        type=int,
        default=5,
        help="Bar timeframe in minutes, must divide 60 (default: 5)",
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
    parser.add_argument(
        "--quality-out",
        default=None,
        help="Optional path to write quality report JSON (default: <output>_quality.json)",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.timeframe_minutes <= 0 or 60 % args.timeframe_minutes != 0:
        raise ValueError("--timeframe-minutes must be a positive divisor of 60")
    if args.workers <= 0:
        raise ValueError("--workers must be > 0")
    if args.recovery_workers <= 0:
        raise ValueError("--recovery-workers must be > 0")

    now = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    if args.start is not None or args.end is not None:
        end_ts = parse_utc_datetime(args.end) if args.end else now
        end_exclusive = to_hour_floor(end_ts) + dt.timedelta(hours=1)
        if args.start:
            start = to_hour_floor(parse_utc_datetime(args.start))
        else:
            start = end_exclusive - dt.timedelta(days=365)
    else:
        if args.months is not None:
            days_back = int(round(args.months * 30))
        elif args.years is not None:
            days_back = int(round(args.years * 365))
        else:
            days_back = 365
        start = now - dt.timedelta(days=days_back)
        end_exclusive = now + dt.timedelta(hours=1)

    if start >= end_exclusive:
        raise ValueError(f"Invalid range: start={start.isoformat()} end_exclusive={end_exclusive.isoformat()}")

    hours = hour_range(start, end_exclusive)

    print(
        f"Fetching {args.symbol} ticks from {start.isoformat()} to {end_exclusive.isoformat()}",
        flush=True,
    )
    print(f"Hourly files: {len(hours)} / workers: {args.workers}", flush=True)
    print(f"Timeout: {args.timeout}s / retries per hour: {args.retries}", flush=True)
    print(f"Timeframe: {args.timeframe_minutes}m", flush=True)
    print(
        f"Chunk hours: {args.chunk_hours if args.chunk_hours > 0 else 'all'} / "
        f"submit_all_futures={args.submit_all_futures}",
        flush=True,
    )

    init_csv(args.output)
    all_timestamps: list[dt.datetime] = []
    all_failed_hours: list[dt.datetime] = []
    written_total = 0

    chunks = chunk_hours(hours, args.chunk_hours)
    chunk_total = len(chunks)
    for idx, hour_chunk in enumerate(chunks, start=1):
        print(
            f"Chunk {idx}/{chunk_total}: hours={len(hour_chunk)} "
            f"({hour_chunk[0].isoformat()} -> {hour_chunk[-1].isoformat()})",
            flush=True,
        )
        bars_chunk, failed_hours = fetch_hours(
            symbol=args.symbol,
            hours=hour_chunk,
            workers=args.workers,
            timeout=args.timeout,
            retries=args.retries,
            timeframe_minutes=args.timeframe_minutes,
            progress_prefix=f"Progress {idx}/{chunk_total}",
            submit_all_futures=args.submit_all_futures,
        )

        remaining = sorted(set(failed_hours))
        for p in range(1, args.recovery_passes + 1):
            if not remaining:
                break

            print(
                f"Recovery pass {p}/{args.recovery_passes} for chunk {idx}/{chunk_total}: "
                f"retrying {len(remaining)} failed hours "
                f"(workers={args.recovery_workers}, retries={args.recovery_retries})",
                flush=True,
            )
            recovered_bars, still_failed = fetch_hours(
                symbol=args.symbol,
                hours=remaining,
                workers=args.recovery_workers,
                timeout=args.timeout,
                retries=args.recovery_retries,
                timeframe_minutes=args.timeframe_minutes,
                progress_prefix=f"Recovery {idx}/{chunk_total}-{p}",
                progress_every=20,
                submit_all_futures=args.submit_all_futures,
            )
            bars_chunk.update(recovered_bars)
            remaining = sorted(set(still_failed))

        written_chunk = append_bars_csv(args.output, bars_chunk)
        written_total += written_chunk
        all_timestamps.extend(bars_chunk.keys())
        all_failed_hours.extend(remaining)
        print(
            f"Chunk {idx}/{chunk_total} wrote {written_chunk} bars; "
            f"remaining_failed_hours={len(remaining)}",
            flush=True,
        )

    remaining = sorted(set(all_failed_hours))
    print(f"Wrote {written_total} bars to {args.output}", flush=True)
    quality = summarize_quality_from_timestamps(
        timestamps=all_timestamps,
        timeframe_minutes=args.timeframe_minutes,
    )
    print(
        "Quality: "
        f"bars={quality['bar_count']}, "
        f"start={quality['start']}, "
        f"end={quality['end']}, "
        f"non_{args.timeframe_minutes}m_gaps={quality['non_step_gaps']}, "
        f"missing_bars_total={quality['missing_bars_total']}, "
        f"weekday_gaps_gt30m={quality['weekday_gaps_gt30m']}, "
        f"weekday_missing_bars={quality['weekday_missing_bars']}",
        flush=True,
    )
    quality_out = (
        args.quality_out
        if args.quality_out
        else str(Path(args.output).with_name(f"{Path(args.output).stem}_quality.json"))
    )
    write_quality_report(quality_out, quality)
    print(f"Quality report written to: {quality_out}", flush=True)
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
