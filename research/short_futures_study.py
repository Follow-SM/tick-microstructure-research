"""Shorting perps: what public Binance data says about funding, crowded shorts and squeezes.

    python research/short_futures_study.py fetch     # Binance archives -> data/shorts/
    python research/short_futures_study.py analyze   # research/results_shorts.json + assets/shorts_*.png

BTC and ETH USD-M perps, 1 Jan 2025 - 28 Nov 2026: 1-minute klines, funding, and the 5-minute `metrics`
files (open interest, long/short ratios); funding only for six TradFi perps. The TradFi perps' open
interest is not used: Binance's published series for them has discontinuities (see the week-46 study).

The FollowSM-signal test reads our own recording of the FollowSM feed and the Binance spot trade tape
(data/followsm_toxicity, data/binance_trades, 29 Sep - 14 Oct 2026). That recording is not public;
without it the test is skipped and everything else still runs.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import numpy as np

from tick_microstructure.research.data.fetch import (
    YAHOO_HEADERS,
    FetchReport,
    _archive_csv,
    _bar_table,
    _funding,
    listing_dates,
)
from tick_microstructure.research.data.store import TradfiStore, day_range, read_columns, write_table

REPO = Path(__file__).resolve().parents[1]
STORE = TradfiStore(REPO / "data" / "shorts")
OUT = REPO / "research"
START, END = date(2025, 1, 1), date(2026, 11, 29)
CRYPTO = ("BTCUSDT", "ETHUSDT")
FUNDING_ONLY = ("NVDAUSDT", "QQQUSDT", "SPYUSDT", "TSLAUSDT", "XAUUSDT", "XAGUSDT")
METRICS = {  # metrics CSV column -> our name
    "sum_open_interest": "oi",
    "sum_open_interest_value": "oi_usd",
    "sum_toptrader_long_short_ratio": "top_ls_position",
    "count_long_short_ratio": "ls_accounts",
    "sum_taker_long_short_vol_ratio": "taker_ls",
}


# ───────────────────────────── fetch ─────────────────────────────


async def _metrics(client: httpx.AsyncClient, sym: str, sem: asyncio.Semaphore, report: FetchReport) -> None:
    path = STORE.table_path("metrics", sym)
    if path.exists():
        return

    async def day(d: date) -> list[dict[str, str]]:
        async with sem:
            raw = await _archive_csv(client, f"daily/metrics/{sym}/{sym}-metrics-{d.isoformat()}")
        if raw is None:
            report.miss("metrics", f"{sym} {d}")
            return []
        return list(csv.DictReader(io.StringIO(raw.decode())))

    rows = [r for rs in await asyncio.gather(*(day(d) for d in day_range(START, END))) for r in rs]
    t = np.array(
        [datetime.fromisoformat(r["create_time"]).replace(tzinfo=UTC).timestamp() * 1000 for r in rows],
        dtype=np.int64,
    )
    cols = {
        ours: np.array([float(r[theirs]) if r[theirs] not in ("", None) else np.nan for r in rows])
        for theirs, ours in METRICS.items()
    }
    order = np.argsort(t, kind="stable")
    keep = np.concatenate([[True], np.diff(t[order]) > 0])
    write_table(path, {"t": t[order][keep]} | {k: v[order][keep] for k, v in cols.items()})
    report.add("metrics")


async def _fetch() -> FetchReport:
    report = FetchReport()
    sem = asyncio.Semaphore(8)
    async with httpx.AsyncClient(timeout=60, headers=YAHOO_HEADERS, follow_redirects=True) as client:
        listed = await listing_dates(client)
        tasks = []
        for sym in CRYPTO:
            tasks += [
                _bar_table(client, STORE, "klines", sym, START, END, sem, report),
                _metrics(client, sym, sem, report),
                _funding(client, STORE, sym, START, END),
            ]
        for sym in FUNDING_ONLY:
            tasks.append(_funding(client, STORE, sym, max(START, listed.get(sym, START)), END))
        await asyncio.gather(*tasks)
    return report


def fetch() -> None:
    report = asyncio.run(_fetch())
    print("downloaded:", report.downloaded)
    print("missing:", {k: len(v) for k, v in report.missing.items()})


# ───────────────────────────── analysis ─────────────────────────────


STEP = 300_000  # the metrics files' 5-minute grid
BACK, FWD = 48, 288  # 4 hours back, 24 hours forward, in 5-minute steps
WEEK_MS = 7 * 86_400_000


def win_max(x: np.ndarray, w: int) -> np.ndarray:
    """out[j] = max(x[j:j+w]) in O(n) (van Herk / Gil-Werman); NaN where the window runs off the end."""
    n = x.size
    xp = np.concatenate([x, np.full((-n) % w + w, -np.inf)]).reshape(-1, w)
    g = np.maximum.accumulate(xp, axis=1).ravel()
    h = np.maximum.accumulate(xp[:, ::-1], axis=1)[:, ::-1].ravel()
    j = np.arange(n)
    out = np.maximum(h[j], g[j + w - 1])
    out[j + w > n] = np.nan
    return out


def shift(x: np.ndarray, k: int) -> np.ndarray:
    """x[i - k] at i (k > 0 looks back, k < 0 looks forward), NaN-padded."""
    pad = np.full(abs(k), np.nan)
    return np.concatenate([pad, x[:-k]]) if k > 0 else np.concatenate([x[-k:], pad])


def step_at(t: np.ndarray, v: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Last value of (t, v) at or before each `at`: only what was known then."""
    q = np.searchsorted(t, at, side="right") - 1
    return np.where(q >= 0, v[np.clip(q, 0, None)], np.nan)


def trailing_rank(x: np.ndarray, window: int, stride: int = 12) -> np.ndarray:
    """Rank of x[i] among the previous `window` values (sampled every `stride`); no look-ahead."""
    out = np.full(x.size, np.nan)
    for i in range(window, x.size):
        past = x[i - window : i : stride]
        past = past[np.isfinite(past)]
        if past.size > 50 and np.isfinite(x[i]):
            out[i] = np.mean(past < x[i])
    return out


def grid(sym: str) -> dict[str, np.ndarray]:
    """BTC/ETH on a 5-minute grid: price, high/low, open interest, funding, positioning, trailing vol."""
    b = STORE.bars("klines", sym)
    m = read_columns(STORE.table_path("metrics", sym), ("t", *METRICS.values()))
    ft, fr = STORE.funding(sym)
    ok = (m["oi"] > 0) & np.isfinite(m["oi"])  # the archive has a few zero rows
    mt = m["t"][ok].astype(np.float64)
    t0, t1 = max(b.t[0], mt[0]) + 86_400_000, min(b.t[-1], mt[-1])
    t = np.arange(t0 - t0 % STEP, t1, STEP, dtype=np.float64)
    lp = np.log(b.close[np.clip(np.searchsorted(b.t, t - 60_000), 0, b.t.size - 1)])  # bar ending at t
    k = ((b.t - t[0] + 60_000) // STEP).astype(np.int64)  # 5-minute bin each bar ends in
    hi, lo = np.full(t.size, -np.inf), np.full(t.size, np.inf)
    sel = (k >= 0) & (k < t.size)
    np.maximum.at(hi, k[sel], b.high[sel])
    np.minimum.at(lo, k[sel], b.low[sel])
    # Median of the three readings ending at t: ETH's series flickers +-20% for an hour on 15 Oct 2026.
    q = np.searchsorted(mt, t, side="right") - 1
    oi = np.median(np.stack([m["oi"][ok][np.clip(q - a, 0, None)] for a in range(3)]), axis=0)
    oi[t - mt[np.clip(q, 0, None)] > 15 * 60_000] = np.nan
    r5 = np.diff(lp, prepend=np.nan)
    c, c2 = np.nancumsum(r5), np.nancumsum(r5**2)
    sig = np.full(t.size, np.nan)
    sig[288:] = np.sqrt(np.maximum((c2[288:] - c2[:-288]) / 288 - ((c[288:] - c[:-288]) / 288) ** 2, 0))
    return {
        "t": t,
        "lp": lp,
        "hi": np.log(hi),
        "lo": np.log(lo),
        "oi": np.log(oi),
        "top": step_at(mt, m["top_ls_position"][ok], t),
        "funding": step_at(ft, fr, t),  # last settled rate
        "sig": sig,  # trailing 24h stdev of 5-minute log returns
        "year": np.array([datetime.fromtimestamp(x / 1000, UTC).year for x in t]),
        "week": (t // WEEK_MS).astype(np.int64),
    }


def forward(g: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    lp = g["lp"]
    sf = g["sig"] * np.sqrt(FWD)  # the trailing vol scaled to the forward horizon
    up = np.concatenate([win_max(g["hi"], FWD)[1:], [np.nan]]) - lp  # worst move against a short
    dn = -np.concatenate([win_max(-g["lo"], FWD)[1:], [np.nan]]) - lp
    ret = shift(lp, -FWD) - lp
    return {
        "ret_pct": ret * 100,
        "ret_sig": ret / sf,
        "squeeze": (up / sf > 2).astype(np.float64),  # rallied 2+ trailing sigmas against the short
        "range_pct": (up - dn) * 100,
        "drop_sig": (lp - shift(lp, BACK)) / (g["sig"] * np.sqrt(BACK)),
        "doi_pct": (g["oi"] - shift(g["oi"], BACK)) * 100,
    }


def compare(y: np.ndarray, a: np.ndarray, b: np.ndarray, week: np.ndarray, rng: np.random.Generator) -> dict:
    """mean(y | a) - mean(y | b), with a 95% CI from resampling whole weeks (regimes last for days)."""
    weeks = np.unique(week[a | b])
    pos = np.searchsorted(weeks, week)
    sums = np.zeros((weeks.size, 4))
    for col, sel in ((0, a), (2, b)):
        s = sel & np.isin(week, weeks)
        np.add.at(sums[:, col], pos[s], y[s])
        np.add.at(sums[:, col + 1], pos[s], 1)
    draws = []
    for _ in range(2000):
        k = sums[rng.integers(0, weeks.size, weeks.size)].sum(axis=0)
        draws.append(k[0] / k[1] - k[2] / k[3])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {
        "a": float(y[a].mean()),
        "b": float(y[b].mean()),
        "diff": float(y[a].mean() - y[b].mean()),
        "ci95": [float(lo), float(hi)],
        "share_a": float(a.sum() / (a.sum() + b.sum())),
    }


def carry() -> dict:
    """Funding a short collected (positive) or paid (negative), annualised, per calendar year."""
    out: dict = {}
    for sym in (*CRYPTO, *FUNDING_ONLY):
        ft, fr = STORE.funding(sym)
        years = np.array([datetime.fromtimestamp(x / 1000, UTC).year for x in ft])
        out[sym] = {}
        for y in (2025, 2026):
            s = years == y
            if s.sum() < 2:
                continue
            span_days = (ft[s][-1] - ft[s][0]) / 86_400_000 + float(np.median(np.diff(ft[s]))) / 86_400_000
            if span_days < 60:  # annualising a few weeks says little
                continue
            out[sym][str(y)] = {
                "settlements": int(s.sum()),
                "from": datetime.fromtimestamp(ft[s][0] / 1000, UTC).date().isoformat(),
                "short_receives_pct_per_year": float(fr[s].sum() * 100 * 365 / span_days),
                "share_positive": float(np.mean(fr[s] > 0)),
                "share_negative": float(np.mean(fr[s] < 0)),
            }
    return out


def crypto_tests(rng: np.random.Generator) -> dict:
    res: dict = {}
    for sym in CRYPTO:
        g = grid(sym)
        f = forward(g)
        ok = np.isfinite(f["ret_sig"]) & np.isfinite(f["squeeze"]) & np.isfinite(g["funding"])
        ok &= np.isfinite(f["drop_sig"]) & np.isfinite(f["doi_pct"])
        neg, pos = ok & (g["funding"] < 0), ok & (g["funding"] >= 0)
        r: dict = {"n_5min_points": int(ok.sum()), "baseline_squeeze_rate": float(f["squeeze"][ok].mean())}

        # 1. Funding regime: shorts that open while shorts are already paying longs
        r["funding_negative_vs_not"] = {
            k: compare(f[k], neg, pos, g["week"], rng) for k in ("ret_pct", "ret_sig", "squeeze")
        }
        r["funding_negative_vs_not"]["by_year"] = {
            str(y): {
                "ret_pct": [float(f["ret_pct"][neg & (g["year"] == y)].mean()),
                            float(f["ret_pct"][pos & (g["year"] == y)].mean())],
                "squeeze": [float(f["squeeze"][neg & (g["year"] == y)].mean()),
                            float(f["squeeze"][pos & (g["year"] == y)].mean())],
            }
            for y in (2025, 2026)
        }  # fmt: skip

        # 2. The squeeze rule: after a 2-sigma 4h drop, open interest rising (new shorts) vs falling
        drop = ok & (f["drop_sig"] <= -2)
        q1, q2 = np.percentile(f["doi_pct"][drop], [100 / 3, 200 / 3])
        rising, falling = drop & (f["doi_pct"] > q2), drop & (f["doi_pct"] < q1)
        r["after_drop_oi_rising_vs_falling"] = {
            "drops_share_of_time": float(drop.mean()),
            "oi_change_pct_median": [float(np.median(f["doi_pct"][rising])),
                                     float(np.median(f["doi_pct"][falling]))],
        }  # fmt: skip
        for k in ("ret_pct", "ret_sig", "squeeze"):
            r["after_drop_oi_rising_vs_falling"][k] = compare(f[k], rising, falling, g["week"], rng)
        r["after_drop_oi_rising_vs_falling"]["by_year_squeeze"] = {
            str(y): [float(f["squeeze"][rising & (g["year"] == y)].mean()),
                     float(f["squeeze"][falling & (g["year"] == y)].mean())]
            for y in (2025, 2026)
        }  # fmt: skip
        r["after_drop_funding_negative_vs_not"] = {
            k: compare(f[k], drop & neg, drop & pos, g["week"], rng) for k in ("ret_pct", "squeeze")
        }

        # 3. Crowded top traders: their long/short position ratio in its own bottom 20% of the last 30 days
        rank = trailing_rank(g["top"], 288 * 30)
        crowd, rest = ok & (rank < 0.2), ok & (rank >= 0.2)
        r["top_traders_crowded_short_vs_not"] = {
            k: compare(f[k], crowd, rest, g["week"], rng) for k in ("ret_pct", "ret_sig", "squeeze")
        }

        # 4. Recent volatility and the next day's range: what a stop has to survive
        qs = np.nanpercentile(g["sig"][ok], [20, 40, 60, 80])
        bucket = np.digitize(g["sig"], qs)
        r["range_by_trailing_vol_quintile"] = [
            {
                "trailing_24h_vol_pct": float(np.median(g["sig"][ok & (bucket == k)]) * np.sqrt(288) * 100),
                "next_24h_range_pct_median": float(np.median(f["range_pct"][ok & (bucket == k)])),
                "next_24h_range_pct_p90": float(np.percentile(f["range_pct"][ok & (bucket == k)], 90)),
            }
            for k in range(5)
        ]
        res[sym] = r
    return res


# ── The recorded FollowSM feed (29 Sep - 14 Oct 2026): do its flow signals call direction for a short? ──

CAPTURE = REPO / "data"
CAPTURE_SYMS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")
HORIZONS_S = (60, 300, 900, 3600)
TAKER_SWEEP_USD = 100_000.0  # the feed's sweep floor: one matching event of at least $100k


def _capture_lines(folder: Path):
    import gzip

    for day in sorted(folder.iterdir()):
        for f in sorted(day.iterdir()):
            with (gzip.open if f.suffix == ".gz" else open)(f, "rb") as fh:
                for ln in fh:
                    try:
                        yield json.loads(ln)
                    except json.JSONDecodeError:
                        continue  # the last line of an hour being written


def load_capture() -> dict | None:
    """Per symbol: a 1-second log-price grid, sweep events and per-minute FollowSM readings. Cached."""
    cache = CAPTURE / "shorts" / "capture.npz"
    if cache.exists():
        z = np.load(cache)
        return {s: {k.split("|")[1]: z[k] for k in z.files if k.startswith(s + "|")} for s in CAPTURE_SYMS}
    if not (CAPTURE / "binance_trades").exists() or not (CAPTURE / "followsm_toxicity").exists():
        return None
    events = {s: {} for s in CAPTURE_SYMS}
    last = {s: {} for s in CAPTURE_SYMS}
    for r in _capture_lines(CAPTURE / "binance_trades"):  # Binance spot @trade, as the feed receives it
        s = r.get("sym")
        if s in events:
            key = (r["T"], -1 if r["m"] else 1)  # one matching event = same trade time and taker side
            events[s][key] = events[s].get(key, 0.0) + r["p"] * r["q"]
            last[s][r["T"] // 1000] = r["p"]
    tox = {s: {} for s in CAPTURE_SYMS}
    for r in _capture_lines(CAPTURE / "followsm_toxicity"):
        s = r.get("sym")
        if s in tox:
            tox[s][int(r["ts"] // 60_000)] = (r["tox"], r.get("obp"), r["tbr"], r.get("natr"))
    out, flat = {}, {}
    for s in CAPTURE_SYMS:
        sec = np.array(sorted(last[s]), dtype=np.int64)
        n = int(sec[-1] - sec[0]) + 1
        px = np.full(n, np.nan)
        px[sec - sec[0]] = [last[s][x] for x in sec]
        idx = np.where(np.isfinite(px), np.arange(n), 0)
        np.maximum.accumulate(idx, out=idx)
        keys = np.array(list(events[s]), dtype=np.int64)
        usd = np.array(list(events[s].values()))
        big = usd >= TAKER_SWEEP_USD
        minutes = np.array(sorted(tox[s]), dtype=np.int64)
        vals = np.array([[np.nan if v is None else float(v) for v in tox[s][m]] for m in minutes])
        out[s] = {
            "s0": np.array([sec[0]]),
            "logpx": np.log(px[idx]),
            "sweep_t": keys[big, 0] / 1000.0,
            "sweep_side": keys[big, 1],
            "minute": minutes,
            "tox": vals[:, 0],
            "obp": vals[:, 1],
            "tbr": vals[:, 2],
            "natr": vals[:, 3],
        }
        flat |= {f"{s}|{k}": v for k, v in out[s].items()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **flat)
    return out


def _decluster(t: np.ndarray, gap: float) -> np.ndarray:
    keep, last = [], -np.inf
    for x in np.sort(t):
        if x - last >= gap:
            keep.append(x)
            last = x
    return np.array(keep)


def capture_tests(rng: np.random.Generator) -> dict | None:
    cap = load_capture()
    if cap is None:
        return None
    pooled: dict[str, dict[int, list]] = {}
    squeezes: dict[str, list] = {}
    natr_rows: list[tuple[float, float]] = []  # (natr_15m, the next hour's high-low range), both fractions
    for s, c in cap.items():
        g, s0 = c["logpx"], float(c["s0"][0])
        r1 = np.diff(g[::60])  # 1-minute returns; trailing-hour sigma per minute
        cs, cs2 = np.cumsum(np.r_[0, r1]), np.cumsum(np.r_[0, r1**2])
        m = np.arange(r1.size + 1)
        mu = (cs[m] - cs[np.maximum(m - 60, 0)]) / 60
        sig_m = np.where(
            m >= 60, np.sqrt(np.maximum((cs2[m] - cs2[np.maximum(m - 60, 0)]) / 60 - mu**2, 0)), np.nan
        )

        def at(t: np.ndarray, g: np.ndarray = g, s0: float = s0) -> np.ndarray:
            i = (t - s0).astype(np.int64)
            return np.where((i >= 0) & (i < g.size), g[np.clip(i, 0, g.size - 1)], np.nan)

        def sig(t: np.ndarray, sig_m: np.ndarray = sig_m, s0: float = s0) -> np.ndarray:
            i = ((t - s0) // 60).astype(np.int64)
            return np.where((i >= 0) & (i < sig_m.size), sig_m[np.clip(i, 0, sig_m.size - 1)], np.nan)

        on = np.r_[False, (c["tox"][1:] == 1) & (c["tox"][:-1] == 0)]
        for k in range(0, c["minute"].size, 15):  # every 15th minute: hours overlap less
            i = int(c["minute"][k] * 60 + 60 - s0)
            if i >= 0 and i + 3600 < g.size and c["natr"][k] > 0:
                w = g[i : i + 3601]
                natr_rows.append((c["natr"][k], np.exp(w.max() - w.min()) - 1))
        ask = np.r_[False, (c["obp"][1:] >= 0.99) & ~(c["obp"][:-1] >= 0.99)]
        signals = {  # act one second after a sweep, one minute after a per-minute reading
            "sell_sweep": _decluster(c["sweep_t"][c["sweep_side"] == -1], 60) + 1,
            "buy_sweep": _decluster(c["sweep_t"][c["sweep_side"] == 1], 60) + 1,
            "toxic_alert_sellers": _decluster(c["minute"][on & (c["tbr"] < 0.5)] * 60.0 + 60, 900),
            "book_ask_heavy": _decluster(c["minute"][ask] * 60.0 + 60, 900),
            "random": rng.uniform(s0 + 3600, s0 + g.size - 3700, 5000),
        }
        for name, t in signals.items():
            i = (t - s0).astype(np.int64)
            ok = (i >= 0) & (i + 900 < g.size)
            up = np.array([g[k + 1 : k + 901].max() - g[k] for k in i[ok]])
            rallied = up / (sig(t[ok]) * np.sqrt(15)) > 2  # a 2-sigma rally against a short within 15 min
            fine = np.isfinite(sig(t[ok]))
            day_blocks = (t[ok][fine] // 86_400).astype(np.int64) * 10 + CAPTURE_SYMS.index(s)
            squeezes.setdefault(name, []).append((rallied[fine], day_blocks))
            for h in HORIZONS_S:
                ret = at(t + h) - at(t)
                z = ret / (sig(t) * np.sqrt(h / 60))
                ok = np.isfinite(z)
                pooled.setdefault(name, {}).setdefault(h, []).append(
                    (ret[ok] * 1e4, z[ok], (t[ok] // 86_400).astype(np.int64) * 10 + CAPTURE_SYMS.index(s))
                )
    out: dict = {}
    for name, by_h in pooled.items():
        out[name] = {}
        for h, parts in by_h.items():
            bp = np.concatenate([p[0] for p in parts])
            z = np.concatenate([p[1] for p in parts])
            blk = np.concatenate([p[2] for p in parts])  # symbol-day blocks
            ub = np.unique(blk)
            pos = np.searchsorted(ub, blk)
            sz, n = np.bincount(pos, z, ub.size), np.bincount(pos, minlength=ub.size)
            draws = [
                sz[k].sum() / n[k].sum() for k in (rng.integers(0, ub.size, ub.size) for _ in range(2000))
            ]
            out[name][f"{h // 60}m"] = {
                "n": int(z.size),
                "mean_bp": float(bp.mean()),
                "mean_sigma": float(z.mean()),
                "ci95_sigma": [float(x) for x in np.percentile(draws, [2.5, 97.5])],
            }
        hit = np.concatenate([p[0] for p in squeezes[name]]).astype(np.float64)
        blk = np.concatenate([p[1] for p in squeezes[name]])
        ub = np.unique(blk)
        pos = np.searchsorted(ub, blk)
        sh, n = np.bincount(pos, hit, ub.size), np.bincount(pos, minlength=ub.size)
        draws = [sh[k].sum() / n[k].sum() for k in (rng.integers(0, ub.size, ub.size) for _ in range(2000))]
        out[name]["rally_2sigma_15m"] = {
            "rate": float(hit.mean()),
            "ci95": [float(x) for x in np.percentile(draws, [2.5, 97.5])],
        }
    nr = np.array(natr_rows)
    q = np.percentile(nr[:, 0], [20, 40, 60, 80])
    b = np.digitize(nr[:, 0], q)
    out["range_by_natr_15m_quintile"] = [
        {
            "natr_15m_median_pct": float(np.median(nr[b == k, 0]) * 100),
            "next_60m_range_pct_median": float(np.median(nr[b == k, 1]) * 100),
            "next_60m_range_pct_p90": float(np.percentile(nr[b == k, 1], 90) * 100),
            "n": int((b == k).sum()),
        }
        for k in range(5)
    ]
    return out


def analyze() -> dict:
    rng = np.random.default_rng(1129)
    return {
        "window": [START.isoformat(), END.isoformat()],
        "carry": carry(),
        "crypto": crypto_tests(rng),
        "followsm_capture": capture_tests(rng),
    }


# ───────────────────────────── charts ─────────────────────────────


def charts(res: dict) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    assets = OUT / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    paths = []
    colours = {"BTCUSDT": "#ef6c00", "ETHUSDT": "#5c6bc0"}

    # Fig 1: next-day return when funding is negative vs not, by year
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    labels, vals, cols = [], [], []
    for sym in CRYPTO:
        by = res["crypto"][sym]["funding_negative_vs_not"]["by_year"]
        for y in ("2025", "2026"):
            neg, pos = by[y]["ret_pct"]
            labels += [f"{sym[:3]} {y}\nfunding < 0", f"{sym[:3]} {y}\nfunding >= 0"]
            vals += [neg, pos]
            cols += [colours[sym], "#bdbdbd"]
    bars = ax.bar(range(len(vals)), vals, color=cols)
    ax.bar_label(bars, labels=[f"{v:+.2f}%" for v in vals], fontsize=7, padding=2)
    ax.set_xticks(range(len(vals)), labels, fontsize=7)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("mean next-24h return, %")
    ax.set_title("After negative funding the next day was better for longs, worse for shorts")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p = assets / "shorts_fig1_funding.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    # Fig 2: the squeeze rule after drops
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for j, sym in enumerate(CRYPTO):
        r = res["crypto"][sym]["after_drop_oi_rising_vs_falling"]["squeeze"]
        base = res["crypto"][sym]["baseline_squeeze_rate"]
        xs = np.array([0, 1, 2]) + j * 4
        v = [r["a"] * 100, r["b"] * 100, base * 100]
        bars = ax.bar(xs, v, color=[colours[sym], "#90a4ae", "#e0e0e0"])
        ax.bar_label(bars, labels=[f"{x:.1f}%" for x in v], fontsize=8, padding=2)
        ci = r["ci95"]
        note = f"{sym[:3]}: rising - falling {r['diff'] * 100:+.1f} pts\n95% CI "
        note += f"[{ci[0] * 100:+.1f}, {ci[1] * 100:+.1f}]"
        ax.text(xs[1], max(v) * 1.25, note, ha="center", fontsize=8)
    ax.set_xticks([0, 1, 2, 4, 5, 6], ["OI rising", "OI falling", "any time"] * 2, fontsize=8)
    ax.set_ylim(0, 16)
    ax.set_ylabel("chance of a 2-sigma rally within 24h, %")
    ax.set_title("After a sharp 4h drop, rising open interest did not mean a bigger squeeze")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p = assets / "shorts_fig2_squeeze_rule.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    # Fig 3: FollowSM flow signals vs random times
    cap = res["followsm_capture"]
    if cap:
        fig, ax = plt.subplots(figsize=(9, 4.3))
        names = {
            "sell_sweep": "sell sweep",
            "toxic_alert_sellers": "toxic alert, sellers",
            "book_ask_heavy": "book turns ask-heavy",
            "buy_sweep": "buy sweep",
            "random": "random time",
        }
        hs = [f"{h // 60}m" for h in HORIZONS_S]
        for k, lab in names.items():
            m = [cap[k][h]["mean_bp"] for h in hs]
            ax.plot(
                hs, m, marker="o", lw=2 if k != "random" else 1, ls="-" if k != "random" else "--", label=lab
            )
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xlabel("after the signal")
        ax.set_ylabel("mean price change, basis points")
        ax.set_title("FollowSM's flow signals don't call the next move (BTC, ETH, SOL, XRP, 29 Sep-14 Oct)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p = assets / "shorts_fig3_followsm_signals.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)

    # Fig 4: funding a short collected in 2026
    rows = [
        (s[:-4], v["2026"]["short_receives_pct_per_year"]) for s, v in res["carry"].items() if "2026" in v
    ]
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh([r[0] for r in rows], [r[1] for r in rows],
                   color=["#2e7d32" if r[1] > 0 else "#c62828" for r in rows])  # fmt: skip
    ax.bar_label(bars, labels=[f"{r[1]:+.1f}%" for r in rows], fontsize=8, padding=3)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlim(min(r[1] for r in rows) - 3, max(r[1] for r in rows) + 3)
    ax.set_xlabel("funding a short received, % a year (2026, annualised)")
    ax.set_title("Who pays whom: funding for a short position, 2026")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    p = assets / "shorts_fig4_carry.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)
    return paths


def main() -> None:
    action = sys.argv[1] if len(sys.argv) > 1 else "analyze"
    if action == "fetch":
        fetch()
        return
    res = analyze()
    (OUT / "results_shorts.json").write_text(json.dumps(res, indent=1, default=float))
    for p in charts(res):
        print("wrote", p.relative_to(REPO))
    print("wrote research/results_shorts.json")


if __name__ == "__main__":
    main()
