"""Week of 16-22 Nov 2026: the stock-market sell-off, minute by minute, across crypto, equities and metals.

    python research/week47_market_selloff.py fetch     # Yahoo, Polymarket clocks, Binance OI -> data/week47/
    python research/week47_market_selloff.py analyze   # research/results_week47.json + assets/week47_*.png

Needs `tmr crossasset fetch --end 2026-11-22` first (1-minute perp klines). Yahoo serves 1-minute
bars for ~30 days only, so `fetch` must run before about 20 December 2026.
"""

from __future__ import annotations

import csv
import io
import json
import sys
import zipfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np

from tick_microstructure.research.data.store import TradfiStore
from tick_microstructure.research.utils.session import NY, Session, SessionCalendar

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "week47"
STORE = TradfiStore(REPO / "data" / "crossasset")
OUT = REPO / "research"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) tick-microstructure-research"}
WEEK0, WEEK1 = datetime(2026, 11, 16, tzinfo=UTC), datetime(2026, 11, 23, tzinfo=UTC)
FRI13, FRI20 = date(2026, 11, 13), date(2026, 11, 20)
CLOCK_SLUGS = (
    "anthropic-closes-below-ipo-price-by",
    "jensen-huang-rejoins-nvidia-byptptpt",
    "next-ceo-of-nvidia",
)
OI_SYMBOLS = ("BTCUSDT", "ETHUSDT")  # the TradFi perps' published OI series has discontinuities; not used
YAHOO_1M = ("ANT", "NVDA", "ES=F", "NQ=F", "ZN=F", "GC=F", "^VIX", "BTC-USD")
YAHOO_1D = (
    "ANT", "^GSPC", "^IXIC", "^SOX", "^VIX", "^TNX", "DX-Y.NYB", "GC=F", "SI=F", "CL=F",
    "NVDA", "SPY", "QQQ", "RSP", "^N225", "^TWII", "^KS11",
)  # fmt: skip
PERPS = (
    "BTCUSDT", "ETHUSDT", "NVDAUSDT", "MUUSDT", "TSMUSDT", "AVGOUSDT", "INTCUSDT", "MSFTUSDT",
    "GOOGLUSDT", "AMZNUSDT", "METAUSDT", "AAPLUSDT", "TSLAUSDT", "PLTRUSDT", "BABAUSDT",
    "QQQUSDT", "SPYUSDT", "XAUUSDT", "XAGUSDT", "CLUSDT", "COPPERUSDT",
)  # fmt: skip
EVENTS = {  # (label, UTC start, minutes) - times are public: the earnings print, ANT's first trade, the bell
    "nvda_earnings": ("Tue 17 Nov, Nvidia reports after the close", "2026-11-17T21:00", 120),
    "ant_open": ("Thu 19 Nov, Anthropic (ANT) first trade 11:48 ET", "2026-11-19T16:30", 90),
    "fri_open": ("Fri 20 Nov, the opening bell", "2026-11-20T14:00", 120),
    "fri_close": ("Fri 20 Nov, the last two hours", "2026-11-20T19:00", 120),
    "fri_night": ("Fri 20 Nov night, every US market shut", "2026-11-21T02:30", 120),
}
ANT_FIRST_TRADE = "2026-11-19T16:48"


# ───────────────────────────── fetch ─────────────────────────────


def _yahoo(c: httpx.Client, tk: str, interval: str, p1: int, p2: int) -> list[tuple[int, float, float]]:
    r = c.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{tk}",
        params={"interval": interval, "period1": p1, "period2": p2, "includePrePost": "true"},
    )
    res = (r.json().get("chart", {}).get("result") or [None])[0] if r.status_code == 200 else None
    if not res or not res.get("timestamp"):
        return []
    q = res["indicators"]["quote"][0]
    vol = q.get("volume") or [None] * len(q["close"])
    return [(t, cl, v) for t, cl, v in zip(res["timestamp"], q["close"], vol, strict=True) if cl]


def fetch() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    p2 = int(WEEK1.timestamp())
    with httpx.Client(timeout=60, headers=UA) as c:
        yahoo: dict[str, list] = {}
        for tk in YAHOO_1M:  # 1-minute bars, stamped at the bar's open
            rows: dict[int, tuple] = {}
            for back in (27, 20, 13, 6):
                a = p2 - back * 86_400
                rows |= {t: (cl, v) for t, cl, v in _yahoo(c, tk, "1m", a, min(p2, a + 7 * 86_400))}
            yahoo[tk] = sorted((t, cl, v) for t, (cl, v) in rows.items())
        for tk in YAHOO_1D:
            yahoo[tk + "@1d"] = _yahoo(c, tk, "1d", int(datetime(2026, 8, 1, tzinfo=UTC).timestamp()), p2)
        (DATA / "yahoo.json").write_text(json.dumps(yahoo))

        clocks = {}
        for slug in CLOCK_SLUGS:
            ev = c.get("https://gamma-api.polymarket.com/events", params={"slug": slug}).json()[0]
            for m in ev["markets"]:
                if float(m.get("volume") or 0) < 20_000:
                    continue
                token = json.loads(m["clobTokenIds"])[0]
                hist: dict[int, float] = {}
                t = int(datetime(2026, 11, 13, tzinfo=UTC).timestamp())
                while t < p2:  # the endpoint caps the span per request
                    r = c.get(
                        "https://clob.polymarket.com/prices-history",
                        params={"market": token, "startTs": t, "endTs": t + 3 * 86_400, "fidelity": 1},
                    )
                    hist |= {
                        h["t"]: h["p"] for h in (r.json().get("history", []) if r.status_code == 200 else [])
                    }
                    t += 3 * 86_400
                clocks[f"{slug}::{m['question']}"] = {
                    "created": m.get("createdAt"),
                    "rules": ev.get("description", ""),
                    "history": sorted(hist.items()),
                }
        (DATA / "polymarket_clocks.json").write_text(json.dumps(clocks))

        oi = {}
        for sym in OI_SYMBOLS:
            rows_oi, d = [], datetime(2026, 11, 9, tzinfo=UTC).date()
            while d < WEEK1.date():
                r = c.get(
                    f"https://data.binance.vision/data/futures/um/daily/metrics/{sym}/{sym}-metrics-{d}.zip"
                )
                if r.status_code == 200:
                    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                        rows_oi += list(csv.DictReader(io.StringIO(zf.read(zf.namelist()[0]).decode())))
                d += timedelta(days=1)
            oi[sym] = [(x["create_time"], float(x["sum_open_interest"])) for x in rows_oi]
        (DATA / "binance_open_interest.json").write_text(json.dumps(oi))
    print("fetched:", sorted(p.name for p in DATA.iterdir()))


# ───────────────────────────── analysis ─────────────────────────────


def ms(s: str) -> float:
    return datetime.fromisoformat(s).replace(tzinfo=UTC).timestamp() * 1000


def corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


class Tape:
    """Perp closes and Yahoo 1-minute closes, both read as 'price at the end of the minute ending at t'."""

    def __init__(self) -> None:
        self.bars = {s: STORE.bars("klines", s) for s in PERPS}
        self.yahoo = json.loads((DATA / "yahoo.json").read_text())
        self._yt = {k: np.array([r[0] for r in v], dtype=np.float64) * 1000 for k, v in self.yahoo.items()}

    def px(self, src: str, t_ms: float) -> float:
        if src in self.bars:
            b = self.bars[src]
            return float(b.close[min(int(np.searchsorted(b.t, t_ms - 60_000)), b.t.size - 1)])
        ts = self._yt[src]  # Yahoo stamps a bar at its open, so the bar ending at t opened at t - 1m
        i = int(np.searchsorted(ts, t_ms - 60_000, side="right")) - 1
        if i < 0 or t_ms - 60_000 - ts[i] > 180_000:
            return float("nan")
        return float(self.yahoo[src][i][1])

    def ret(self, src: str, t0: float, t1: float) -> float:
        return (self.px(src, t1) / self.px(src, t0) - 1) * 100


def null_moves(tape: Tape, src: str, grid: np.ndarray, minutes: int, rng: np.random.Generator) -> np.ndarray:
    draws = rng.choice(grid, 3000)
    out = np.array([tape.ret(src, d, d + minutes * 60_000) for d in draws])
    return out[np.isfinite(out)]


def analyze() -> dict:
    tape, cal = Tape(), SessionCalendar()
    rng = np.random.default_rng(47)
    clocks = json.loads((DATA / "polymarket_clocks.json").read_text())
    oi = json.loads((DATA / "binance_open_interest.json").read_text())
    w0, w1 = WEEK0.timestamp() * 1000, WEEK1.timestamp() * 1000
    f13, f20 = cal.close_ms(FRI13), cal.close_ms(FRI20)
    res: dict = {"window_utc": [WEEK0.isoformat(), WEEK1.isoformat()]}

    # The week three ways: US close to US close, the five US days, the weekend after
    res["perp_pct"] = {
        s: {
            "fri13_close_to_fri20_close": tape.ret(s, f13, f20),
            "mon_utc_to_fri20_close": tape.ret(s, w0, f20),
            "fri20_close_to_sun_end": tape.ret(s, f20, w1),
            "mon_to_sun_utc": tape.ret(s, w0, w1),
        }
        for s in PERPS
    }
    b = tape.bars["BTCUSDT"]
    m = (b.t >= f20) & (b.t < w1)
    i = int(np.argmin(b.close[m]))
    res["btc_usd"] = {
        "mon_utc": tape.px("BTCUSDT", w0),
        "fri20_close": tape.px("BTCUSDT", f20),
        "low": float(b.close[m][i]),
        "low_ny": datetime.fromtimestamp(b.t[m][i] / 1000 + 60, UTC).astimezone(NY).isoformat(),
        "sun_end": tape.px("BTCUSDT", w1),
    }

    # US close-to-close days, and their size against the trailing 60 sessions
    tds = cal.trading_days(date(2026, 8, 1), FRI20)
    res["us_daily"] = {}
    for s in ("BTCUSDT", "ETHUSDT", "SPYUSDT", "QQQUSDT", "NVDAUSDT", "XAUUSDT"):
        lr = np.diff(np.log([tape.px(s, cal.close_ms(d)) for d in tds]))
        sd = lr[-66:-5].std()
        res["us_daily"][s] = {
            f"{d:%a %d}": {"pct": (np.exp(x) - 1) * 100, "sigma": x / sd}
            for d, x in zip(tds[-5:], lr[-5:], strict=True)
        }

    # Cash markets (Yahoo daily closes)
    res["cash_daily"] = {
        tk.removesuffix("@1d"): {
            datetime.fromtimestamp(t, UTC).strftime("%m-%d"): v
            for t, v, _ in rows
            if t >= datetime(2026, 11, 12, tzinfo=UTC).timestamp()
        }
        for tk, rows in tape.yahoo.items()
        if tk.endswith("@1d")
    }

    # Where the week's log return came from, by the US session of each minute
    res["log_pts_by_session"] = {}
    for s in ("BTCUSDT", "ETHUSDT", "QQQUSDT", "NVDAUSDT", "XAUUSDT"):
        bb = tape.bars[s]
        mm = (bb.t >= w0 - 60_000) & (bb.t < w1)
        lr = np.diff(np.log(bb.close[mm]))
        sess = cal.classify(bb.t[mm][1:])
        res["log_pts_by_session"][s] = {
            Session(c).name.lower(): float(lr[sess == c].sum() * 100) for c in range(5)
        }
        res["log_pts_by_session"][s]["total"] = float(lr.sum() * 100)

    # Minute paths around the public moments
    srcs = ("BTCUSDT", "ETHUSDT", "NVDAUSDT", "QQQUSDT", "SPYUSDT", "XAUUSDT", "ES=F", "ZN=F", "GC=F", "ANT")
    res["windows"] = {}
    for k, (label, t0, minutes) in EVENTS.items():
        a = ms(t0)
        grid = a + np.arange(0, minutes + 1) * 60_000
        res["windows"][k] = {"label": label, "t": grid.tolist()} | {
            s: [tape.ret(s, a, t) for t in grid] for s in srcs
        }

    # Friday's opening hour: when did each market first trade 1% below its 09:30 price?
    o = cal.open_ms(FRI20)
    res["fri_open_first_minus1pct_min"] = {}
    for s in ("NVDAUSDT", "ETHUSDT", "BTCUSDT", "QQQUSDT", "GC=F", "SPYUSDT", "ES=F"):
        hit = next((k for k in range(1, 91) if tape.ret(s, o, o + k * 60_000) <= -1), None)
        res["fri_open_first_minus1pct_min"][s] = hit

    # Anthropic's first trade and the market: moves after 11:48 ET vs random regular-hours windows
    rth = np.arange(ms("2026-11-02T14:30"), cal.close_ms(FRI20), 60_000)
    rth = rth[cal.classify(rth) == Session.RTH]
    t = ms(ANT_FIRST_TRADE)
    res["ant_first_trade"] = {}
    for s in ("ES=F", "NVDAUSDT", "QQQUSDT", "BTCUSDT"):
        for minutes in (15, 30, 60):
            mv = tape.ret(s, t, t + minutes * 60_000)
            null = null_moves(tape, s, rth, minutes, rng)
            res["ant_first_trade"][f"{s}_{minutes}m"] = {
                "pct": mv,
                "percentile": float(np.mean(null <= mv) * 100),
            }
    res["ant_first_trade"]["ant_first_bar"] = tape.px("ANT", t + 60_000)

    # BTC's next hour after each moment, against random hours of the same US session (1-22 Nov)
    res["btc_next_hour"] = {}
    for k, ts in (
        ("nvda_earnings_print", "2026-11-17T21:20"),
        ("ant_first_trade", ANT_FIRST_TRADE),
        ("fri_open", "2026-11-20T14:30"),
        ("fri_night_2208_et", "2026-11-21T03:08"),
    ):
        tt = ms(ts)
        code = int(cal.classify(np.array([tt]))[0])
        grid = np.arange(ms("2026-11-01T00:00"), w1 - 3_600_000, 60_000)
        null = null_moves(tape, "BTCUSDT", grid[cal.classify(grid) == code], 60, rng)
        mv = tape.ret("BTCUSDT", tt, tt + 3_600_000)
        res["btc_next_hour"][k] = {
            "utc": ts,
            "session": Session(code).name.lower(),
            "btc_pct": mv,
            "percentile": float(np.mean(null <= mv) * 100),
        }

    # Did crypto lead or lag stocks? 1-minute returns in US regular hours
    def rets_1m(src: str, a: float, z: float) -> tuple[np.ndarray, np.ndarray]:
        g = np.arange(a, z, 60_000)
        return g[1:], np.diff(np.log([tape.px(src, x) for x in g]))

    res["leadlag_rth_1m"] = {}
    for label, (a, z) in (("27 Oct-13 Nov", ("2026-10-27T00:00", "2026-11-14T00:00")),
                          ("16-20 Nov", ("2026-11-16T00:00", "2026-11-21T00:00"))):  # fmt: skip
        g, rb = rets_1m("BTCUSDT", ms(a), ms(z))
        in_rth = cal.classify(g - 60_000) == Session.RTH
        row = {}
        for src in ("ES=F", "QQQUSDT"):
            _, rx = rets_1m(src, ms(a), ms(z))
            for k in (-2, -1, 0, 1, 2):  # k < 0: the stock market moved first
                if k >= 0:
                    x, y, mk = rb[: rb.size - k], rx[k:], in_rth[: rb.size - k]
                else:
                    x, y, mk = rb[-k:], rx[: rx.size + k], in_rth[-k:]
                row[f"{src}_{k:+d}"] = corr(x[mk], y[mk])
        res["leadlag_rth_1m"][label] = row

    # The 5-minute link between BTC, stock futures, Treasury futures and gold, week by week
    res["corr_5m"] = {}
    for label, (a, z) in (
        ("26 Oct-1 Nov", ("2026-10-26T00:00", "2026-11-02T00:00")),
        ("2-8 Nov", ("2026-11-02T00:00", "2026-11-09T00:00")),
        ("9-13 Nov", ("2026-11-09T00:00", "2026-11-14T00:00")),
        ("16-20 Nov", ("2026-11-16T00:00", "2026-11-21T00:00")),
    ):
        g = np.arange(ms(a), ms(z), 300_000)
        r = {s: np.diff(np.log([tape.px(s, x) for x in g])) for s in ("BTCUSDT", "ES=F", "ZN=F", "GC=F")}
        ok = np.all([np.isfinite(v) for v in r.values()], axis=0)
        res["corr_5m"][label] = {
            "n": int(ok.sum()),
            "btc_es": corr(r["BTCUSDT"][ok], r["ES=F"][ok]),
            "btc_zn": corr(r["BTCUSDT"][ok], r["ZN=F"][ok]),
            "btc_gold": corr(r["BTCUSDT"][ok], r["GC=F"][ok]),
            "gold_es": corr(r["GC=F"][ok], r["ES=F"][ok]),
            "zn_es": corr(r["ZN=F"][ok], r["ES=F"][ok]),
        }

    # Leverage: open interest in contracts across the legs, and taker selling vs the same weekday
    def oi_at(sym: str, tt: float) -> float:
        rows = oi[sym]
        ts = np.array([datetime.fromisoformat(x[0]).replace(tzinfo=UTC).timestamp() * 1000 for x in rows])
        return float(rows[int(np.searchsorted(ts, tt, side="right")) - 1][1])

    legs = {
        "week": ("2026-11-16T00:00", "2026-11-23T00:00"),
        "thu_rth": ("2026-11-19T14:30", "2026-11-19T21:00"),
        "fri_rth": ("2026-11-20T14:30", "2026-11-20T21:00"),
        "fri_close_to_sat_0600": ("2026-11-20T21:00", "2026-11-21T06:00"),
        "weekend_rebound": ("2026-11-21T06:00", "2026-11-23T00:00"),
    }
    res["legs"] = {
        k: {s: tape.ret(s, ms(a), ms(z)) for s in OI_SYMBOLS}
        | {f"oi_{s}": (oi_at(s, ms(z)) / oi_at(s, ms(a)) - 1) * 100 for s in OI_SYMBOLS}
        for k, (a, z) in legs.items()
    }
    res["btc_taker_sell_share"] = {}
    for d in [WEEK0 + timedelta(days=k) for k in range(7)]:

        def share(day: datetime) -> tuple[float, float]:
            a, z = day.timestamp() * 1000, (day + timedelta(days=1)).timestamp() * 1000
            mm = (b.t >= a) & (b.t < z)
            return 1 - b.taker_buy_quote[mm].sum() / b.quote[mm].sum(), b.quote[mm].sum()

        s, v = share(d)
        base = np.array([share(d - timedelta(weeks=k)) for k in range(1, 9)])
        res["btc_taker_sell_share"][f"{d:%a %d}"] = {
            "pct": s * 100,
            "same_weekday_8w_mean": base[:, 0].mean() * 100,
            "same_weekday_8w_sd": base[:, 0].std() * 100,
            "volume_usd_bn": v / 1e9,
            "volume_x_usual": v / base[:, 1].mean(),
        }

    # Public clocks: the 'Anthropic closes below its IPO price' ladder, and the Nvidia CEO markets
    res["clocks"] = {}
    for k, v in clocks.items():
        h = [x for x in v["history"] if w0 / 1000 <= x[0] < w1 / 1000]
        if len(h) < 10:
            continue
        ts = np.array([x[0] for x in h]) * 1000
        p = np.array([x[1] for x in h])
        j = np.searchsorted(ts, ts + 1_800_000, side="right") - 1
        i = int(np.argmax(np.abs(p[j] - p)))
        res["clocks"][k.split("::")[1]] = {
            "week_start": float(p[0]),
            "week_end": float(p[-1]),
            "biggest_30m_move": [float(p[i]), float(p[j[i]])],
            "biggest_30m_move_ny": datetime.fromtimestamp(ts[i] / 1000, UTC).astimezone(NY).isoformat(),
        }
    res["nvda_rules_excerpt"] = next(v["rules"] for k, v in clocks.items() if k.startswith(CLOCK_SLUGS[1]))[
        :170
    ]
    return res


# ───────────────────────────── charts ─────────────────────────────


def charts(res: dict, tape: Tape) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    cal = SessionCalendar()
    assets = OUT / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    colours = {
        "BTCUSDT": "#ef6c00", "ETHUSDT": "#ffb74d", "NVDAUSDT": "#2e7d32", "QQQUSDT": "#7e57c2",
        "SPYUSDT": "#1565c0", "XAUUSDT": "#c9a227", "XAGUSDT": "#90a4ae", "ES=F": "#1565c0",
        "ZN=F": "#00897b", "GC=F": "#c9a227", "ANT": "#d81b60",
    }  # fmt: skip
    names = {
        "BTCUSDT": "BTC", "ETHUSDT": "ETH", "NVDAUSDT": "NVDA", "QQQUSDT": "QQQ", "SPYUSDT": "SPY",
        "XAUUSDT": "gold", "XAGUSDT": "silver", "ES=F": "S&P futures", "ZN=F": "10y T-note fut.",
        "GC=F": "gold futures", "ANT": "ANT",
    }  # fmt: skip

    def ny(ts):
        return [datetime.fromtimestamp(t / 1000, UTC).astimezone(NY).replace(tzinfo=None) for t in ts]

    paths = []

    # Fig 1: the week, hourly, with session shading
    w0 = WEEK0.timestamp() * 1000
    grid = w0 + np.arange(0, 7 * 24 + 1) * 3_600_000
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = ny(grid)
    s = cal.classify(grid - 60_000)
    for k in range(len(grid) - 1):
        if s[k] == Session.RTH:
            ax.axvspan(x[k], x[k + 1], color="#e3f2fd", lw=0, zorder=0)
        elif s[k] == Session.CLOSED:
            ax.axvspan(x[k], x[k + 1], color="#eeeeee", lw=0, zorder=0)
    for sym in ("BTCUSDT", "ETHUSDT", "NVDAUSDT", "QQQUSDT", "SPYUSDT", "XAUUSDT", "XAGUSDT"):
        ax.plot(
            x,
            [tape.ret(sym, w0, t) for t in grid],
            color=colours[sym],
            lw=2.2 if sym in ("BTCUSDT", "NVDAUSDT", "SPYUSDT") else 1.3,
            label=names[sym],
        )
    for t, lab in ((ms("2026-11-17T21:20"), "Nvidia reports"), (ms(ANT_FIRST_TRADE), "ANT first trade")):
        ax.axvline(ny([t])[0], color="#455a64", lw=0.8, ls="--")
        ax.text(ny([t])[0], -15.5, " " + lab, rotation=90, va="top", fontsize=7, color="#455a64")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("% since Mon 16 Nov 00:00 UTC")
    ax.set_title("16-22 Nov 2026, Binance perps. Blue: US regular hours. Grey: US market closed")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d\n%H:%M ET"))
    ax.legend(fontsize=8, ncol=4, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = assets / "week47_fig1_week.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    # Fig 2: where each market's week happened, by US session
    order = ["rth", "pre", "post", "overnight", "closed"]
    labels = ["regular hours", "pre-market", "post-market", "overnight", "weekend"]
    syms = ("BTCUSDT", "ETHUSDT", "QQQUSDT", "NVDAUSDT")
    fig, ax = plt.subplots(figsize=(9, 4.4))
    xs = np.arange(len(order))
    for j, sym in enumerate(syms):
        vals = [res["log_pts_by_session"][sym][k] for k in order]
        ax.bar(xs + (j - 1.5) * 0.2, vals, 0.2, color=colours[sym], label=names[sym])
    ax.set_xticks(xs, labels)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("log return, points (Mon-Sun)")
    ax.set_title("This time the selling came in US regular hours, for crypto too")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p = assets / "week47_fig2_sessions.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    # Fig 3: Thursday's first ANT trade, Friday's open, Friday night
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, key, srcs in (
        (axes[0], "ant_open", ("NVDAUSDT", "QQQUSDT", "ES=F", "BTCUSDT", "ETHUSDT")),
        (axes[1], "fri_open", ("NVDAUSDT", "QQQUSDT", "ES=F", "BTCUSDT", "ETHUSDT", "GC=F")),
        (axes[2], "fri_night", ("NVDAUSDT", "QQQUSDT", "BTCUSDT", "ETHUSDT", "XAUUSDT")),
    ):
        w = res["windows"][key]
        xx = ny(w["t"])
        for sym in srcs:
            ax.plot(
                xx, w[sym], color=colours[sym], lw=2 if sym in ("BTCUSDT", "ES=F") else 1.2,
                label=names[sym], drawstyle="steps-post",
            )  # fmt: skip
        ax.axhline(0, color="black", lw=0.6)
        ax.set_title(w["label"], fontsize=10)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower left")
    axes[0].axvline(ny([ms(ANT_FIRST_TRADE)])[0], color="#d81b60", lw=0.9, ls="--")
    axes[1].axvline(ny([cal.open_ms(FRI20)])[0], color="#455a64", lw=0.9, ls="--")
    axes[0].set_ylabel("% since window start (ET clock)")
    fig.tight_layout()
    p = assets / "week47_fig3_windows.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    # Fig 4: BTC's 5-minute correlation with stock futures, Treasuries and gold, week by week
    weeks = list(res["corr_5m"])
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    xs = np.arange(len(weeks))
    for j, (k, lab, col) in enumerate(
        (("btc_es", "BTC ~ S&P futures", "#1565c0"), ("btc_zn", "BTC ~ 10y T-note fut.", "#00897b"),
         ("btc_gold", "BTC ~ gold futures", "#c9a227"))
    ):  # fmt: skip
        vals = [res["corr_5m"][w][k] for w in weeks]
        bars = ax.bar(xs + (j - 1) * 0.27, vals, 0.27, color=col, label=lab)
        ax.bar_label(bars, labels=[f"{v:+.2f}" for v in vals], fontsize=7, padding=2)
    ax.set_xticks(xs, weeks)
    ax.set_ylim(-0.45, 0.85)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("correlation of 5-minute returns")
    ax.set_title("In the sell-off BTC traded closer to stocks, and bonds became the hedge")
    ax.legend(fontsize=8, loc="upper left", ncol=3)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p = assets / "week47_fig4_correlations.png"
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
    (OUT / "results_week47.json").write_text(json.dumps(res, indent=1, default=float))
    for p in charts(res, Tape()):
        print("wrote", p.relative_to(REPO))
    print("wrote research/results_week47.json")


if __name__ == "__main__":
    main()
