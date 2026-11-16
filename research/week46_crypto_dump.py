"""Week of 9-14 Nov 2026: what the tape says about the crypto dump, Nvidia and the Anthropic IPO.

    python research/week46_crypto_dump.py fetch     # Polymarket clocks, Binance OI, Yahoo -> data/week46/
    python research/week46_crypto_dump.py analyze   # research/results_week46.json + assets/week46_*.png

Needs `tmr crossasset fetch --end 2026-11-14` first (1-minute perp klines). Yahoo serves 1-minute
bars for ~30 days only, so the macro 1m file must be fetched before mid-December 2026.
"""

from __future__ import annotations

import csv
import io
import json
import sys
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np

from tick_microstructure.research.data.store import TradfiStore
from tick_microstructure.research.utils.session import NY, Session, SessionCalendar

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "week46"
STORE = TradfiStore(REPO / "data" / "crossasset")
OUT = REPO / "research"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) tick-microstructure-research"}
WEEK0, WEEK1 = datetime(2026, 11, 9, tzinfo=UTC), datetime(2026, 11, 15, tzinfo=UTC)
CLOCKS = {
    "no_new_nvda_ceo": ("next-ceo-of-nvidia", "Will there be no new be CEO of NVIDIA by December 31, 2028?"),
    "anthropic_ipo_nov": (
        "in-which-month-will-anthropic-ipo",
        "Will Anthropic's initial public offering occur in November 2026 (ET)?",
    ),
    "anthropic_ipo_19nov": ("anthropic-ipo-date", "Will Anthropic IPO on November 19, 2026?"),
    "anthropic_flips_btc": (
        "will-anthropic-flip-btc-by-december-31",
        "Will Anthropic flip BTC by December 31?",
    ),
}
OI_SYMBOLS = ("BTCUSDT", "ETHUSDT")  # the TradFi perps' published OI series has discontinuities; not used
MACRO_1M = ("ZN=F", "NQ=F", "GC=F")
MACRO_D = ("^TNX", "DX-Y.NYB", "^VIX", "^SOX")
PERPS = (
    "BTCUSDT",
    "ETHUSDT",
    "NVDAUSDT",
    "MUUSDT",
    "AVGOUSDT",
    "TSMUSDT",
    "MSFTUSDT",
    "GOOGLUSDT",
    "AMZNUSDT",
    "METAUSDT",
    "AAPLUSDT",
    "QQQUSDT",
    "SPYUSDT",
    "XAUUSDT",
    "CLUSDT",
)
NEWS = {  # (label, UTC time) - minute of the move, taken from the price series themselves
    "nvda_afterhours": ("NVDA after-hours drop", "2026-11-11T22:00"),
    "nvda_ceo_clock": ("'no new NVIDIA CEO' collapses", "2026-11-12T13:50"),
    "ipo_19nov_jump": ("'Anthropic IPO on 19 Nov' jumps", "2026-11-10T11:40"),
    "flip_btc_drop": ("'Anthropic flips BTC' drops", "2026-11-10T12:30"),
    "ipo_19nov_mon": ("'Anthropic IPO on 19 Nov' rises", "2026-11-09T20:34"),
}


# ───────────────────────────── fetch ─────────────────────────────


def _yahoo(c: httpx.Client, tk: str, interval: str, p1: int, p2: int) -> list[tuple[int, float]]:
    r = c.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{tk}",
        params={"interval": interval, "period1": p1, "period2": p2, "includePrePost": "true"},
    )
    res = (r.json().get("chart", {}).get("result") or [None])[0] if r.status_code == 200 else None
    if not res or not res.get("timestamp"):
        return []
    return [
        (t, v) for t, v in zip(res["timestamp"], res["indicators"]["quote"][0]["close"], strict=True) if v
    ]


def fetch() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    start, end = datetime(2026, 10, 19, tzinfo=UTC), WEEK1
    with httpx.Client(timeout=60, headers=UA) as c:
        clocks = {}
        for key, (slug, question) in CLOCKS.items():
            ev = c.get("https://gamma-api.polymarket.com/events", params={"slug": slug}).json()[0]
            m = next(m for m in ev["markets"] if m["question"] == question)
            token = json.loads(m["clobTokenIds"])[0]
            hist: dict[int, float] = {}
            t = int(datetime(2026, 11, 2, tzinfo=UTC).timestamp())
            while t < end.timestamp():  # the endpoint caps the span per request
                r = c.get(
                    "https://clob.polymarket.com/prices-history",
                    params={"market": token, "startTs": t, "endTs": t + 3 * 86_400, "fidelity": 1},
                )
                hist |= {
                    h["t"]: h["p"] for h in (r.json().get("history", []) if r.status_code == 200 else [])
                }
                t += 3 * 86_400
            clocks[key] = {
                "slug": slug,
                "question": question,
                "created": m.get("createdAt"),
                "rules": ev.get("description", ""),
                "history": sorted(hist.items()),
            }
        (DATA / "polymarket_clocks.json").write_text(json.dumps(clocks))

        oi = {}
        for sym in OI_SYMBOLS:
            rows, d = [], datetime(2026, 11, 2, tzinfo=UTC).date()
            while d < end.date():
                r = c.get(
                    f"https://data.binance.vision/data/futures/um/daily/metrics/{sym}/{sym}-metrics-{d}.zip"
                )
                if r.status_code == 200:
                    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                        rows += list(csv.DictReader(io.StringIO(zf.read(zf.namelist()[0]).decode())))
                d += timedelta(days=1)
            oi[sym] = [(r["create_time"], float(r["sum_open_interest"])) for r in rows]
        (DATA / "binance_open_interest.json").write_text(json.dumps(oi))

        macro: dict[str, list] = {}
        p2 = int(end.timestamp())
        for tk in MACRO_1M:
            rows: dict[int, float] = {}
            for back in (27, 20, 13, 6):
                p1 = p2 - back * 86_400
                rows |= dict(_yahoo(c, tk, "1m", p1, min(p2, p1 + 7 * 86_400)))
            macro[tk] = sorted(rows.items())
        for tk in MACRO_D:
            macro[tk + "@1d"] = _yahoo(c, tk, "1d", int(start.timestamp()), p2)
        (DATA / "yahoo_macro.json").write_text(json.dumps(macro))
    print("fetched:", sorted(p.name for p in DATA.iterdir()))


# ───────────────────────────── analysis ─────────────────────────────


class Tape:
    def __init__(self) -> None:
        self.bars = {s: STORE.bars("klines", s) for s in PERPS}

    def px(self, sym: str, t_ms: float) -> float:
        """Perp price at t (close of the bar ending at t)."""
        b = self.bars[sym]
        i = int(np.searchsorted(b.t, t_ms - 60_000))
        return float(b.close[min(i, b.t.size - 1)])

    def ret(self, sym: str, t0: float, t1: float) -> float:
        return (self.px(sym, t1) / self.px(sym, t0) - 1) * 100


def ms(s: str) -> float:
    return datetime.fromisoformat(s).replace(tzinfo=UTC).timestamp() * 1000


def step_series(rows: list, t_ms: np.ndarray, max_gap_ms: float | None = None) -> np.ndarray:
    t = np.array([r[0] for r in rows], dtype=np.float64) * 1000
    v = np.array([r[1] for r in rows], dtype=np.float64)
    i = np.searchsorted(t, t_ms, side="right") - 1
    out = v[np.maximum(i, 0)]
    bad = i < 0
    if max_gap_ms is not None:
        bad |= t_ms - t[np.maximum(i, 0)] > max_gap_ms
    return np.where(bad, np.nan, out)


def placebo_rank(tape: Tape, cal: SessionCalendar, t: float, minutes: int, rng: np.random.Generator) -> dict:
    move = tape.ret("BTCUSDT", t, t + minutes * 60_000)
    code = int(cal.classify(np.array([t]))[0])
    grid = np.arange(ms("2026-11-01T00:00"), WEEK1.timestamp() * 1000 - minutes * 60_000, 60_000)
    draws = rng.choice(grid[cal.classify(grid) == code], 3000)
    null = np.array([tape.ret("BTCUSDT", d, d + minutes * 60_000) for d in draws])
    return {
        "btc_pct": move,
        "session": Session(code).name.lower(),
        "percentile": float(np.mean(null <= move) * 100),
    }


def corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def analyze() -> dict:
    tape, cal = Tape(), SessionCalendar()
    rng = np.random.default_rng(46)
    clocks = json.loads((DATA / "polymarket_clocks.json").read_text())
    oi = json.loads((DATA / "binance_open_interest.json").read_text())
    macro = json.loads((DATA / "yahoo_macro.json").read_text())
    w0, w1 = WEEK0.timestamp() * 1000, WEEK1.timestamp() * 1000
    res: dict = {"window_utc": [WEEK0.isoformat(), WEEK1.isoformat()]}

    days = [WEEK0 + timedelta(days=k) for k in range(7)]
    res["daily_utc_pct"] = {
        s: {
            f"{d:%a %d}": tape.ret(s, d.timestamp() * 1000, (d + timedelta(days=1)).timestamp() * 1000)
            for d in days[:-1]
        }
        for s in PERPS
    }
    res["week_pct"] = {s: tape.ret(s, w0, w1) for s in PERPS}
    res["btc_usd"] = {"start": tape.px("BTCUSDT", w0), "end": tape.px("BTCUSDT", w1)}

    b = tape.bars["BTCUSDT"]
    m = (b.t >= w0 - 60_000) & (b.t < w1)
    lr = np.diff(np.log(b.close[m]))
    sess = cal.classify(b.t[m][1:])
    res["btc_log_pts_by_session"] = {
        Session(c).name.lower(): float(lr[sess == c].sum() * 100) for c in range(5)
    }
    res["btc_log_pts_by_session"]["total"] = float(lr.sum() * 100)

    # Nvidia & Anthropic news vs BTC, against random hours of the same session
    res["news_vs_btc_next_hour"] = {
        k: {"label": lab, "utc": ts, **placebo_rank(tape, cal, ms(ts), 60, rng)}
        for k, (lab, ts) in NEWS.items()
    }
    res["news_vs_btc_next_hour"]["nvda_afterhours_2h"] = {
        "label": "NVDA after-hours drop, two hours",
        "utc": NEWS["nvda_afterhours"][1],
        **placebo_rank(tape, cal, ms(NEWS["nvda_afterhours"][1]), 120, rng),
    }
    for k, (_, ts) in NEWS.items():
        t = ms(ts)
        res["news_vs_btc_next_hour"][k]["nvda_pct"] = tape.ret("NVDAUSDT", t, t + 3_600_000)
        res["news_vs_btc_next_hour"][k]["qqq_pct"] = tape.ret("QQQUSDT", t, t + 3_600_000)

    def path(t0: str, minutes: int, syms=("BTCUSDT", "ETHUSDT", "NVDAUSDT", "QQQUSDT")) -> dict:
        a = ms(t0)
        grid = a + np.arange(0, minutes + 1) * 60_000
        out = {"t": grid.tolist()}
        for s in syms:
            out[s] = [tape.ret(s, a, t) for t in grid]
        nb = tape.bars["NVDAUSDT"]
        out["NVDA_perp_usd_per_min"] = [float(nb.quote[int(np.searchsorted(nb.t, t - 60_000))]) for t in grid]
        return out

    res["nvda_windows"] = {
        "wed_afterhours": path("2026-11-11T21:00", 120),
        "thu_premarket": path("2026-11-12T13:30", 90),
    }

    # Did the week change how NVDA, QQQ and gold co-move with BTC? (5-minute returns, by session)
    def rets(sym: str, a: float, z: float) -> tuple[np.ndarray, np.ndarray]:
        g = np.arange(a, z, 300_000)
        bb = tape.bars[sym]
        lc = np.log(bb.close[np.minimum(np.searchsorted(bb.t, g - 60_000), bb.t.size - 1)])
        return g[1:], np.diff(lc)

    base0 = ms("2026-04-21T00:00")
    res["corr_with_btc_5m"] = {}
    for other in ("NVDAUSDT", "QQQUSDT", "XAUUSDT"):
        row = {}
        for label, (a, z) in (("baseline_21apr_8nov", (base0, w0)), ("this_week", (w0, w1))):
            g, rb = rets("BTCUSDT", a, z)
            _, ro = rets(other, a, z)
            s = cal.classify(g - 300_000)
            row[label] = {Session(c).name.lower(): corr(rb[s == c], ro[s == c]) for c in (0, 1, 3, 4)} | {
                "all": corr(rb, ro)
            }
        res["corr_with_btc_5m"][other] = row
    g1 = np.arange(w0, w1, 60_000)
    bt = np.diff(np.log([tape.px("BTCUSDT", t) for t in g1]))
    nv = np.diff(np.log([tape.px("NVDAUSDT", t) for t in g1]))
    res["nvda_btc_leadlag_1m"] = {
        str(k): corr(nv[: nv.size - k], bt[k:]) if k >= 0 else corr(nv[-k:], bt[: bt.size + k])
        for k in range(-3, 4)
    }

    # Leverage: open interest in contracts across the legs, and taker selling vs the same weekday
    def oi_at(sym: str, t: float) -> float:
        rows = oi[sym]
        ts = np.array([datetime.fromisoformat(r[0]).replace(tzinfo=UTC).timestamp() * 1000 for r in rows])
        return float(rows[int(np.searchsorted(ts, t, side="right")) - 1][1])

    legs = {
        "tue_us_morning": ("2026-11-10T12:00", "2026-11-10T18:00"),
        "thu_nvda_news": ("2026-11-12T12:00", "2026-11-12T16:00"),
        "fri_overnight": ("2026-11-13T02:00", "2026-11-13T07:00"),
        "saturday": ("2026-11-14T00:00", "2026-11-15T00:00"),
        "week": ("2026-11-09T00:00", "2026-11-15T00:00"),
    }
    res["legs"] = {}
    for k, (a, z) in legs.items():
        row = {s: tape.ret(s, ms(a), ms(z)) for s in ("BTCUSDT", "ETHUSDT", "NVDAUSDT", "QQQUSDT")}
        row |= {f"oi_{s}": (oi_at(s, ms(z)) / oi_at(s, ms(a)) - 1) * 100 for s in OI_SYMBOLS}
        res["legs"][k] = row
    res["btc_taker_sell_share"] = {}
    for d in days[:-1]:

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

    # News clocks across the week
    res["clocks"] = {}
    for k, v in clocks.items():
        h = v["history"]
        res["clocks"][k] = {
            "question": v["question"],
            "created": v["created"],
            "first_point_utc": datetime.fromtimestamp(h[0][0], UTC).isoformat() if h else None,
            "at_week_start": float(step_series(h, np.array([w0]))[0]),
            "at_week_end": float(step_series(h, np.array([w1]))[0]),
        }
    res["clocks"]["no_new_nvda_ceo"]["rules_excerpt"] = clocks["no_new_nvda_ceo"]["rules"][:300]

    # Rates, dollar, Nasdaq futures, gold: daily levels and the 5-minute link with BTC
    res["macro_daily"] = {
        tk.removesuffix("@1d"): {datetime.fromtimestamp(t, UTC).strftime("%m-%d"): v for t, v in rows}
        for tk, rows in macro.items()
        if tk.endswith("@1d")
    }
    res["btc_vs_futures_5m"] = {}
    for label, (a, z) in (
        ("19-25 Oct", ("2026-10-19T00:00", "2026-10-26T00:00")),
        ("26 Oct-1 Nov", ("2026-10-26T00:00", "2026-11-02T00:00")),
        ("2-8 Nov", ("2026-11-02T00:00", "2026-11-09T00:00")),
        ("9-13 Nov", ("2026-11-09T00:00", "2026-11-14T00:00")),
    ):
        g = np.arange(ms(a), ms(z), 300_000)
        rb = np.diff(np.log([tape.px("BTCUSDT", t) for t in g]))
        fut = {tk: np.diff(np.log(step_series(macro[tk], g, 120_000))) for tk in MACRO_1M}
        ok = np.all([np.isfinite(v) for v in fut.values()], axis=0)
        res["btc_vs_futures_5m"][label] = {"n": int(ok.sum())} | {
            tk: corr(rb[ok], v[ok]) for tk, v in fut.items()
        }
    res["fri_overnight_futures_pct"] = {
        tk: float(
            (
                step_series(macro[tk], np.array([ms("2026-11-13T07:00")]), 120_000)[0]
                / step_series(macro[tk], np.array([ms("2026-11-13T02:00")]), 120_000)[0]
                - 1
            )
            * 100
        )
        for tk in MACRO_1M
    }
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
        "BTCUSDT": "#ef6c00",
        "ETHUSDT": "#ffb74d",
        "NVDAUSDT": "#2e7d32",
        "QQQUSDT": "#7e57c2",
        "AVGOUSDT": "#9ccc65",
        "XAUUSDT": "#c9a227",
    }
    names = {
        "BTCUSDT": "BTC",
        "ETHUSDT": "ETH",
        "NVDAUSDT": "NVDA",
        "QQQUSDT": "QQQ",
        "AVGOUSDT": "AVGO",
        "XAUUSDT": "gold",
    }
    def ny(ts):
        return [datetime.fromtimestamp(t / 1000, UTC).astimezone(NY).replace(tzinfo=None) for t in ts]
    paths = []

    # Fig 1: the week, hourly, with session shading and the news minutes
    w0 = WEEK0.timestamp() * 1000
    grid = w0 + np.arange(0, 6 * 24 + 1) * 3_600_000
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = ny(grid)
    s = cal.classify(grid - 60_000)
    for k in range(len(grid) - 1):
        if s[k] == Session.RTH:
            ax.axvspan(x[k], x[k + 1], color="#e3f2fd", lw=0, zorder=0)
        elif s[k] == Session.CLOSED:
            ax.axvspan(x[k], x[k + 1], color="#eeeeee", lw=0, zorder=0)
    for sym in ("BTCUSDT", "ETHUSDT", "NVDAUSDT", "QQQUSDT", "AVGOUSDT", "XAUUSDT"):
        ax.plot(
            x,
            [tape.ret(sym, w0, t) for t in grid],
            color=colours[sym],
            lw=2.2 if sym in ("BTCUSDT", "NVDAUSDT") else 1.3,
            label=names[sym],
        )
    for key in ("nvda_afterhours", "nvda_ceo_clock", "ipo_19nov_jump"):
        t = ms(NEWS[key][1])
        ax.axvline(ny([t])[0], color="#455a64", lw=0.8, ls="--")
        ax.text(
            ny([t])[0],
            ax.get_ylim()[1] if False else 13,
            " " + NEWS[key][0],
            rotation=90,
            va="top",
            fontsize=7,
            color="#455a64",
        )
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("% since Mon 9 Nov 00:00 UTC")
    ax.set_title("9-14 Nov 2026, Binance perps. Blue: US regular hours. Grey: US market closed")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d\n%H:%M ET"))
    ax.legend(fontsize=8, ncol=3, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = assets / "week46_fig1_week.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    # Fig 2: where BTC's drop happened, by US session
    split = res["btc_log_pts_by_session"]
    order = ["rth", "pre", "post", "overnight", "closed"]
    labels = ["regular hours", "pre-market", "post-market", "overnight", "weekend"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    vals = [split[k] for k in order]
    bars = ax.bar(labels, vals, color=["#7e57c2" if v > 0 else "#ef6c00" for v in vals])
    ax.bar_label(bars, labels=[f"{v:+.1f}" for v in vals], padding=3)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("BTC log return, points")
    ax.set_title(f"Where BTC's {split['total']:.1f}-point week happened (US session of each minute)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p = assets / "week46_fig2_sessions.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    # Fig 3: the two Nvidia news windows, minute by minute
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=False)
    for ax, (key, title) in zip(
        axes,
        (
            ("wed_afterhours", "Wed 11 Nov after the close"),
            ("thu_premarket", "Thu 12 Nov, 'no new CEO' collapses at 08:50 ET"),
        ),
        strict=True,
    ):
        w = res["nvda_windows"][key]
        xx = ny(w["t"])
        for sym in ("NVDAUSDT", "QQQUSDT", "BTCUSDT", "ETHUSDT"):
            ax.plot(
                xx,
                w[sym],
                color=colours[sym],
                lw=2 if sym in ("NVDAUSDT", "BTCUSDT") else 1.2,
                label=names[sym],
                drawstyle="steps-post",
            )
        ax.axhline(0, color="black", lw=0.6)
        ax.set_title(title, fontsize=10)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("% since window start")
    axes[0].legend(fontsize=8)
    fig.suptitle("NVDA fell 8% after hours and 6% pre-market; BTC moved about 1% each time", fontsize=11)
    fig.tight_layout()
    p = assets / "week46_fig3_nvidia_news.png"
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
    (OUT / "results_week46.json").write_text(json.dumps(res, indent=1, default=float))
    for p in charts(res, Tape()):
        print("wrote", p.relative_to(REPO))
    print("wrote research/results_week46.json")


if __name__ == "__main__":
    main()
