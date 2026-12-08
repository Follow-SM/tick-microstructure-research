"""The 'AI broke RSA' rumour, 25 Nov - 7 Dec 2026: the public storyline on X and the web vs crypto, stocks and
prediction markets, minute by minute.

    python research/rsa_rumour_study.py fetch     # Binance, Yahoo, Polymarket, X posts -> data/rsa/
    python research/rsa_rumour_study.py analyze   # research/results_rsa.json + assets/rsa_*.png

Yahoo serves 1-minute bars for ~30 days only, so `fetch` must run before about 1 January 2027.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np

from tick_microstructure.research.data.fetch import (
    YAHOO_HEADERS,
    FetchReport,
    _archive_csv,
    _bar_table,
    _funding,
)
from tick_microstructure.research.data.store import TradfiStore, day_range, read_columns, write_table
from tick_microstructure.research.utils.session import NY, Session, SessionCalendar

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "rsa"
STORE = TradfiStore(DATA)
OUT = REPO / "research"
START, END = date(2026, 11, 1), date(2026, 12, 7)
CRYPTO = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT")
TRADFI = ("QQQUSDT", "SPYUSDT", "NVDAUSDT", "XAUUSDT")
OI_SYMBOLS = ("BTCUSDT", "ETHUSDT")  # the TradFi perps' published OI series has discontinuities
YAHOO_1M = ("IONQ", "RGTI", "QBTS", "NET", "CRWD", "COIN", "MSTR", "IBIT", "ES=F", "NQ=F", "GC=F", "ZN=F")
CLOCK_SLUGS = (
    "will-rsa-2048-be-factored-by",
    "quantum-breaks-bitcoin-by",
    "will-satoshi-move-any-bitcoin-in-2026",
    "cloudflare-ceos-encryption-warning-what-was-found",
    "secp256k1-broken-by",
    "bitcoin-cryptography-broken-by",
)
# Public X posts in the storyline; the post time is encoded in the ID (snowflake), so it is exact.
X_POSTS = {
    "schawinski_its_real": 2125901694617964731,
    "bruckhoff_rumour": 2125947141730251005,
    "bruckhoff_call": 2126472666718613584,
    "musk_heard_it": 2127095392907248028,
    "moxie_surprised": 2127124315019903338,
    "curran_breakthrough": 2127127873802911864,
    "hoskinson_briefing": 2127217335815778703,
    "mixy1_paper_title": 2127374724791697629,
    "information_openai_warning": 2128164816128745570,
    "anthropic_joint_statement": 2128328091781226844,
    "prince_do_not_ignore": 2128329678633287903,
    "prince_rsa_or_ecc": 2128333858798186982,
    "musk_upgrade": 2128358091607642482,
    "bruckhoff_more_likely": 2128452499006751053,
    "drake_war_mode": 2128545577956782355,
    "polymarket_satoshi_4750": 2128903743504629762,
    "bruckhoff_ecdlp": 2129058407898300662,
}


def snowflake_ms(tid: int) -> int:
    return (tid >> 22) + 1288834974657


# ───────────────────────────── fetch ─────────────────────────────


async def _metrics(client: httpx.AsyncClient, sym: str, sem: asyncio.Semaphore, report: FetchReport) -> None:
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
    oi = np.array([float(r["sum_open_interest"] or "nan") for r in rows])
    order = np.argsort(t, kind="stable")
    write_table(STORE.table_path("metrics", sym), {"t": t[order], "oi": oi[order]})
    report.add("metrics")


async def _binance() -> FetchReport:
    report = FetchReport()
    sem = asyncio.Semaphore(8)
    async with httpx.AsyncClient(timeout=60, headers=YAHOO_HEADERS, follow_redirects=True) as client:
        tasks = [_bar_table(client, STORE, "klines", s, START, END, sem, report) for s in (*CRYPTO, *TRADFI)]
        tasks += [_metrics(client, s, sem, report) for s in OI_SYMBOLS]
        tasks += [_funding(client, STORE, s, START, END) for s in CRYPTO]
        await asyncio.gather(*tasks)
    return report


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
    report = asyncio.run(_binance())
    print("binance:", report.downloaded, {k: len(v) for k, v in report.missing.items()})
    p2 = int(datetime.combine(END + timedelta(days=1), datetime.min.time(), UTC).timestamp())
    with httpx.Client(timeout=60, headers=YAHOO_HEADERS) as c:
        yahoo: dict[str, list] = {}
        for tk in YAHOO_1M:  # 1-minute bars, stamped at the bar's open
            rows: dict[int, tuple] = {}
            for back in (28, 21, 14, 7):
                a = p2 - back * 86_400
                rows |= {t: (cl, v) for t, cl, v in _yahoo(c, tk, "1m", a, min(p2, a + 7 * 86_400))}
            yahoo[tk] = sorted((t, cl, v) for t, (cl, v) in rows.items())
            yahoo[tk + "@1d"] = _yahoo(c, tk, "1d", int(datetime(2026, 10, 1, tzinfo=UTC).timestamp()), p2)
        (DATA / "yahoo.json").write_text(json.dumps(yahoo))

        clocks = {}
        for slug in CLOCK_SLUGS:
            ev = c.get("https://gamma-api.polymarket.com/events", params={"slug": slug}).json()[0]
            for m in ev["markets"]:
                if float(m.get("volume") or 0) < 10_000:
                    continue
                token = json.loads(m["clobTokenIds"])[0]
                hist: dict[int, float] = {}
                t = int(datetime(2026, 11, 20, tzinfo=UTC).timestamp())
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
                    "volume": float(m.get("volume") or 0),
                    "rules": ev.get("description", ""),
                    "history": sorted(hist.items()),
                }
        (DATA / "polymarket_clocks.json").write_text(json.dumps(clocks))

        posts = {}
        for key, tid in X_POSTS.items():  # the public embed endpoint, as used by tweet embeds
            r = c.get("https://cdn.syndication.twimg.com/tweet-result", params={"id": tid, "token": "x"})
            d = r.json() if r.status_code == 200 and r.text.strip() else {}
            posts[key] = {
                "id": str(tid),
                "utc_ms": snowflake_ms(tid),
                "user": d.get("user", {}).get("screen_name"),
                "text": d.get("text"),
                "likes": d.get("favorite_count"),
            }
        (DATA / "x_posts.json").write_text(json.dumps(posts, indent=1))
    print("fetched:", sorted(p.name for p in DATA.iterdir()))


# ───────────────────────────── analysis ─────────────────────────────

# Web and on-chain clocks: Hacker News first-submission time (an upper bound on publication), GitHub commit
# time, the blog's own datePublished, and the block time of the on-chain transaction.
WEB_CLOCKS = {
    "factoring_rumour_on_hn": (
        "Reddit rumour that AI labs 'cracked factoring' reaches HN",
        "2026-11-25T15:08",
    ),
    "anthropic_lattice_papers": (
        "Anthropic publishes four lattice papers (GitHub commit)",
        "2026-11-30T20:54",
    ),
    "cloudflare_pq_still_safe": ("Cloudflare: 'Post-quantum cryptography is still safe'", "2026-12-01T01:04"),
    "nsa_advisory": ("NSA advisory and ONCD/NSA/CISA statement (first HN link)", "2026-12-02T15:52"),
    "valsorda_reading": (
        "Valsorda: 256-bit curves 'likely broken or significantly weaker' (HN)",
        "2026-12-02T19:24",
    ),
    "patoshi_tx_block": ("Patoshi-pattern 50 BTC coinbase spent (block 978,871)", "2026-12-05T10:53"),
    "labs_statement_dec5": (
        "Anthropic and OpenAI statement on 'weaknesses' (first HN link)",
        "2026-12-05T17:22",
    ),
}
PHASES = {
    "rumour": ("25 Nov -> NSA advisory", "2026-11-25T00:00", "2026-12-02T15:30"),
    "nsa_to_statement": (
        "NSA advisory -> tech firms' joint statement",
        "2026-12-02T15:30",
        "2026-12-03T03:18",
    ),
    "statement_to_satoshi_post": (
        "joint statement -> 'Satoshi-era coins moved' post",
        "2026-12-03T03:18",
        "2026-12-04T17:26",
    ),
    "satoshi_post_to_low": ("'Satoshi-era' post -> BTC low", "2026-12-04T17:26", "2026-12-05T13:09"),
    "low_to_monday": ("BTC low -> Mon 7 Dec 00:00", "2026-12-05T13:09", "2026-12-07T00:00"),
}
YAHOO_DAILY = ("IONQ", "RGTI", "QBTS", "NET", "CRWD", "IBIT", "MSTR", "COIN", "NQ=F", "ES=F", "GC=F")
SATOSHI_2026 = "will-satoshi-move-any-bitcoin-in-2026::Will Satoshi move any Bitcoin in 2026?"
CF_WARNING = "cloudflare-ceos-encryption-warning-what-was-found::Cloudflare warning revealed as"
KEY_CLOCKS = {
    "rsa2048_by_2026": "will-rsa-2048-be-factored-by::Will the RSA-2048 challenge number be factored by "
    "December 31, 2026?",
    "rsa2048_by_2028": "will-rsa-2048-be-factored-by::Will the RSA-2048 challenge number be factored by "
    "December 31, 2028?",
    "cf_warning_is_ecc": f"{CF_WARNING} an elliptic-curve weakness by March 31?",
    "cf_warning_is_rsa": f"{CF_WARNING} an RSA weakness by March 31?",
    "satoshi_moves_2026": SATOSHI_2026,
    "quantum_breaks_btc_2027": "quantum-breaks-bitcoin-by::Quantum breaks Bitcoin by December 31, 2027?",
}


def ms(s: str) -> float:
    return datetime.fromisoformat(s).replace(tzinfo=UTC).timestamp() * 1000


class Tape:
    def __init__(self) -> None:
        self.bars = {s: STORE.bars("klines", s) for s in (*CRYPTO, *TRADFI)}

    def px(self, sym: str, t_ms: float) -> float:
        b = self.bars[sym]
        return float(b.close[min(int(np.searchsorted(b.t, t_ms - 60_000)), b.t.size - 1)])

    def ret(self, sym: str, t0: float, t1: float) -> float:
        return (self.px(sym, t1) / self.px(sym, t0) - 1) * 100


def clock_at(hist: np.ndarray, t_ms: float) -> float:
    i = int(np.searchsorted(hist[:, 0], t_ms / 1000, side="right")) - 1
    return float(hist[i, 1]) if i >= 0 else float("nan")


def analyze() -> dict:
    tape, cal = Tape(), SessionCalendar()
    rng = np.random.default_rng(2048)
    posts = json.loads((DATA / "x_posts.json").read_text())
    clocks = json.loads((DATA / "polymarket_clocks.json").read_text())
    yahoo = json.loads((DATA / "yahoo.json").read_text())
    res: dict = {"x_posts": posts, "web_clocks": WEB_CLOCKS}

    res["phases"] = {
        k: {"label": lab, "from": a, "to": z} | {s: tape.ret(s, ms(a), ms(z)) for s in (*CRYPTO, *TRADFI)}
        for k, (lab, a, z) in PHASES.items()
    }
    res["btc_usd"] = {
        "nov25": tape.px("BTCUSDT", ms("2026-11-25T00:00")),
        "pre_nsa": tape.px("BTCUSDT", ms("2026-12-02T15:30")),
        "low": float(tape.bars["BTCUSDT"].low[tape.bars["BTCUSDT"].t >= ms("2026-11-25T00:00")].min()),
        "dec7": tape.px("BTCUSDT", ms("2026-12-07T00:00")),
    }

    # Stocks that trade on the story: % vs the 24 Nov close
    res["stocks_vs_nov24"] = {}
    for tk in YAHOO_DAILY:
        rows = yahoo[tk + "@1d"]
        base = next(c for t, c, _ in reversed(rows) if t < ms("2026-11-25T00:00") / 1000)
        res["stocks_vs_nov24"][tk] = {
            datetime.fromtimestamp(t, UTC).strftime("%m-%d"): (c / base - 1) * 100
            for t, c, _ in rows
            if t >= ms("2026-11-25T00:00") / 1000
        }

    # BTC after each public post, ranked against random times of the same US session (1 Nov - 6 Dec)
    grid = np.arange(ms("2026-11-01T00:00"), ms("2026-12-06T20:00"), 60_000)
    sessions = cal.classify(grid)

    def ranked(t0: float) -> dict:
        code = int(cal.classify(np.array([t0]))[0])
        out = {"btc_usd": tape.px("BTCUSDT", t0), "session": Session(code).name.lower()}
        for h in (60, 240):
            mv = tape.ret("BTCUSDT", t0, t0 + h * 60_000)
            draws = rng.choice(grid[sessions == code], 2000)
            null = np.array([tape.ret("BTCUSDT", d, d + h * 60_000) for d in draws])
            out[f"btc_{h // 60}h_pct"] = mv
            out[f"btc_{h // 60}h_percentile"] = float(np.mean(null <= mv) * 100)
        return out

    res["after_x_posts"] = {
        k: {"user": v["user"], "utc": datetime.fromtimestamp(v["utc_ms"] / 1000, UTC).isoformat()}
        | ranked(v["utc_ms"] // 60_000 * 60_000 + 60_000)
        for k, v in posts.items()
    }
    res["after_web_clocks"] = {
        k: {"label": lab, "utc": ts} | ranked(ms(ts)) for k, (lab, ts) in WEB_CLOCKS.items()
    }

    # The worst BTC hours, and the latest public clock in the two hours before each
    b = tape.bars["BTCUSDT"]
    m = b.t >= ms("2026-11-25T00:00")
    t, c = b.t[m], b.close[m]
    r60 = np.log(c[60:] / c[:-60])
    events = [(v["utc_ms"], f"@{v['user']}") for v in posts.values()]
    events += [(ms(ts), lab) for lab, ts in WEB_CLOCKS.values()]
    res["worst_btc_hours"], used = [], []
    for k in np.argsort(r60):
        if any(abs(k - u) < 120 for u in used):
            continue
        used.append(k)
        start = float(t[k] + 60_000)
        prior = [e for e in events if start - 7_200_000 <= e[0] <= start + 600_000]
        res["worst_btc_hours"].append(
            {
                "start_utc": datetime.fromtimestamp(start / 1000, UTC).isoformat(),
                "start_ny": datetime.fromtimestamp(start / 1000, UTC).astimezone(NY).isoformat(),
                "session": Session(int(cal.classify(np.array([start]))[0])).name.lower(),
                "btc_pct": float((np.exp(r60[k]) - 1) * 100),
                "eth_pct": tape.ret("ETHUSDT", start, start + 3_600_000),
                "qqq_pct": tape.ret("QQQUSDT", start, start + 3_600_000),
                "btc_volume_usd_bn": float(b.quote[m][k : k + 60].sum() / 1e9),
                "public_clocks_from_2h_before": [
                    (datetime.fromtimestamp(e[0] / 1000, UTC).strftime("%d %H:%M"), e[1]) for e in prior
                ],
            }
        )
        if len(used) == 8:
            break

    # Prediction markets, daily at 00:00 UTC
    days = [ms("2026-11-25T00:00") + k * 86_400_000 for k in range(13)]
    res["clocks_daily"] = {}
    for key, name in KEY_CLOCKS.items():
        h = np.array(clocks[name]["history"], dtype=float)
        res["clocks_daily"][key] = {
            datetime.fromtimestamp(d / 1000, UTC).strftime("%m-%d"): clock_at(h, d) for d in days
        }

    # Leverage and flow
    res["oi_by_phase_pct"] = {}
    for sym in OI_SYMBOLS:
        mt = read_columns(STORE.table_path("metrics", sym), ("t", "oi"))
        oi = lambda x, mt=mt: float(mt["oi"][np.searchsorted(mt["t"], x, side="right") - 1])  # noqa: E731
        res["oi_by_phase_pct"][sym] = {
            k: (oi(ms(z)) / oi(ms(a)) - 1) * 100 for k, (_, a, z) in PHASES.items()
        }
    res["btc_funding_bp"] = {
        datetime.fromtimestamp(x / 1000, UTC).strftime("%m-%d %H"): float(r * 1e4)
        for x, r in zip(*STORE.funding("BTCUSDT"), strict=True)
        if x >= ms("2026-11-28T00:00")
    }
    res["btc_daily_flow"] = {}
    for d in days[:12]:
        mm = (b.t >= d) & (b.t < d + 86_400_000)
        res["btc_daily_flow"][datetime.fromtimestamp(d / 1000, UTC).strftime("%m-%d")] = {
            "taker_sell_pct": float((1 - b.taker_buy_quote[mm].sum() / b.quote[mm].sum()) * 100),
            "volume_usd_bn": float(b.quote[mm].sum() / 1e9),
        }

    # Two minute-by-minute windows: the joint statement night, and the Patoshi coin moving
    sat = np.array(clocks[SATOSHI_2026]["history"], dtype=float)
    res["windows"] = {}
    for key, t0, minutes in (
        ("statement_night", "2026-12-03T03:00", 240),
        ("patoshi", "2026-12-05T10:10", 40),
    ):
        a = ms(t0)
        g = a + np.arange(minutes + 1) * 60_000
        res["windows"][key] = {"t": g.tolist(), "satoshi_2026": [clock_at(sat, x) for x in g]} | {
            s: [tape.ret(s, a, x) for x in g] for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "QQQUSDT")
        }
    return res


# ───────────────────────────── charts ─────────────────────────────


def charts(res: dict, tape: Tape) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    assets = OUT / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    utc = lambda ts: [datetime.fromtimestamp(x / 1000, UTC).replace(tzinfo=None) for x in ts]  # noqa: E731
    colours = {"BTCUSDT": "#ef6c00", "ETHUSDT": "#5c6bc0", "SOLUSDT": "#26a69a", "QQQUSDT": "#7e57c2",
               "XAUUSDT": "#c9a227"}  # fmt: skip
    names = {
        "BTCUSDT": "BTC",
        "ETHUSDT": "ETH",
        "SOLUSDT": "SOL",
        "QQQUSDT": "QQQ perp",
        "XAUUSDT": "gold perp",
    }
    paths = []

    # Fig 1: the two weeks, hourly, with the public clocks
    a = ms("2026-11-24T00:00")
    grid = a + np.arange(0, 13 * 24 + 1) * 3_600_000
    fig, ax = plt.subplots(figsize=(12, 5.6))
    for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "QQQUSDT", "XAUUSDT"):
        ax.plot(utc(grid), [tape.ret(sym, a, x) for x in grid], color=colours[sym],
                lw=2.2 if sym == "BTCUSDT" else 1.2, label=names[sym])  # fmt: skip
    marks = [
        (ms("2026-11-26T13:37"), "first 'RSA cracked' posts on X"),
        (ms("2026-11-29T17:40"), "Musk: 'heard this from a few people'"),
        (ms("2026-11-30T20:54"), "Anthropic lattice papers"),
        (ms("2026-12-02T15:52"), "NSA advisory"),
        (ms("2026-12-03T03:18"), "tech firms' joint statement"),
        (ms("2026-12-04T17:26"), "'Satoshi-era coins moved'"),
        (ms("2026-12-05T10:53"), "Patoshi-pattern coin moves"),
        (ms("2026-12-05T17:22"), "Anthropic + OpenAI statement"),
    ]
    for x, lab in marks:
        ax.axvline(utc([x])[0], color="#455a64", lw=0.7, ls="--")
        ax.text(utc([x])[0], -33, " " + lab, rotation=90, va="bottom", fontsize=7, color="#455a64")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylim(-35, 12)
    ax.set_ylabel("% since Mon 24 Nov 00:00 UTC")
    ax.set_title("The rumour was about RSA. Bitcoin fell when officials pointed at elliptic curves")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))
    ax.legend(fontsize=8, loc="upper left", ncol=5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = assets / "rsa_fig1_two_weeks.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    # Fig 2: stocks moved on the rumour, crypto didn't
    fig, ax = plt.subplots(figsize=(10, 4.8))
    styles = {"IONQ": ("#2e7d32", "-"), "RGTI": ("#66bb6a", "-"), "QBTS": ("#a5d6a7", "-"),
              "NET": ("#f57c00", "-"), "IBIT": ("#ef6c00", "--"), "MSTR": ("#8d6e63", "--"),
              "COIN": ("#5c6bc0", "--"), "NQ=F": ("#7e57c2", ":"), "GC=F": ("#c9a227", ":")}  # fmt: skip
    for tk, (col, ls) in styles.items():
        series = res["stocks_vs_nov24"][tk]
        ax.plot(list(series), list(series.values()), color=col, ls=ls, marker="o", ms=3, lw=1.6, label=tk)
    ax.axvline("12-02", color="#455a64", lw=0.8, ls="--")
    ax.text("12-02", 50, " NSA advisory", fontsize=8, color="#455a64")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("% vs 24 Nov close")
    ax.set_title(
        "Quantum and security stocks rallied on the rumour; bitcoin's ETF didn't move until the officials did"
    )
    ax.legend(fontsize=8, ncol=5, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = assets / "rsa_fig2_stocks.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    # Fig 3: what the prediction markets thought
    clocks = json.loads((DATA / "polymarket_clocks.json").read_text())
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for key, lab, col in (
        ("rsa2048_by_2026", "RSA-2048 factored by end-2026", "#b71c1c"),
        ("rsa2048_by_2028", "RSA-2048 factored by end-2028", "#ef9a9a"),
        ("cf_warning_is_ecc", "Cloudflare warning = elliptic-curve weakness", "#1565c0"),
        ("cf_warning_is_rsa", "Cloudflare warning = RSA weakness", "#90caf9"),
        ("satoshi_moves_2026", "Satoshi moves any bitcoin in 2026", "#ef6c00"),
    ):
        h = np.array(clocks[KEY_CLOCKS[key]]["history"], dtype=float)
        h = h[h[:, 0] >= ms("2026-11-30T04:30") / 1000]  # skip the first minutes of newly listed markets
        hourly = h[np.r_[True, np.diff(h[:, 0] // 3600) > 0]]
        ax.plot(utc(hourly[:, 0] * 1000), hourly[:, 1], color=col, lw=1.6, label=lab)
    ax.set_ylabel("Polymarket price (probability)")
    ax.set_ylim(0, 1)
    ax.set_title("Traders never priced an RSA break; they priced an elliptic-curve one")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = assets / "rsa_fig3_prediction_markets.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    # Fig 4: two windows minute by minute
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, key, title in (
        (axes[0], "statement_night", "Thu 3 Dec, after the joint statement (03:18 UTC)"),
        (axes[1], "patoshi", "Sat 5 Dec, a Patoshi-pattern coin moves"),
    ):
        w = res["windows"][key]
        x = utc(w["t"])
        for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "QQQUSDT"):
            ax.plot(x, w[sym], color=colours[sym], lw=2 if sym == "BTCUSDT" else 1.1, label=names[sym])
        ax.axhline(0, color="black", lw=0.6)
        ax.set_title(title, fontsize=10)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.grid(alpha=0.3)
        ax.set_ylabel("% since window start (UTC clock)")
    for x_ms, lab in ((ms("2026-12-03T03:18"), "statement"), (ms("2026-12-03T03:25"), "Prince"),
                      (ms("2026-12-03T05:18"), "Musk")):  # fmt: skip
        axes[0].axvline(utc([x_ms])[0], color="#455a64", lw=0.7, ls="--")
        axes[0].text(utc([x_ms])[0], -5.4, " " + lab, rotation=90, fontsize=7, color="#455a64", va="bottom")
    twin = axes[1].twinx()
    twin.plot(utc(res["windows"]["patoshi"]["t"]), res["windows"]["patoshi"]["satoshi_2026"], color="#455a64",
              ls="--", lw=1.2, label="Polymarket: Satoshi moves in 2026")  # fmt: skip
    twin.set_ylim(0, 1)
    twin.set_ylabel("probability")
    axes[0].legend(fontsize=7, loc="lower left")
    twin.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    p = assets / "rsa_fig4_windows.png"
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
    (OUT / "results_rsa.json").write_text(json.dumps(res, indent=1, default=float))
    for p in charts(res, Tape()):
        print("wrote", p.relative_to(REPO))
    print("wrote research/results_rsa.json")


if __name__ == "__main__":
    main()
