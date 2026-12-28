import os
import gc
import re
import glob
import time
import xml.etree.ElementTree as ET
from urllib.parse import quote
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from flask import Flask, request, jsonify

pd.set_option("future.no_silent_downcasting", True)

app = Flask(__name__)
MARKET_CACHE = {"ts": 0, "data": None, "nifty": None}

def safe_float(val, digits=2):
    if val is None or pd.isna(val) or np.isinf(val):
        return 0.0
    return round(float(val), digits)

# ==============================================================================
# 1. CANDLESTICK, CHART PATTERN & SCORE ENGINE (ZERO AI)
# ==============================================================================
def analyze_candles_and_chart(df, macd_bull=True, ema50_bull=True, market_green=True):
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if len(df) < 25:
        return {
            "candle_pattern": "Insufficient Data", "candle_bias": "Neutral",
            "is_weak_wick": False, "ibs": 50.0, "upper_wick_pct": 0.0,
            "chart_patterns": ["N/A"], "resistance": 0.0, "support": 0.0,
            "dist_to_res_pct": 0.0, "dist_to_sup_pct": 0.0, "near_res_warning": False,
            "score": 50, "verdict": "Neutral", "reasons": []
        }

    o, h, l, c = df["Open"].to_numpy(), df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    o0, h0, l0, c0 = float(o[-1]), float(h[-1]), float(l[-1]), float(c[-1])
    o1, h1, l1, c1 = float(o[-2]), float(h[-2]), float(l[-2]), float(c[-2])
    o2, h2, l2, c2 = float(o[-3]), float(h[-3]), float(l[-3]), float(c[-3])

    rng0, body0 = max(h0 - l0, 1e-6), abs(c0 - o0)
    uw0, lw0 = h0 - max(o0, c0), min(o0, c0) - l0
    ibs0, uw_pct = (c0 - l0) / rng0, (uw0 / rng0) * 100.0
    rng1, body1 = max(h1 - l1, 1e-6), abs(c1 - o1)
    rng2, body2 = max(h2 - l2, 1e-6), abs(c2 - o2)

    candle_name, candle_bias = "Standard Candle", ("Bullish" if c0 > o0 else "Bearish")
    is_weak_wick = (uw0 / rng0 >= 0.40) or (c0 <= o0) or (ibs0 < 0.45)

    if (lw0 >= 2.0 * max(body0, rng0 * 0.05)) and (uw0 <= 0.25 * rng0) and (body0 <= 0.35 * rng0) and (ibs0 >= 0.58):
        candle_name, candle_bias, is_weak_wick = "Hammer (Bullish Reversal)", "Bullish", False
    elif (uw0 >= 2.0 * max(body0, rng0 * 0.05)) and (lw0 <= 0.25 * rng0) and (body0 <= 0.35 * rng0) and (ibs0 <= 0.42):
        candle_name, candle_bias, is_weak_wick = "Shooting Star (Upper Rejection)", "Bearish", True
    elif (c2 < o2) and (body2 >= 0.40 * rng2) and (body1 <= 0.32 * rng1) and (c0 > o0) and (c0 > (o2 + c2) / 2.0) and (ibs0 >= 0.55):
        candle_name, candle_bias, is_weak_wick = "Morning Star (3-Bar Reversal)", "Bullish", False
    elif (c0 > o0) and (c1 < o1) and (c0 >= o1) and (o0 <= c1) and (body0 > body1):
        candle_name, candle_bias = "Bullish Engulfing", "Bullish"
        is_weak_wick = (uw0 / rng0 >= 0.45)
    elif (c0 < o0) and (c1 > o1) and (o0 >= c1) and (c0 <= o1) and (body0 > body1):
        candle_name, candle_bias, is_weak_wick = "Bearish Engulfing", "Bearish", True
    elif body0 <= 0.12 * rng0:
        candle_name, candle_bias, is_weak_wick = "Doji (Indecision)", "Neutral", True
    elif (body0 <= 0.26 * rng0) and (uw0 >= 0.28 * rng0) and (lw0 >= 0.28 * rng0):
        candle_name, candle_bias, is_weak_wick = "Spinning Top (Wick Chop)", "Neutral", True
    elif (c0 > o0) and (body0 >= 0.65 * rng0) and (ibs0 >= 0.75):
        candle_name, candle_bias, is_weak_wick = "Bullish Marubozu (Strong Close)", "Bullish", False
    elif (c0 < o0) and (body0 >= 0.65 * rng0) and (ibs0 <= 0.25):
        candle_name, candle_bias, is_weak_wick = "Bearish Marubozu", "Bearish", True
    elif (c0 > o0) and (uw0 / rng0 >= 0.40):
        candle_name, candle_bias, is_weak_wick = "Weak Upper-Wick Green", "Neutral", True
    elif c0 > o0:
        candle_name, candle_bias = "Healthy Green Candle", "Bullish"

    sub = df.tail(120)
    sh, sl = sub["High"].to_numpy(), sub["Low"].to_numpy()
    swing_highs, swing_lows = [], []
    for i in range(3, len(sub) - 3):
        if sh[i] == np.max(sh[i-3:i+4]): swing_highs.append(float(sh[i]))
        if sl[i] == np.min(sl[i-3:i+4]): swing_lows.append(float(sl[i]))

    res_cands = [x for x in swing_highs if x > c0 * 1.002]
    sup_cands = [x for x in swing_lows if x < c0 * 0.998]
    resistance = min(res_cands) if res_cands else float(np.max(sh[:-1]))
    support = max(sup_cands) if sup_cands else float(np.min(sl[:-1]))
    dist_res = ((resistance - c0) / c0) * 100.0 if c0 > 0 else 0.0
    dist_sup = ((c0 - support) / c0) * 100.0 if c0 > 0 else 0.0
    near_res_warning = (0.0 < dist_res <= 2.5)

    patterns = []
    prior_20h = float(np.max(sh[-21:-1])) if len(sh) >= 21 else float(np.max(sh[:-1]))
    prior_60h = float(np.max(sh[-61:-1])) if len(sh) >= 61 else prior_20h
    if c0 > prior_60h and c1 <= prior_60h: patterns.append("60-Day Breakout")
    elif c0 > prior_20h and c1 <= prior_20h: patterns.append("20-Day Breakout")

    if len(sh) >= 40:
        rng_10 = (np.max(sh[-10:]) - np.min(sl[-10:])) / c0
        rng_40 = (np.max(sh[-40:-10]) - np.min(sl[-40:-10])) / c0
        if rng_40 > 0 and rng_10 <= 0.55 * rng_40:
            patterns.append("Tight Flag / VCP Squeeze")

    if len(swing_highs) >= 2 and len(swing_lows) >= 2:
        h_a, h_b, l_a, l_b = swing_highs[-2], swing_highs[-1], swing_lows[-2], swing_lows[-1]
        if (l_b > l_a * 1.012) and (abs(h_b - h_a) / max(h_b, 1e-6) <= 0.025):
            patterns.append("Ascending Triangle")
        elif (h_b > h_a) and (l_b > l_a):
            patterns.append("Higher-High Higher-Low Uptrend")
        if abs(l_b - l_a) / max(l_a, 1e-6) <= 0.028:
            patterns.append("Double Bottom (W-Base)")

    ema20 = float(sub["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(sub["Close"].ewm(span=50, adjust=False).mean().iloc[-1])
    atr_approx = float(np.mean(sh[-14:] - sl[-14:]))
    if abs(l0 - ema20) <= atr_approx and c0 > ema20: patterns.append("20 EMA Bounce")
    elif abs(l0 - ema50) <= atr_approx and c0 > ema50: patterns.append("50 EMA Bounce")
    if near_res_warning: patterns.append(f"⚠️ Near Resistance (+{dist_res:.1f}%)")
    if not patterns: patterns.append("Trending" if c0 > ema50 else "Base Building")

    score, reasons = 40, []
    if ema50_bull: score += 15; reasons.append("+15 Above 50 EMA Uptrend")
    else: score -= 15; reasons.append("-15 Below 50 EMA")
    if macd_bull: score += 10; reasons.append("+10 MACD Bullish")
    if market_green: score += 10; reasons.append("+10 Nifty 50 Regime Green")
    if not is_weak_wick and candle_bias == "Bullish":
        score += 15; reasons.append(f"+15 Clean Candle: {candle_name}")
    elif is_weak_wick:
        score -= 20; reasons.append(f"-20 Weak Candle Warning: {candle_name} (Upper Wick {uw_pct:.0f}%)")
    if near_res_warning:
        score -= 15; reasons.append(f"-15 Overhead Resistance just {dist_res:.1f}% above (₹{resistance:.1f})")
    elif dist_res >= 4.0:
        score += 10; reasons.append(f"+10 Clear Runway (+{dist_res:.1f}% to Resistance)")
    if any(p in patterns for p in ["60-Day Breakout", "20-Day Breakout", "Tight Flag / VCP Squeeze", "Ascending Triangle", "Double Bottom (W-Base)"]):
        score += 10; reasons.append("+10 Bullish Chart Pattern Detected")

    score = max(0, min(100, score))
    verdict = "High Conviction" if score >= 75 else ("Wait / Caution" if score < 55 else "Moderate Setup")
    return {
        "candle_pattern": candle_name, "candle_bias": candle_bias, "is_weak_wick": bool(is_weak_wick),
        "ibs": safe_float(ibs0 * 100, 0), "upper_wick_pct": safe_float(uw_pct, 0),
        "chart_patterns": patterns, "resistance": safe_float(resistance), "support": safe_float(support),
        "dist_to_res_pct": safe_float(dist_res, 1), "dist_to_sup_pct": safe_float(dist_sup, 1),
        "near_res_warning": bool(near_res_warning), "score": int(score), "verdict": verdict, "reasons": reasons
    }

# ==============================================================================
# 2. RULE-BASED NEWS SENTIMENT & MACRO SECTOR MAPPER
# ==============================================================================
BULL_WORDS = {
    "surge","rally","jump","gain","beat","profit","growth","upgrade","buy","bullish",
    "record","win","order","approval","easing","stimulus","inflow","boom","strong",
    "soar","breakout","expansion","dividend","outperform","rebound","optimism","cooling"
}
BEAR_WORDS = {
    "fall","drop","plunge","slump","miss","loss","downgrade","sell","bearish","warning",
    "probe","penalty","tariff","ban","war","conflict","inflation","hawkish","hike",
    "outflow","selloff","weak","crash","decline","debt","fraud","crisis","sluggish","fear"
}
MACRO_SECTOR_RULES = [
    {"keywords": ["crude", "oil", "brent", "opec"], "bull_trigger": ["fall", "drop", "cool", "slide", "ease"],
     "name": "Crude Oil Movement",
     "if_bull": ("Bullish for India", "Paints, Aviation, Tyres, OMCs (ASIANPAINT, INDIGO, BPCL)", "Upstream Oil (ONGC)"),
     "if_bear": ("Bearish for India", "Upstream Oil (ONGC)", "Paints, Aviation, Logistics (ASIANPAINT, INDIGO)")},
    {"keywords": ["fed", "federal reserve", "powell", "us yield", "us inflation"], "bull_trigger": ["cut", "dovish", "cool", "ease", "pause"],
     "name": "US Fed & Rate Outlook",
     "if_bull": ("Bullish Risk-On", "Indian IT, Metals, Growth Stocks (TCS, INFY, HCLTECH, TRENT)", "Defensive Cash"),
     "if_bear": ("Hawkish Pressure", "Domestic FMCG / Defensive Pharma (ITC, SUNPHARMA)", "IT & High-Beta Midcaps")},
    {"keywords": ["rbi", "mpc", "repo rate", "liquidity", "india inflation"], "bull_trigger": ["cut", "boost", "inject", "cool", "ease", "growth"],
     "name": "RBI & Domestic Liquidity",
     "if_bull": ("Bullish Domestic", "Banks, NBFCs, Auto, Real Estate (SBIN, HDFCBANK, BAJFINANCE, MARUTI)", "None"),
     "if_bear": ("Tight Liquidity", "Cash / Debt-free Staples", "NBFCs, Real Estate, Leveraged Cos")},
    {"keywords": ["tariff", "trade war", "trump", "export", "fda", "dollar"], "bull_trigger": ["deal", "exempt", "ease", "rally"],
     "name": "Global Trade, Tariffs & USD",
     "if_bull": ("Positive Exporters", "IT, Pharma, Auto Ancillaries (DIVISLAB, INFY)", "None"),
     "if_bear": ("Global Trade Risk", "Domestic Banks & Infrastructure (ICICIBANK, LT)", "Export Pharma, IT, Textiles")}
]

def score_headlines(items):
    scored, total = [], 0
    for it in items:
        words = set(re.findall(r"[a-z]+", it["title"].lower()))
        b, s = len(words & BULL_WORDS), len(words & BEAR_WORDS)
        tag = "Bullish" if b > s else ("Bearish" if s > b else "Neutral")
        total += (1 if b > s else (-1 if s > b else 0))
        scored.append({**it, "sentiment": tag})
    overall = "Bullish" if total >= 2 else ("Bearish" if total <= -2 else "Neutral")
    return scored, overall, total

def fetch_rss(url, limit=10):
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=7)
        root = ET.fromstring(r.content)
        out = []
        for item in root.findall(".//item")[:limit]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub = (item.findtext("pubDate") or "")[:16].strip()
            if title: out.append({"title": title, "link": link, "date": pub})
        return out
    except Exception:
        return []

def fetch_macro_and_score():
    g_raw = fetch_rss("https://news.google.com/rss/search?q=Federal+Reserve+OR+crude+oil+OR+US+tariffs+OR+global+stock+market&hl=en-IN&gl=IN&ceid=IN:en", 10)
    i_raw = fetch_rss("https://news.google.com/rss/search?q=NSE+Nifty+RBI+Indian+stock+market+earnings+FII&hl=en-IN&gl=IN&ceid=IN:en", 8) + \
            fetch_rss("https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms", 6)
    g_scored, _, g_pts = score_headlines(g_raw)
    i_scored, _, i_pts = score_headlines(i_raw)
    all_titles = [x["title"].lower() for x in g_raw + i_raw]

    catalysts = []
    for rule in MACRO_SECTOR_RULES:
        matched = [t for t in all_titles if any(k in t for k in rule["keywords"])]
        if matched:
            bull_hits = sum(1 for t in matched if any(bw in t for bw in rule["bull_trigger"]))
            bear_hits = sum(1 for t in matched if any(bw in set(re.findall(r"[a-z]+", t)) for bw in BEAR_WORDS))
            is_bull = bull_hits >= bear_hits
            imp, helped, hurt = rule["if_bull"] if is_bull else rule["if_bear"]
            catalysts.append({
                "theme": rule["name"], "impact": "Bullish" if is_bull else "Bearish",
                "summary": imp, "helped": helped, "hurt": hurt, "sample_headline": matched[0][:110]
            })
    net_score = max(1, min(10, 5 + g_pts + i_pts))
    overall_mood = "Risk-On (Positive)" if net_score >= 7 else ("Risk-Off (Defensive)" if net_score <= 3 else "Neutral / Mixed")
    return {"mood": overall_mood, "score": net_score, "global": g_scored, "india": i_scored, "catalysts": catalysts}

def fetch_stock_intel(ticker):
    sym = ticker.strip().upper()
    if not sym.endswith(".NS"): sym += ".NS"
    clean_name = sym.replace(".NS", "")
    tk = yf.Ticker(sym)

    news_list = []
    try:
        for item in (tk.news or [])[:6]:
            c = item.get("content", item)
            title = c.get("title") or item.get("title", "")
            link = (c.get("canonicalUrl") or {}).get("url") or item.get("link", "")
            src = (c.get("provider") or {}).get("displayName") or item.get("publisher", "Yahoo")
            if title: news_list.append({"title": title, "source": src, "link": link})
    except Exception:
        pass
    if len(news_list) < 5:
        q = quote(f"{clean_name} NSE stock news")
        for g in fetch_rss(f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en", 6):
            news_list.append({"title": g["title"], "source": "Google News", "link": g["link"]})
    scored_news, news_mood, _ = score_headlines(news_list[:8])

    info = {}
    try:
        raw = tk.info or {}
        info = {
            "name": raw.get("longName", clean_name), "sector": raw.get("sector", "N/A"),
            "mcap_cr": round(raw.get("marketCap", 0) / 1e7, 0) if raw.get("marketCap") else None,
            "pe": safe_float(raw.get("trailingPE")),
            "roe_pct": safe_float((raw.get("returnOnEquity") or 0) * 100, 1),
        }
    except Exception:
        info = {"name": clean_name, "sector": "N/A"}

    tech, patterns, candles_chart, ema50_chart = {}, {}, [], []
    try:
        hist = tk.history(period="1y", interval="1d", auto_adjust=True)
        hist = hist.dropna(subset=["Open", "High", "Low", "Close"])
        hist = hist[~hist.index.duplicated(keep="last")].sort_index()
        if not hist.empty:
            c, h, l = hist["Close"], hist["High"], hist["Low"]
            ema50_s = c.ewm(span=50, adjust=False).mean()
            delta = c.diff()
            gain = delta.clip(lower=0).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
            loss = (-delta.clip(upper=0)).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
            rsi14 = (100 - (100 / (1 + gain / loss.replace(0, 1e-10)))).iloc[-1]
            macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
            sig = macd.ewm(span=9, adjust=False).mean()
            tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
            atr14 = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean().iloc[-1]
            macd_bull, ema50_bull = bool(macd.iloc[-1] > sig.iloc[-1]), bool(c.iloc[-1] > ema50_s.iloc[-1])
            tech = {
                "close": safe_float(c.iloc[-1]), "ema50": safe_float(ema50_s.iloc[-1]),
                "rsi14": safe_float(rsi14, 1), "macd_bullish": macd_bull, "atr14": safe_float(atr14),
                "roc_3m_pct": safe_float((c.iloc[-1] / c.iloc[max(0, len(c)-63)] - 1) * 100, 1),
            }
            patterns = analyze_candles_and_chart(hist, macd_bull=macd_bull, ema50_bull=ema50_bull, market_green=True)
            sub_chart = hist.tail(130)
            ema_sub = ema50_s.reindex(sub_chart.index)
            for idx_dt, row in sub_chart.iterrows():
                t_str = idx_dt.strftime("%Y-%m-%d")
                candles_chart.append({"time": t_str, "open": safe_float(row["Open"]), "high": safe_float(row["High"]), "low": safe_float(row["Low"]), "close": safe_float(row["Close"])})
                ema50_chart.append({"time": t_str, "value": safe_float(ema_sub.loc[idx_dt])})
    except Exception:
        pass

    return {
        "ticker": sym, "info": info, "tech": tech, "patterns": patterns,
        "news": scored_news, "news_mood": news_mood,
        "candles_chart": candles_chart, "ema50_chart": ema50_chart
    }

# ==============================================================================
# 3. MEMORY-OPTIMIZED QUANT ENGINE FOR RENDER FREE TIER (512 MB RAM)
# ==============================================================================
def get_tickers():
    csv_files = glob.glob("*nifty200*.csv")
    if csv_files:
        return [f"{s.strip()}.NS" for s in pd.read_csv(csv_files[0])["Symbol"]]
    return ["RELIANCE.NS","TCS.NS","HDFCBANK.NS","ICICIBANK.NS","INFY.NS","LT.NS","SBIN.NS","DIVISLAB.NS","TRENT.NS","ADANIENSOL.NS"]

def fetch_live_data(force=False):
    now = time.time()
    # 30-min cache keeps mobile refreshes instant and avoids hitting Yahoo repeatedly
    if not force and MARKET_CACHE["data"] is not None and (now - MARKET_CACHE["ts"] < 1800):
        return MARKET_CACHE["data"], MARKET_CACHE["nifty"]

    tickers = get_tickers()
    batches = [tickers[i:i + 40] for i in range(0, len(tickers), 40)]
    chunks = []
    for b in batches:
        df_b = yf.download(b, period="16mo", interval="1d", auto_adjust=True, threads=True, progress=False)
        # Keep only OHLC (drop Volume to save ~20% RAM on Render Free Tier)
        cols = [c for c in ["Open", "High", "Low", "Close"] if c in df_b.columns.get_level_values(0)]
        chunks.append(df_b[cols].astype(np.float32))
        time.sleep(0.4)

    data = pd.concat(chunks, axis=1)
    data = data.loc[:, ~data.columns.duplicated()].dropna(how="all")
    del chunks
    gc.collect()

    nifty = yf.download("^NSEI", period="16mo", interval="1d", auto_adjust=True, multi_level_index=False, progress=False).dropna(how="all")
    MARKET_CACHE.update({"ts": now, "data": data, "nifty": nifty})
    return data, nifty

def calc_supertrend_full(h_df, l_df, c_df, period=10, mult=3.0):
    tr_st = np.maximum(h_df - l_df, np.maximum((h_df - c_df.shift(1)).abs(), (l_df - c_df.shift(1)).abs()))
    atr_st = tr_st.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    hl2 = (h_df + l_df) / 2.0
    bu, bl = (hl2 + mult * atr_st).to_numpy(), (hl2 - mult * atr_st).to_numpy()
    c_arr = c_df.to_numpy()
    n_r, n_c = c_arr.shape
    fu, fl = bu.copy(), bl.copy()
    trend = np.ones((n_r, n_c), dtype=bool)
    st_val = np.full((n_r, n_c), np.nan)
    for i in range(1, n_r):
        cu = (bu[i] < fu[i-1]) | (c_arr[i-1] > fu[i-1])
        fu[i] = np.where(np.isnan(fu[i-1]), bu[i], np.where(cu, bu[i], fu[i-1]))
        cl = (bl[i] > fl[i-1]) | (c_arr[i-1] < fl[i-1])
        fl[i] = np.where(np.isnan(fl[i-1]), bl[i], np.where(cl, bl[i], fl[i-1]))
        tp = trend[i-1]
        tc = np.where(tp, np.where(c_arr[i] < fl[i], False, True), np.where(c_arr[i] > fu[i], True, False))
        trend[i] = np.where(np.isnan(c_arr[i]), tp, tc)
        st_val[i] = np.where(trend[i], fl[i], fu[i])
    return (pd.DataFrame(trend, index=c_df.index, columns=c_df.columns),
            pd.DataFrame(st_val, index=c_df.index, columns=c_df.columns))

@app.route("/api/scan", methods=["POST"])
def api_scan():
    body = request.get_json(silent=True) or {}
    capital = float(body.get("capital", 500000))
    mode = body.get("mode", "T3")
    holdings = body.get("holdings", [])
    force = bool(body.get("refresh", False))
    filter_wicks = bool(body.get("filter_wicks", False))
    risk_pct = 0.0075 if mode == "T3" else 0.01

    data, nifty = fetch_live_data(force=force)
    opens, highs, lows, closes = data["Open"], data["High"], data["Low"], data["Close"]
    latest_date = closes.index[-1].strftime("%d %b %Y")

    n_close = nifty["Close"].squeeze()
    n_50, n_200 = n_close.ewm(span=50, adjust=False).mean().iloc[-1], n_close.ewm(span=200, adjust=False).mean().iloc[-1]
    n_last = n_close.iloc[-1]
    market_green = bool((n_last > n_50) and (n_last > n_200)) if mode == "T3" else bool(n_last > n_200)

    ema50 = closes.ewm(span=50, adjust=False).mean()
    roc60 = closes.pct_change(60, fill_method=None)
    tr = np.maximum(highs - lows, np.maximum((highs - closes.shift(1)).abs(), (lows - closes.shift(1)).abs()))
    atr14 = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    risk_adj_mom = roc60 / (atr14 / closes.replace(0, np.nan)).replace(0, np.nan)
    macd_line = closes.ewm(span=12, adjust=False).mean() - closes.ewm(span=26, adjust=False).mean()
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    st_bull, st_line = calc_supertrend_full(highs, lows, closes, 10, 3.0)

    macd_cross = (macd_line.iloc[-1] > macd_sig.iloc[-1]) & (macd_line.iloc[-2] <= macd_sig.iloc[-2])
    buy_today = st_bull.iloc[-1] & macd_cross & (closes.iloc[-1] > ema50.iloc[-1])
    buys = []
    for t in buy_today[buy_today].index.tolist():
        cp, atr_v, mom = closes[t].iloc[-1], atr14[t].iloc[-1], risk_adj_mom[t].iloc[-1]
        if pd.isna(cp) or pd.isna(atr_v) or atr_v <= 0: continue
        df_t = pd.DataFrame({"Open": opens[t], "High": highs[t], "Low": lows[t], "Close": closes[t]}).dropna().tail(130)
        pat = analyze_candles_and_chart(df_t, macd_bull=True, ema50_bull=True, market_green=market_green)
        if filter_wicks and (pat["is_weak_wick"] or pat["near_res_warning"]): continue
        sl_dist = 2.0 * atr_v
        sh = min(int((capital * risk_pct) // sl_dist), int((capital * 0.10) // cp))
        pos_val = sh * cp
        buys.append({
            "ticker": t, "close": safe_float(cp), "atr2x": safe_float(sl_dist),
            "stop_loss": safe_float(cp - sl_dist), "shares": int(sh),
            "position": safe_float(pos_val, 0),
            "alloc_pct": safe_float((pos_val / capital) * 100, 1) if capital > 0 else 0.0,
            "score_mom": safe_float(mom, 2), "pat_score": pat["score"],
            "candle": pat["candle_pattern"], "candle_bias": pat["candle_bias"],
            "is_weak_wick": pat["is_weak_wick"], "chart_patterns": pat["chart_patterns"]
        })
    buys.sort(key=lambda x: (x["pat_score"], x["score_mom"]), reverse=True)

    flipped = (~st_bull.iloc[-1]) & (st_bull.iloc[-2])
    exits = flipped[flipped].index.tolist()

    hold_status = []
    for h in holdings:
        sym = h.get("ticker", "").strip().upper()
        if not sym: continue
        if not sym.endswith(".NS"): sym += ".NS"
        entry_p = float(h.get("entry", 0) or 0)
        if sym in closes.columns:
            cp, bull, st_lvl = closes[sym].iloc[-1], bool(st_bull[sym].iloc[-1]), st_line[sym].iloc[-1]
            pnl = ((cp / entry_p) - 1) * 100 if entry_p > 0 and not pd.isna(cp) else 0.0
            df_h = pd.DataFrame({"Open": opens[sym], "High": highs[sym], "Low": lows[sym], "Close": closes[sym]}).dropna().tail(60)
            pat_h = analyze_candles_and_chart(df_h)
            hold_status.append({
                "ticker": sym, "found": True, "close": safe_float(cp), "entry": safe_float(entry_p),
                "pnl_pct": safe_float(pnl, 2), "st_level": safe_float(st_lvl), "bullish": bull,
                "candle": pat_h["candle_pattern"]
            })
        else:
            hold_status.append({"ticker": sym, "found": False})

    return jsonify({
        "date": latest_date, "universe_count": int(len(closes.columns)),
        "nifty": {"close": safe_float(n_last, 1), "ema50": safe_float(n_50, 1), "ema200": safe_float(n_200, 1), "green": market_green},
        "buys": buys, "exits": exits, "holdings": hold_status
    })

@app.route("/api/macro", methods=["POST"])
def api_macro():
    return jsonify(fetch_macro_and_score())

@app.route("/api/stock", methods=["POST"])
def api_stock():
    body = request.get_json(silent=True) or {}
    return jsonify(fetch_stock_intel(body.get("ticker", "RELIANCE")))

@app.route("/api/backtest", methods=["POST"])
def api_backtest():
    body = request.get_json(silent=True) or {}
    capital = float(body.get("capital", 500000))
    mode = body.get("mode", "T3")
    risk_pct = 0.0075 if mode == "T3" else 0.01

    data, nifty = fetch_live_data()
    opens, highs, lows, closes = data["Open"], data["High"], data["Low"], data["Close"]
    start_dt = closes.index[min(200, len(closes)-20)].strftime("%Y-%m-%d")

    n_close = nifty["Close"].squeeze().reindex(closes.index).ffill()
    n_50, n_200 = n_close.ewm(span=50, adjust=False).mean(), n_close.ewm(span=200, adjust=False).mean()
    reg_arr = ((n_close > n_200) & (n_close > n_50)).fillna(False).to_numpy() if mode == "T3" else (n_close > n_200).fillna(False).to_numpy()

    ema50 = closes.ewm(span=50, adjust=False).mean()
    roc60 = closes.pct_change(60, fill_method=None)
    tr = np.maximum(highs - lows, np.maximum((highs - closes.shift(1)).abs(), (lows - closes.shift(1)).abs()))
    atr14 = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    risk_adj_mom = roc60 / (atr14 / closes.replace(0, np.nan)).replace(0, np.nan)
    macd_l = closes.ewm(span=12, adjust=False).mean() - closes.ewm(span=26, adjust=False).mean()
    macd_s = macd_l.ewm(span=9, adjust=False).mean()
    macd_cross = (macd_l > macd_s) & (macd_l.shift(1) <= macd_s.shift(1))
    st_bull, _ = calc_supertrend_full(highs, lows, closes, 10, 3.0)

    BUY = (st_bull & macd_cross & (closes > ema50)).fillna(False).to_numpy()
    EXIT = (~st_bull).fillna(False).to_numpy()
    O, L, C, ATR, RANK = opens.to_numpy(), lows.to_numpy(), closes.to_numpy(), atr14.to_numpy(), risk_adj_mom.to_numpy()
    dates = closes.index
    idxs = np.where(dates >= pd.Timestamp(start_dt))[0]

    half_cost, cash, positions, eq_pts, trades = 0.00175, capital, {}, [], []
    for i in idxs[1:]:
        to_exit = []
        for k, pos in positions.items():
            op, lp = O[i, k], L[i, k]
            if np.isnan(op): continue
            if EXIT[i-1, k]: to_exit.append((k, op))
            elif not np.isnan(lp) and lp <= pos["sl"]: to_exit.append((k, min(op, pos["sl"])))
        for k, ep_x in to_exit:
            pos = positions.pop(k)
            cash += pos["shares"] * ep_x * (1 - half_cost)
            trades.append(((ep_x * (1 - half_cost)) / (pos["ep"] * (1 + half_cost)) - 1) * 100)

        slots = 10 - len(positions)
        if slots > 0 and reg_arr[i-1]:
            cands = [k for k in np.where(BUY[i-1])[0] if k not in positions and not np.isnan(O[i, k]) and O[i, k] > 0]
            if cands:
                cands.sort(key=lambda k: -999 if np.isnan(RANK[i-1, k]) else RANK[i-1, k], reverse=True)
                pv = cash + sum(p["shares"] * p["last"] for p in positions.values())
                for k in cands[:slots]:
                    ep, av = O[i, k], ATR[i-1, k]
                    if np.isnan(av) or av <= 0: continue
                    sld = 2.0 * av
                    sh = min(int((pv * risk_pct) // sld), int((pv * 0.10 / (1 + half_cost)) // ep))
                    cost = sh * ep * (1 + half_cost)
                    if sh > 0 and cash >= cost:
                        cash -= cost
                        positions[k] = {"shares": sh, "ep": ep, "last": ep, "sl": ep - sld}
        hv = 0.0
        for k, pos in positions.items():
            px = C[i, k] if not np.isnan(C[i, k]) else pos["last"]
            pos["last"] = px
            hv += pos["shares"] * px
        eq_pts.append((dates[i], cash + hv))

    eq_s = pd.Series([x[1] for x in eq_pts], index=[x[0] for x in eq_pts])
    yrs = max((eq_s.index[-1] - eq_s.index[0]).days / 365.25, 0.01)
    cagr = (eq_s.iloc[-1] / capital) ** (1 / yrs) - 1
    dd = ((eq_s - eq_s.cummax()) / eq_s.cummax()).min()
    tr_arr = np.array(trades)
    wins, losses = (tr_arr[tr_arr > 0].sum() if len(tr_arr) else 0), (abs(tr_arr[tr_arr <= 0].sum()) if len(tr_arr) else 0)
    nb = n_close.reindex(eq_s.index).ffill()
    eq_norm, nb_norm = (eq_s / eq_s.iloc[0]) * 100, (nb / nb.iloc[0]) * 100
    step = max(1, len(eq_norm) // 180)

    yearly = []
    prev_e, prev_n = capital, nb.iloc[0]
    for yr in sorted(eq_s.index.year.unique()):
        ey, ny = eq_s[eq_s.index.year == yr], nb[nb.index.year == yr]
        yearly.append({"year": int(yr), "strat": safe_float((ey.iloc[-1]/prev_e - 1)*100, 1), "nifty": safe_float((ny.iloc[-1]/prev_n - 1)*100, 1)})
        prev_e, prev_n = ey.iloc[-1], ny.iloc[-1]

    return jsonify({
        "kpis": {
            "cagr": safe_float(cagr*100, 1), "max_dd": safe_float(dd*100, 1),
            "calmar": safe_float(cagr/abs(dd) if dd < 0 else 0, 2),
            "pf": safe_float(wins/losses if losses > 0 else 99.0, 2),
            "win_rate": safe_float((tr_arr > 0).mean()*100 if len(tr_arr) else 0, 1),
            "trades": int(len(tr_arr)), "final_val": safe_float(eq_s.iloc[-1], 0)
        },
        "chart": {
            "labels": [d.strftime("%d %b") for d in eq_norm.index[::step]],
            "strat": [safe_float(v, 1) for v in eq_norm.iloc[::step]],
            "nifty": [safe_float(v, 1) for v in nb_norm.iloc[::step]]
        },
        "yearly": yearly
    })

# ==============================================================================
# 4. RESPONSIVE MACBOOK + MOBILE FRONTEND UI
# ==============================================================================
HTML_APP = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
<meta name="apple-mobile-web-app-capable" content="yes" />
<title>Nifty200 Quant — Swing Desk</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<script src="https://unpkg.com/lightweight-charts@4.1.3/dist/lightweight-charts.standalone.production.js"></script>
<style>
  :root {
    --wallpaper: radial-gradient(circle at 15% 20%, #1d3557 0%, #0b132b 45%, #192a56 100%);
    --window-bg: rgba(28, 28, 30, 0.88);
    --sidebar-bg: rgba(38, 38, 42, 0.65);
    --card-bg: rgba(44, 44, 46, 0.70);
    --card-hover: rgba(58, 58, 62, 0.86);
    --border: rgba(255, 255, 255, 0.11);
    --text: #f5f5f7;
    --muted: #98989d;
    --blue: #0a84ff;
    --green: #30d158;
    --red: #ff453a;
    --amber: #ffd60a;
    --input-bg: rgba(118, 118, 128, 0.24);
    --shadow: 0 32px 80px rgba(0, 0, 0, 0.65), 0 0 0 1px rgba(255,255,255,0.12);
  }
  body.light {
    --wallpaper: radial-gradient(circle at 20% 20%, #dceefb 0%, #e8eaf6 50%, #f3e5f5 100%);
    --window-bg: rgba(255, 255, 255, 0.88);
    --sidebar-bg: rgba(242, 242, 247, 0.78);
    --card-bg: rgba(255, 255, 255, 0.85);
    --card-hover: rgba(255, 255, 255, 0.98);
    --border: rgba(0, 0, 0, 0.08);
    --text: #1d1d1f;
    --muted: #6e6e73;
    --blue: #007aff;
    --green: #248a3d;
    --red: #d70015;
    --amber: #b25000;
    --input-bg: rgba(118, 118, 128, 0.12);
    --shadow: 0 28px 70px rgba(0, 0, 0, 0.16), 0 0 0 1px rgba(0,0,0,0.08);
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", sans-serif;
    background: var(--wallpaper); color: var(--text); min-height: 100vh;
    display: flex; align-items: center; justify-content: center; padding: 16px;
    font-variant-numeric: tabular-nums;
  }
  .mac-window {
    width: 100%; max-width: 1400px; height: 93vh; min-height: 670px;
    background: var(--window-bg); backdrop-filter: blur(36px) saturate(180%);
    -webkit-backdrop-filter: blur(36px) saturate(180%);
    border-radius: 18px; box-shadow: var(--shadow); display: flex; overflow: hidden;
  }
  .sidebar {
    width: 245px; background: var(--sidebar-bg); border-right: 1px solid var(--border);
    padding: 16px 14px; display: flex; flex-direction: column; justify-content: space-between; flex-shrink: 0;
  }
  .traffic-lights { display: flex; gap: 8px; padding: 2px 6px 16px; align-items: center; }
  .dot { width: 12px; height: 12px; border-radius: 50%; }
  .dot.r { background: #ff5f56; } .dot.y { background: #ffbd2e; } .dot.g { background: #27c93f; }
  .app-brand { font-size: 13px; font-weight: 700; margin-left: 8px; }
  .nav-group-label { font-size: 10.5px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.6px; padding: 10px 10px 5px; }
  .nav-list { display: flex; flex-direction: column; }
  .nav-item {
    display: flex; align-items: center; gap: 9px; padding: 8px 12px; border-radius: 9px;
    cursor: pointer; font-size: 13.5px; font-weight: 500; transition: 0.15s; margin-bottom: 2px; user-select: none; white-space: nowrap;
  }
  .nav-item:hover { background: var(--input-bg); }
  .nav-item.active { background: var(--blue); color: #fff; font-weight: 600; }
  .side-footer { background: var(--card-bg); border: 1px solid var(--border); border-radius: 12px; padding: 12px; }
  .side-footer label { display: block; font-size: 11px; color: var(--muted); margin-bottom: 4px; font-weight: 600; }
  .mac-input {
    width: 100%; background: var(--input-bg); border: 1px solid var(--border); color: var(--text);
    border-radius: 8px; padding: 7px 10px; font-size: 13px; font-family: inherit; outline: none;
  }
  .main { flex: 1; display: flex; flex-direction: column; overflow: hidden; }
  .toolbar {
    min-height: 58px; border-bottom: 1px solid var(--border); padding: 10px 20px;
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px; flex-shrink: 0;
  }
  .toolbar-left, .toolbar-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .view-title { font-size: 16px; font-weight: 600; }
  .pill-badge { font-size: 12px; font-weight: 600; padding: 4px 10px; border-radius: 999px; background: var(--input-bg); border: 1px solid var(--border); }
  .pill-badge.green { background: rgba(48,209,88,0.16); color: var(--green); border-color: rgba(48,209,88,0.3); }
  .pill-badge.red { background: rgba(255,69,58,0.16); color: var(--red); border-color: rgba(255,69,58,0.3); }
  .segmented { display: flex; background: var(--input-bg); padding: 3px; border-radius: 9px; border: 1px solid var(--border); }
  .seg-btn { border: none; background: transparent; color: var(--muted); font-size: 12px; font-weight: 600; padding: 5px 10px; border-radius: 6px; cursor: pointer; font-family: inherit; }
  .seg-btn.active { background: var(--card-hover); color: var(--text); }
  .btn-primary { background: var(--blue); color: #fff; border: none; border-radius: 8px; padding: 8px 14px; font-size: 13px; font-weight: 600; cursor: pointer; font-family: inherit; }
  .btn-primary:disabled { opacity: 0.55; cursor: wait; }
  .btn-ghost { background: var(--input-bg); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px; font-size: 12px; cursor: pointer; font-family: inherit; font-weight: 500; }

  .content { flex: 1; overflow-y: auto; padding: 18px 20px; -webkit-overflow-scrolling: touch; }
  .view { display: none; }
  .view.active { display: block; animation: fadeIn 0.2s ease; }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }

  .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px; }
  .two-col { display: grid; grid-template-columns: 1.2fr 1fr; gap: 16px; }
  .card { background: var(--card-bg); border: 1px solid var(--border); border-radius: 14px; padding: 15px 16px; margin-bottom: 14px; }
  .kpi-label { font-size: 11.5px; color: var(--muted); font-weight: 500; margin-bottom: 4px; }
  .kpi-val { font-size: 20px; font-weight: 700; letter-spacing: -0.4px; }
  .kpi-sub { font-size: 11.5px; color: var(--muted); margin-top: 3px; }
  .section-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; gap: 8px; flex-wrap: wrap; }
  .section-head h3 { font-size: 14px; font-weight: 600; }

  .tbl-wrap { overflow-x: auto; -webkit-overflow-scrolling: touch; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; min-width: 580px; }
  th { text-align: left; color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; padding: 8px; border-bottom: 1px solid var(--border); }
  td { padding: 9px 8px; border-bottom: 1px solid var(--border); vertical-align: middle; }
  tr:last-child td { border-bottom: none; }
  .tag { display: inline-block; padding: 3px 7px; border-radius: 6px; font-size: 11px; font-weight: 600; background: var(--input-bg); margin: 1px 2px; }
  .tag.buy { background: rgba(10,132,255,0.18); color: var(--blue); }
  .tag.hold, .tag.bullish { background: rgba(48,209,88,0.18); color: var(--green); }
  .tag.exit, .tag.bearish { background: rgba(255,69,58,0.18); color: var(--red); }
  .tag.neutral { background: rgba(255,214,10,0.18); color: var(--amber); }
  .chips { display: flex; flex-wrap: wrap; gap: 8px; }
  .chip { background: rgba(255,69,58,0.14); color: var(--red); border: 1px solid rgba(255,69,58,0.28); padding: 5px 10px; border-radius: 8px; font-size: 12px; font-weight: 600; }
  .news-item { padding: 8px 0; border-bottom: 1px solid var(--border); font-size: 12.5px; line-height: 1.45; display: flex; justify-content: space-between; gap: 10px; align-items: center; }
  .news-item a { color: var(--text); text-decoration: none; font-weight: 500; }
  .chart-wrap { height: 240px; position: relative; }
  #tvChart { width: 100%; height: 310px; }

  /* Mobile Phone Optimization */
  @media (max-width: 820px) {
    body { padding: 0; display: block; }
    .mac-window { flex-direction: column; height: auto; min-height: 100vh; border-radius: 0; box-shadow: none; }
    .sidebar { width: 100%; border-right: none; border-bottom: 1px solid var(--border); padding: 12px; gap: 10px; }
    .traffic-lights { padding: 0 0 8px; }
    .nav-group-label { display: none; }
    .nav-list { flex-direction: row; overflow-x: auto; gap: 6px; padding-bottom: 4px; -webkit-overflow-scrolling: touch; }
    .nav-item { margin-bottom: 0; padding: 7px 11px; font-size: 12.5px; background: var(--input-bg); }
    .side-footer { display: flex; align-items: center; gap: 10px; padding: 8px 10px; flex-wrap: wrap; }
    .side-footer > div:first-child { display: none; }
    .side-footer .mac-input { max-width: 130px; }
    .toolbar { padding: 10px 14px; }
    .content { padding: 12px 14px; }
    .kpi-grid { grid-template-columns: repeat(2, 1fr); gap: 8px; }
    .two-col { grid-template-columns: 1fr; }
    .kpi-val { font-size: 18px; }
  }
</style>
</head>
<body>
<div class="mac-window">
  <aside class="sidebar">
    <div>
      <div class="traffic-lights">
        <span class="dot r"></span><span class="dot y"></span><span class="dot g"></span>
        <span class="app-brand">Nifty200 Quant</span>
      </div>
      <div class="nav-group-label">Trading Desk</div>
      <div class="nav-list">
        <div class="nav-item active" onclick="switchView('scanner', 'Live Scanner', this)">⚡ Scanner</div>
        <div class="nav-item" onclick="switchView('analyst', 'Pattern & Chart Lab', this)">🕯️ Patterns</div>
        <div class="nav-item" onclick="switchView('macro', 'Macro & News', this)">🌍 News</div>
        <div class="nav-item" onclick="switchView('backtest', 'Backtest Lab', this)">📊 Backtest</div>
        <div class="nav-item" onclick="switchView('holdings', 'My Holdings', this)">💼 Holdings</div>
      </div>
    </div>

    <div class="side-footer">
      <div style="font-size:11px; color:var(--green); font-weight:600; margin-bottom:8px;">✓ 100% Pure Math · Zero AI</div>
      <label style="margin:0;">Capital (₹)</label>
      <input type="number" id="capitalInput" class="mac-input" value="500000" step="50000" />
      <button class="btn-ghost" onclick="toggleTheme()" id="themeBtn" style="margin-top:6px;">☀️ Light</button>
    </div>
  </aside>

  <section class="main">
    <header class="toolbar">
      <div class="toolbar-left">
        <span class="view-title" id="viewTitle">Live Scanner</span>
        <span class="pill-badge" id="regimeBadge">Ready</span>
      </div>
      <div class="toolbar-right">
        <label style="font-size:12px;display:flex;align-items:center;gap:5px;cursor:pointer;">
          <input type="checkbox" id="filterWicksChk" /> Hide Weak Wicks
        </label>
        <div class="segmented">
          <button class="seg-btn active" id="modeT3" onclick="setMode('T3')">T3 · 0.75%</button>
          <button class="seg-btn" id="modeT5" onclick="setMode('T5')">T5 · 1.0%</button>
        </div>
        <button class="btn-primary" id="scanBtn" onclick="runScan(false)">↻ Run Scan</button>
      </div>
    </header>

    <div class="content">
      <div class="view active" id="view-scanner">
        <div class="kpi-grid">
          <div class="card"><div class="kpi-label">Nifty 50 Close</div><div class="kpi-val" id="kpiNifty">--</div><div class="kpi-sub" id="kpiDate">Tap Run Scan</div></div>
          <div class="card"><div class="kpi-label">50 / 200 EMA</div><div class="kpi-val" id="kpiEmas" style="font-size:15px;padding-top:4px;">-- / --</div><div class="kpi-sub" id="kpiUniverse">Nifty 200</div></div>
          <div class="card"><div class="kpi-label">Buy Signals</div><div class="kpi-val" id="kpiBuys" style="color:var(--blue)">--</div><div class="kpi-sub">Sorted by Score</div></div>
          <div class="card"><div class="kpi-label">Bearish Flips</div><div class="kpi-val" id="kpiExits" style="color:var(--red)">--</div><div class="kpi-sub">SuperTrend Red</div></div>
        </div>
        <div class="card">
          <div class="section-head"><h3>Today's Buy Signals</h3></div>
          <div class="tbl-wrap">
            <table>
              <thead><tr><th>Score</th><th>Ticker</th><th>Close</th><th>GTT SL</th><th>Shares</th><th>Candle</th><th>Chart Pattern</th><th>Actions</th></tr></thead>
              <tbody id="buyTableBody"><tr><td colspan="8" style="text-align:center;color:var(--muted);padding:24px;">Tap <b>Run Scan</b> above to fetch today's signals.</td></tr></tbody>
            </table>
          </div>
        </div>
        <div class="card">
          <div class="section-head"><h3>Bearish SuperTrend Flips Today</h3></div>
          <div class="chips" id="exitChips"><span style="color:var(--muted);font-size:12.5px;">Run scan to check exits.</span></div>
        </div>
      </div>

      <div class="view" id="view-analyst">
        <div class="card" style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;">
          <input type="text" id="stockSearchInput" class="mac-input" style="max-width:220px;" placeholder="Ticker (e.g. DIVISLAB)" onkeydown="if(event.key==='Enter')runStockLab()" />
          <button class="btn-primary" id="stockBtn" onclick="runStockLab()">🕯️ Analyze Chart</button>
        </div>
        <div id="stockOut" style="display:none;">
          <div class="kpi-grid">
            <div class="card"><div class="kpi-label">Pattern Score</div><div class="kpi-val" id="stScore">--</div><div class="kpi-sub" id="stVerdict">--</div></div>
            <div class="card"><div class="kpi-label">Candle Type</div><div class="kpi-val" id="stCandle" style="font-size:15px;">--</div><div class="kpi-sub" id="stWickInfo">--</div></div>
            <div class="card"><div class="kpi-label">Res / Sup</div><div class="kpi-val" id="stResSup" style="font-size:15px;">--</div><div class="kpi-sub" id="stDist">--</div></div>
            <div class="card"><div class="kpi-label">Price & News</div><div class="kpi-val" id="stPe" style="font-size:16px;">--</div><div class="kpi-sub" id="stNewsMood">--</div></div>
          </div>
          <div class="card">
            <div class="section-head"><h3 id="chartHeader">Candlestick Chart</h3><div id="chartPatternBadges"></div></div>
            <div id="tvChart"></div>
          </div>
          <div class="two-col">
            <div class="card"><div class="section-head"><h3>Pattern Breakdown</h3></div><ul id="stReasons" style="padding-left:18px;font-size:13px;line-height:1.75;"></ul><div style="margin-top:10px;font-size:12px;color:var(--muted);" id="stFund"></div></div>
            <div class="card"><div class="section-head"><h3>Company Headlines</h3></div><div id="stNewsFeed"></div></div>
          </div>
        </div>
      </div>

      <div class="view" id="view-macro">
        <div class="card" style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
          <div><h3>Global Macro & India News Pulse</h3><p style="font-size:12px;color:var(--muted);">Crude, Fed, RBI & Tariffs → Sector Impact</p></div>
          <button class="btn-primary" id="macroBtn" onclick="runMacro()">↻ Scan News</button>
        </div>
        <div id="macroResult" style="display:none;">
          <div class="kpi-grid" style="grid-template-columns:1fr 1fr;">
            <div class="card"><div class="kpi-label">Macro Mood</div><div class="kpi-val" id="mMood">--</div></div>
            <div class="card"><div class="kpi-label">Sentiment Score</div><div class="kpi-val" id="mScore" style="color:var(--blue)">--</div></div>
          </div>
          <div class="card"><div class="section-head"><h3>Detected Catalysts</h3></div><div id="mCatalysts"></div></div>
        </div>
        <div class="two-col">
          <div class="card"><div class="section-head"><h3>Global Headlines</h3></div><div id="globalNewsFeed"></div></div>
          <div class="card"><div class="section-head"><h3>Indian Headlines</h3></div><div id="indiaNewsFeed"></div></div>
        </div>
      </div>

      <div class="view" id="view-backtest">
        <div class="kpi-grid">
          <div class="card"><div class="kpi-label">CAGR (Recent)</div><div class="kpi-val" id="btCagr" style="color:var(--green)">--</div><div class="kpi-sub" id="btFinalVal">--</div></div>
          <div class="card"><div class="kpi-label">Max Drawdown</div><div class="kpi-val" id="btDd" style="color:var(--red)">--</div><div class="kpi-sub" id="btCalmar">--</div></div>
          <div class="card"><div class="kpi-label">Profit Factor</div><div class="kpi-val" id="btPf">--</div><div class="kpi-sub" id="btWin">--</div></div>
          <div class="card"><div class="kpi-label">Total Trades</div><div class="kpi-val" id="btTrades">--</div><div class="kpi-sub">After 0.35% Costs</div></div>
        </div>
        <div class="card"><div class="section-head"><h3>Equity Curve vs Nifty 50</h3><button class="btn-ghost" onclick="loadBacktest()">↻ Recalculate</button></div><div class="chart-wrap"><canvas id="eqChart"></canvas></div></div>
        <div class="card tbl-wrap"><table><thead><tr><th>Year</th><th>Strategy</th><th>Nifty 50</th><th>Alpha</th></tr></thead><tbody id="yearlyBody"></tbody></table></div>
      </div>

      <div class="view" id="view-holdings">
        <div class="card" style="display:flex;gap:8px;flex-wrap:wrap;">
          <input type="text" id="holdTicker" class="mac-input" style="max-width:170px;" placeholder="Ticker (DIVISLAB)" />
          <input type="number" id="holdEntry" class="mac-input" style="max-width:140px;" placeholder="Entry (₹)" />
          <button class="btn-primary" onclick="addHolding()">+ Add</button>
          <button class="btn-ghost" onclick="runScan(false)">Check Live</button>
        </div>
        <div class="card tbl-wrap"><table><thead><tr><th>Ticker</th><th>Entry</th><th>Close</th><th>P&L%</th><th>ST Level</th><th>Candle</th><th>Action</th><th></th></tr></thead><tbody id="holdingsBody"></tbody></table></div>
      </div>
    </div>
  </section>
</div>

<script>
  let currentMode = "T3", eqChartInstance = null, btLoaded = false;
  let holdings = JSON.parse(localStorage.getItem("n200_holdings") || "[]");

  function toggleTheme() { document.body.classList.toggle("light"); document.getElementById("themeBtn").innerText = document.body.classList.contains("light") ? "🌙 Dark" : "☀️ Light"; }
  function switchView(id, title, el) {
    document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
    document.querySelectorAll(".nav-item").forEach(n => n.classList.remove("active"));
    document.getElementById("view-" + id).classList.add("active");
    if (el) el.classList.add("active");
    document.getElementById("viewTitle").innerText = title;
    if (id === "backtest" && !btLoaded) loadBacktest();
    if (id === "holdings") renderHoldingsTable();
  }
  function setMode(m) {
    currentMode = m;
    document.getElementById("modeT3").classList.toggle("active", m === "T3");
    document.getElementById("modeT5").classList.toggle("active", m === "T5");
    btLoaded = false;
    if (document.getElementById("view-backtest").classList.contains("active")) loadBacktest();
  }

  async function runScan(refresh) {
    const btn = document.getElementById("scanBtn"); btn.disabled = true; btn.innerText = "Scanning...";
    const cap = Number(document.getElementById("capitalInput").value || 500000);
    const filter_wicks = document.getElementById("filterWicksChk").checked;
    try {
      const res = await fetch("api/scan", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({capital: cap, mode: currentMode, holdings, refresh, filter_wicks}) });
      const d = await res.json();
      document.getElementById("kpiNifty").innerText = d.nifty.close.toLocaleString("en-IN");
      document.getElementById("kpiDate").innerText = "Candle: " + d.date;
      document.getElementById("kpiEmas").innerText = `${d.nifty.ema50.toLocaleString("en-IN")} / ${d.nifty.ema200.toLocaleString("en-IN")}`;
      document.getElementById("kpiUniverse").innerText = `${d.universe_count} Stocks`;
      document.getElementById("kpiBuys").innerText = d.buys.length;
      document.getElementById("kpiExits").innerText = d.exits.length;

      const badge = document.getElementById("regimeBadge");
      badge.className = "pill-badge " + (d.nifty.green ? "green" : "red");
      badge.innerText = d.nifty.green ? "🟢 Market GREEN" : "🔴 Market RED";

      const tbody = document.getElementById("buyTableBody");
      tbody.innerHTML = !d.buys.length ? `<tr><td colspan="8" style="text-align:center;color:var(--muted);padding:20px;">No qualifying signals on ${d.date}.</td></tr>` :
        d.buys.map(b => {
          const sCls = b.pat_score >= 75 ? "bullish" : (b.pat_score < 55 ? "bearish" : "neutral");
          const cCls = b.candle_bias === "Bullish" && !b.is_weak_wick ? "bullish" : (b.candle_bias === "Bearish" ? "bearish" : "neutral");
          const pTags = (b.chart_patterns || []).map(p => `<span class="tag ${p.includes('⚠️')?'bearish':'buy'}">${p}</span>`).join("");
          return `<tr>
            <td><span class="tag ${sCls}">${b.pat_score}/100</span></td>
            <td><b>${b.ticker}</b></td><td>₹${b.close}</td>
            <td style="color:var(--red);font-weight:600;">₹${b.stop_loss}</td>
            <td><span class="tag buy">${b.shares}</span> <span style="font-size:11px;color:var(--muted);">(${b.alloc_pct}%)</span></td>
            <td><span class="tag ${cCls}">${b.candle}</span></td>
            <td>${pTags}</td>
            <td style="display:flex;gap:5px;">
              <button class="btn-primary" style="padding:4px 8px;font-size:11px;" onclick="jumpStock('${b.ticker}')">🕯️ Chart</button>
              <button class="btn-ghost" style="padding:4px 8px;font-size:11px;" onclick="quickAdd('${b.ticker}',${b.close})">+ Track</button>
            </td>
          </tr>`;
        }).join("");

      document.getElementById("exitChips").innerHTML = d.exits.length ? d.exits.map(e => `<span class="chip">${e}</span>`).join("") : `<span style="color:var(--muted);font-size:12.5px;">None today.</span>`;
      if (d.holdings && d.holdings.length) renderHoldingsLive(d.holdings);
    } finally { btn.disabled = false; btn.innerText = "↻ Run Scan"; }
  }

  function jumpStock(ticker) {
    document.getElementById("stockSearchInput").value = ticker;
    switchView("analyst", "Pattern & Chart Lab", document.querySelectorAll(".nav-item")[1]);
    runStockLab();
  }

  async function runStockLab() {
    const ticker = document.getElementById("stockSearchInput").value.trim() || "RELIANCE";
    const btn = document.getElementById("stockBtn"); btn.disabled = true; btn.innerText = "Loading...";
    try {
      const res = await fetch("api/stock", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({ticker}) });
      const d = await res.json();
      const pat = d.patterns || {};
      document.getElementById("stockOut").style.display = "block";
      document.getElementById("stScore").innerText = `${pat.score || 0} / 100`;
      document.getElementById("stVerdict").innerText = pat.verdict || "--";
      document.getElementById("stCandle").innerText = pat.candle_pattern || "--";
      document.getElementById("stWickInfo").innerText = `Close Rank: ${pat.ibs || 0}% | Wick: ${pat.upper_wick_pct || 0}%`;
      document.getElementById("stResSup").innerText = `₹${pat.resistance || "--"} / ₹${pat.support || "--"}`;
      document.getElementById("stDist").innerText = `Res: +${pat.dist_to_res_pct || 0}% | Sup: -${pat.dist_to_sup_pct || 0}%`;
      document.getElementById("stPe").innerText = `₹${d.tech.close || "--"}`;
      document.getElementById("stNewsMood").innerText = `News: ${d.news_mood} | RSI: ${d.tech.rsi14 || "--"}`;
      document.getElementById("chartHeader").innerText = `${d.ticker} — Candlestick Chart`;
      document.getElementById("chartPatternBadges").innerHTML = (pat.chart_patterns || []).map(p => `<span class="tag ${p.includes('⚠️')?'bearish':'buy'}">${p}</span>`).join("");
      document.getElementById("stReasons").innerHTML = (pat.reasons || []).map(r => `<li>${r}</li>`).join("");
      document.getElementById("stFund").innerText = `Sector: ${d.info.sector || "N/A"} | P/E: ${d.info.pe || "--"} | ROE: ${d.info.roe_pct || "--"}%`;
      document.getElementById("stNewsFeed").innerHTML = d.news.map(n => `<div class="news-item"><a href="${n.link}" target="_blank">${n.title}</a><span class="tag ${n.sentiment.toLowerCase()}">${n.sentiment}</span></div>`).join("");

      const chartEl = document.getElementById("tvChart"); chartEl.innerHTML = "";
      if (d.candles_chart && d.candles_chart.length) {
        const tvChart = LightweightCharts.createChart(chartEl, {
          layout: { background: { type: "solid", color: "transparent" }, textColor: "#98989d" },
          grid: { vertLines: { color: "rgba(128,128,128,0.12)" }, horzLines: { color: "rgba(128,128,128,0.12)" } },
          width: chartEl.clientWidth || 350, height: 310,
          timeScale: { borderColor: "rgba(128,128,128,0.2)" }, rightPriceScale: { borderColor: "rgba(128,128,128,0.2)" }
        });
        const cs = tvChart.addCandlestickSeries({ upColor: "#30d158", downColor: "#ff453a", borderUpColor: "#30d158", borderDownColor: "#ff453a", wickUpColor: "#30d158", wickDownColor: "#ff453a" });
        cs.setData(d.candles_chart);
        const emaS = tvChart.addLineSeries({ color: "#0a84ff", lineWidth: 1.5 });
        emaS.setData(d.ema50_chart);
        if (pat.resistance) cs.createPriceLine({ price: pat.resistance, color: "#ff453a", lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: "Res" });
        if (pat.support) cs.createPriceLine({ price: pat.support, color: "#30d158", lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: "Sup" });
        tvChart.timeScale().fitContent();
      }
    } finally { btn.disabled = false; btn.innerText = "🕯️ Analyze Chart"; }
  }

  async function runMacro() {
    const btn = document.getElementById("macroBtn"); btn.disabled = true; btn.innerText = "Scanning...";
    try {
      const res = await fetch("api/macro", { method: "POST" });
      const d = await res.json();
      document.getElementById("macroResult").style.display = "block";
      document.getElementById("mMood").innerText = d.mood;
      document.getElementById("mScore").innerText = d.score + " / 10";
      document.getElementById("mCatalysts").innerHTML = d.catalysts.length ? d.catalysts.map(c => `
        <div style="padding:10px 0;border-bottom:1px solid var(--border);">
          <div style="display:flex;justify-content:space-between;margin-bottom:4px;"><b>${c.theme}: ${c.summary}</b><span class="tag ${c.impact.toLowerCase()}">${c.impact}</span></div>
          <div style="font-size:12px;color:var(--muted);margin-bottom:4px;">"${c.sample_headline}..."</div>
          <div style="font-size:12px;"><span style="color:var(--green);">▲ Helped:</span> ${c.helped} &nbsp;|&nbsp; <span style="color:var(--red);">▼ Hurt:</span> ${c.hurt}</div>
        </div>`).join("") : `<span style="color:var(--muted);font-size:12.5px;">No major macro rule triggers today.</span>`;
      document.getElementById("globalNewsFeed").innerHTML = d.global.map(n => `<div class="news-item"><a href="${n.link}" target="_blank">${n.title}</a><span class="tag ${n.sentiment.toLowerCase()}">${n.sentiment}</span></div>`).join("");
      document.getElementById("indiaNewsFeed").innerHTML = d.india.map(n => `<div class="news-item"><a href="${n.link}" target="_blank">${n.title}</a><span class="tag ${n.sentiment.toLowerCase()}">${n.sentiment}</span></div>`).join("");
    } finally { btn.disabled = false; btn.innerText = "↻ Scan News"; }
  }

  async function loadBacktest() {
    const cap = Number(document.getElementById("capitalInput").value || 500000);
    document.getElementById("btCagr").innerText = "Loading...";
    const res = await fetch("api/backtest", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({capital: cap, mode: currentMode}) });
    const d = await res.json(); btLoaded = true;
    document.getElementById("btCagr").innerText = d.kpis.cagr + "%";
    document.getElementById("btFinalVal").innerText = "Final: ₹" + d.kpis.final_val.toLocaleString("en-IN");
    document.getElementById("btDd").innerText = d.kpis.max_dd + "%";
    document.getElementById("btCalmar").innerText = "Calmar: " + d.kpis.calmar;
    document.getElementById("btPf").innerText = d.kpis.pf;
    document.getElementById("btWin").innerText = "Win Rate: " + d.kpis.win_rate + "%";
    document.getElementById("btTrades").innerText = d.kpis.trades;
    document.getElementById("yearlyBody").innerHTML = d.yearly.map(y => {
      const alpha = (y.strat - y.nifty).toFixed(1);
      return `<tr><td><b>${y.year}</b></td><td style="color:${y.strat>=0?'var(--green)':'var(--red)'};font-weight:600;">${y.strat}%</td><td>${y.nifty}%</td><td style="color:${alpha>=0?'var(--green)':'var(--red)'};">${alpha>=0?'+':''}${alpha}%</td></tr>`;
    }).join("");
    const ctx = document.getElementById("eqChart").getContext("2d");
    if (eqChartInstance) eqChartInstance.destroy();
    const grad = ctx.createLinearGradient(0, 0, 0, 240);
    grad.addColorStop(0, "rgba(10,132,255,0.32)"); grad.addColorStop(1, "rgba(10,132,255,0)");
    eqChartInstance = new Chart(ctx, {
      type: "line",
      data: { labels: d.chart.labels, datasets: [
        { label: `Strategy (${currentMode})`, data: d.chart.strat, borderColor: "#0a84ff", backgroundColor: grad, fill: true, tension: 0.25, pointRadius: 0, borderWidth: 2.2 },
        { label: "Nifty 50", data: d.chart.nifty, borderColor: "#8e8e93", borderDash: [5,5], tension: 0.25, pointRadius: 0, borderWidth: 1.5 }
      ]},
      options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { labels: { color: "#98989d" } } }, scales: { x: { grid: { display: false }, ticks: { color: "#98989d", maxTicksLimit: 8 } }, y: { grid: { color: "rgba(128,128,128,0.15)" }, ticks: { color: "#98989d" } } } }
    });
  }

  function quickAdd(ticker, price) { holdings.push({ticker, entry: price}); localStorage.setItem("n200_holdings", JSON.stringify(holdings)); alert(`Added ${ticker} to Holdings`); }
  function addHolding() {
    const t = document.getElementById("holdTicker").value.trim().toUpperCase(), e = Number(document.getElementById("holdEntry").value || 0);
    if (!t) return; holdings.push({ticker: t, entry: e}); localStorage.setItem("n200_holdings", JSON.stringify(holdings));
    document.getElementById("holdTicker").value = ""; document.getElementById("holdEntry").value = ""; renderHoldingsTable();
  }
  function removeHolding(i) { holdings.splice(i, 1); localStorage.setItem("n200_holdings", JSON.stringify(holdings)); renderHoldingsTable(); }
  function renderHoldingsTable() {
    const b = document.getElementById("holdingsBody");
    b.innerHTML = !holdings.length ? `<tr><td colspan="8" style="text-align:center;color:var(--muted);padding:20px;">No holdings yet.</td></tr>` :
      holdings.map((h, i) => `<tr><td><b>${h.ticker}</b></td><td>₹${h.entry}</td><td>--</td><td>--</td><td>--</td><td>--</td><td><span class="tag">Check Live</span></td><td><button class="btn-ghost" onclick="removeHolding(${i})">Remove</button></td></tr>`).join("");
  }
  function renderHoldingsLive(list) {
    document.getElementById("holdingsBody").innerHTML = list.map((h, i) => {
      if (!h.found) return `<tr><td><b>${h.ticker}</b></td><td colspan="6">Not found</td><td><button class="btn-ghost" onclick="removeHolding(${i})">Remove</button></td></tr>`;
      return `<tr><td><b>${h.ticker}</b></td><td>₹${h.entry}</td><td>₹${h.close}</td><td style="color:${h.pnl_pct>=0?'var(--green)':'var(--red)'};font-weight:600;">${h.pnl_pct}%</td><td>₹${h.st_level}</td><td><span class="tag">${h.candle}</span></td><td><span class="tag ${h.bullish?'hold':'exit'}">${h.bullish?'HOLD':'EXIT OPEN'}</span></td><td><button class="btn-ghost" onclick="removeHolding(${i})">Remove</button></td></tr>`;
    }).join("");
  }
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return HTML_APP

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)