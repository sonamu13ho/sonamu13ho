"""Whale Diamond + cloud backtest (logic ported from pine/whale_diamond.pine).

Data: Binance USDT-M futures BTCUSDT 1m klines (data.binance.vision).
"""
import glob, sys, zipfile, io
import numpy as np
import pandas as pd

DATA = sys.argv[1]
OUT = sys.argv[2]
# candle: 1분봉 양봉/음봉으로 매수·매도 추정 (파인스크립트와 동일)
# taker : 실제 체결 데이터의 시장가 매수량(taker_buy_volume) 사용
DELTA_MODE = sys.argv[3] if len(sys.argv) > 3 else "candle"
EVAL_START = pd.Timestamp("2026-08-01", tz="UTC")
FEE = 0.001  # round trip (taker 0.05% x 2)

# ── load ────────────────────────────────────────────────────────────────────
frames = []
for f in sorted(glob.glob(f"{DATA}/*.zip")):
    with zipfile.ZipFile(f) as z:
        frames.append(pd.read_csv(z.open(z.namelist()[0])))
m1 = pd.concat(frames)
m1["t"] = pd.to_datetime(m1["open_time"], unit="ms", utc=True)
m1 = m1.set_index("t")[["open", "high", "low", "close", "volume", "taker_buy_volume"]].astype(float)
m1 = m1[~m1.index.duplicated()].sort_index()
print("1m bars:", len(m1), m1.index[0], "→", m1.index[-1])

def resample(df, rule):
    return df.resample(rule, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()

def ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()

# 1m sub-bar up/down volume (Pine: c>o → up, c<o → down, else half/half)
if DELTA_MODE == "taker":
    sub_up = m1.taker_buy_volume.to_numpy()
else:
    sub_up = np.where(m1.close > m1.open, m1.volume, np.where(m1.close < m1.open, 0, m1.volume / 2))
m1["upv"] = sub_up
m1["dnv"] = m1.volume - sub_up

def htf_series(src_df, tf_rule, chart_idx, kind, length):
    """Value of previous *closed* HTF bar, aligned to chart bars (lookahead_on + [1])."""
    h = resample(src_df, tf_rule)
    if kind == "hl":
        a, b = ema(h.high, length), ema(h.low, length)
    else:
        a = b = ema(h.close, length)
    a, b = a.shift(1), b.shift(1)
    key = chart_idx.floor(tf_rule) if tf_rule != "1D" else chart_idx.floor("1D")
    return a.reindex(key).to_numpy(), b.reindex(key).to_numpy()

TF_MIN = {"1min": 1, "5min": 5, "15min": 15, "60min": 60, "240min": 240, "1D": 1440}

def clouds(df, chart_rule, version):
    """Return list of (name, upper, lower) arrays."""
    out = []
    if version == "old":
        spec = [("구름1(차트,±0.5%)", chart_rule, 0.5), ("구름2(4h,±1%)", "240min", 1.0), ("구름3(일봉,±2%)", "1D", 2.0)]
        for name, tf, pct in spec:
            if TF_MIN[tf] <= TF_MIN[chart_rule]:
                mid = ema(df.close, 60).to_numpy()
            else:
                mid, _ = htf_series(m1, tf, df.index, "c", 60)
            out.append((name, mid * (1 + pct / 100), mid * (1 - pct / 100)))
    else:
        spec = [("구름1 흰(5m)", "5min"), ("구름2 초록(15m)", "15min"), ("구름3 노랑(1h)", "60min"), ("구름4 주황(4h)", "240min")]
        for name, tf in spec:
            if TF_MIN[tf] <= TF_MIN[chart_rule]:
                up, dn = ema(df.high, 60).to_numpy(), ema(df.low, 60).to_numpy()
            else:
                up, dn = htf_series(m1, tf, df.index, "hl", 60)
            out.append((name, up, dn))
    return out

def diamonds(df):
    v = df.volume
    dv = (df.high + df.low + df.close) / 3 * v
    va, vs = v.rolling(20).mean().shift(1), v.rolling(20).std(ddof=0).shift(1)
    da, ds = dv.rolling(20).mean().shift(1), dv.rolling(20).std(ddof=0).shift(1)
    vz = ((v - va) / vs).where(vs > 0, 0.0)
    dz = ((dv - da) / ds).where(ds > 0, 0.0)
    wz = np.maximum(vz, dz)
    spike = (v > va.fillna(0) * 2.5) & (wz >= 2.0)
    tot = df.upv + df.dnv
    delta = ((df.upv - df.dnv) / tot).where(tot > 0, 0.0)
    rng = df.high - df.low
    lw = np.minimum(df.open, df.close) - df.low
    uw = df.high - np.maximum(df.open, df.close)
    swl = df.low <= df.low.rolling(10).min()
    swh = df.high >= df.high.rolling(10).max()
    impL = spike & (delta >= 0.25) & (df.close > df.open)
    impS = spike & (delta <= -0.25) & (df.close < df.open)
    absL = spike & swl & (rng > 0) & (lw >= rng * 0.5) & (df.close >= df.low + rng * 0.5)
    absS = spike & swh & (rng > 0) & (uw >= rng * 0.5) & (df.close <= df.low + rng * 0.5)
    rawL, rawS = (impL | absL).to_numpy(), (impS | absS).to_numpy()
    both = rawL & rawS
    return rawL & ~both, rawS & ~both, (absL | absS).to_numpy(), (wz >= 3.5).to_numpy()

def apply_cooldown(rawL, rawS, allowL, allowS, cd=5):
    L = np.zeros_like(rawL); S = np.zeros_like(rawS); last = -10**9
    for i in range(len(rawL)):
        l, s = rawL[i] and allowL[i], rawS[i] and allowS[i]
        if (l or s) and i - last > cd:
            L[i], S[i] = l, s; last = i
    return L, S

def atr(df, n=14):
    pc = df.close.shift(1)
    tr = np.maximum(df.high - df.low, np.maximum((df.high - pc).abs(), (df.low - pc).abs()))
    return tr.ewm(alpha=1 / n, adjust=False).mean().to_numpy()

def first_touch(h, l, c, i, dirn, a, maxbars, entry=None):
    """+1 if price moves +1 ATR in dirn before -1 ATR, -1 opposite, 0 timeout. Ties = loss."""
    e = c[i] if entry is None else entry
    up, dn = e + a, e - a
    for j in range(i + 1, min(i + 1 + maxbars, len(c))):
        hitU, hitD = h[j] >= up, l[j] <= dn
        if dirn > 0:
            if hitD: return -1
            if hitU: return 1
        else:
            if hitU: return -1
            if hitD: return 1
    return 0

def evaluate(df, L, S, horizons):
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    A = atr(df); ok = (df.index >= EVAL_START)
    n = len(c); rows = []
    for name, mask, d in (("롱", L, 1), ("숏", S, -1)):
        idx = np.where(mask & ok)[0]
        idx = idx[idx + 1 < n]
        rec = {"방향": name, "신호수": len(idx)}
        if len(idx) == 0:
            rows.append(rec); continue
        for hname, hb in horizons:
            r = []
            for i in idx:
                j = min(i + hb, n - 1)
                r.append(d * (c[j] / o[i + 1] - 1))
            r = np.array(r)
            rec[f"{hname} 승률"] = (r > 0).mean()
            rec[f"{hname} 평균(수수료후)"] = r.mean() - FEE
        ft = np.array([first_touch(h, l, c, i, d, A[i], horizons[-1][1]) for i in idx])
        rec["ATR 1:1 승률"] = (ft == 1).sum() / max((ft != 0).sum(), 1)
        rows.append(rec)
    return rows

def baseline(df, maxbars, step):
    h, l, c = (df[k].to_numpy() for k in ("high", "low", "close"))
    A = atr(df); ok = np.where(df.index >= EVAL_START)[0][::step]
    res = {}
    for name, d in (("롱", 1), ("숏", -1)):
        ft = np.array([first_touch(h, l, c, i, d, A[i], maxbars) for i in ok])
        res[name] = (ft == 1).sum() / max((ft != 0).sum(), 1)
    return res

def cloud_touch(df, up, dn, maxbars):
    """Support: prev close above upper, bar low touches upper → long test.
       Resistance: prev close below lower, bar high touches lower → short test."""
    h, l, c = (df[k].to_numpy() for k in ("high", "low", "close"))
    A = atr(df); ok = np.asarray(df.index >= EVAL_START)
    pc = np.roll(c, 1)
    sup = np.where(ok & (pc > up) & (l <= up) & ~np.isnan(up))[0]
    res = np.where(ok & (pc < dn) & (h >= dn) & ~np.isnan(dn))[0]
    # 같은 구간 반복 터치는 12봉 간격으로 하나만
    def thin(ix):
        keep, last = [], -10**9
        for i in ix:
            if i - last > 12: keep.append(i); last = i
        return np.array(keep, dtype=int)
    sup, res = thin(sup), thin(res)
    fs = np.array([first_touch(h, l, c, i, 1, A[i], maxbars, entry=up[i]) for i in sup])
    fr = np.array([first_touch(h, l, c, i, -1, A[i], maxbars, entry=dn[i]) for i in res])
    rate = lambda f: (f == 1).sum() / max((f != 0).sum(), 1)
    return len(sup), rate(fs), len(res), rate(fr)

lines = []
P = lambda s="": lines.append(s)
for chart_rule, horizons, step in (
        ("1min", [("15분", 15), ("1시간", 60), ("4시간", 240)], 7),
        ("5min", [("1시간", 12), ("4시간", 48), ("12시간", 144)], 3),
        ("15min", [("1시간", 4), ("4시간", 16), ("1일", 96)], 1)):
    df = m1 if chart_rule == "1min" else resample(m1[["open", "high", "low", "close", "volume"]], chart_rule)
    if chart_rule == "1min":
        df = m1.copy()
    else:
        df["upv"] = m1.upv.resample(chart_rule, label="left", closed="left").sum().reindex(df.index)
        df["dnv"] = m1.dnv.resample(chart_rule, label="left", closed="left").sum().reindex(df.index)
    rawL, rawS, isAbs, isBig = diamonds(df)
    maxbars = horizons[-1][1]
    base = baseline(df, maxbars, step)
    P(f"## 차트 {chart_rule}  [방향 판단: {DELTA_MODE}]  (평가 {EVAL_START.date()} ~ {df.index[-1].date()})")
    P(f"기준선(아무 때나 진입) ATR 1:1 승률 — 롱 {base['롱']:.1%}, 숏 {base['숏']:.1%}")
    allT = np.ones(len(df), bool)
    variants = [("다이아만", allT, allT)]
    for ver in ("old", "new"):
        for name, up, dn in clouds(df, chart_rule, ver):
            c = df.close.to_numpy()
            variants.append((f"{'기존' if ver == 'old' else '신규'} {name} 필터", c > up, c < dn))
    rows = []
    for vname, aL, aS in variants:
        L, S = apply_cooldown(rawL, rawS, aL, aS)
        for r in evaluate(df, L, S, horizons):
            r = {"조건": vname, **r}; rows.append(r)
    t = pd.DataFrame(rows)
    fmt = {k: (lambda x: f"{x:.1%}" if pd.notna(x) else "-") for k in t.columns if "승률" in k}
    fmt.update({k: (lambda x: f"{x*100:+.3f}%" if pd.notna(x) else "-") for k in t.columns if "평균" in k})
    P(t.to_string(index=False, formatters=fmt))
    P()
    P("구름 지지/저항 테스트 (구름에 닿은 뒤 1ATR 반등이 1ATR 이탈보다 먼저 올 확률)")
    for ver in ("old", "new"):
        for name, up, dn in clouds(df, chart_rule, ver):
            ns, rs, nr, rr = cloud_touch(df, up, dn, maxbars)
            P(f"  {'기존' if ver == 'old' else '신규'} {name:<16} 지지 {ns:5d}회 {rs:6.1%} | 저항 {nr:5d}회 {rr:6.1%}")
    P(); P()
    print("\n".join(lines[-60:])); sys.stdout.flush()

open(OUT, "w", encoding="utf-8").write("\n".join(lines))
