"""1시간봉 구름대(1h EMA60 고가/저가 채널) 이탈 → 재진입 통계.

pine/whale_diamond.pine 의 신규 구름 3(노랑, 1h)과 같은 선을 1분봉 위에 그려 놓고,
1분봉 종가가 구름 밖으로 나간 순간부터 가격이 다시 구름선에 닿을 때까지를
'이탈 1회'로 셉니다.

  · 이격도  = 이탈 중 가장 멀리 간 거리 (위: (고가-위선)/위선, 아래: (아래선-저가)/아래선)
  · 복귀 시간 = 이탈 시작(종가가 처음 구름 밖) → 고가/저가가 다시 구름선에 닿은 1분봉

사용법: python3 cloud_1h_reversion.py <klines zip 폴더> <결과 json>
"""
import glob, json, sys, zipfile
import numpy as np
import pandas as pd

DATA, OUT = sys.argv[1], sys.argv[2]
EMA_LEN = 60

frames = []
for f in sorted(glob.glob(f"{DATA}/*.zip")):
    with zipfile.ZipFile(f) as z:
        frames.append(pd.read_csv(z.open(z.namelist()[0]), usecols=[0, 1, 2, 3, 4]))
m1 = pd.concat(frames)
m1.columns = ["open_time", "open", "high", "low", "close"]
m1["t"] = pd.to_datetime(m1["open_time"], unit="ms", utc=True)
m1 = m1.set_index("t").drop(columns="open_time").astype(float)
m1 = m1[~m1.index.duplicated()].sort_index()

# 1h 구름: 마감된 직전 1h 봉의 EMA60(고가), EMA60(저가) — 파인의 lookahead_on + [1] 과 동일
h1 = m1.resample("60min", label="left", closed="left").agg({"high": "max", "low": "min"}).dropna()
upH = h1.high.ewm(span=EMA_LEN, adjust=False, min_periods=EMA_LEN).mean().shift(1)
dnH = h1.low.ewm(span=EMA_LEN, adjust=False, min_periods=EMA_LEN).mean().shift(1)
key = m1.index.floor("60min")
up = upH.reindex(key).to_numpy()
dn = dnH.reindex(key).to_numpy()
hi, lo, cl = m1.high.to_numpy(), m1.low.to_numpy(), m1.close.to_numpy()
ts = m1.index
valid = ~np.isnan(up)
start = int(np.argmax(valid))
print("1m bars:", len(m1), ts[start], "→", ts[-1])

THRESH = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0]
events = []
i, n = start, len(cl)
while i < n:
    if cl[i] > up[i]:
        side, s = "up", i
    elif cl[i] < dn[i]:
        side, s = "down", i
    else:
        i += 1; continue
    maxdev, maxat = 0.0, s
    reach = {}  # threshold → bar index first reached
    j, ret = s, None
    while j < n:
        if j > s and (lo[j] <= up[j] if side == "up" else hi[j] >= dn[j]):
            ret = j; break
        d = (hi[j] - up[j]) / up[j] * 100 if side == "up" else (dn[j] - lo[j]) / dn[j] * 100
        if d > maxdev:
            maxdev, maxat = d, j
            for x in THRESH:
                if d >= x and x not in reach:
                    reach[x] = j
        j += 1
    events.append({
        "side": side, "start": s, "ret": ret, "maxdev": maxdev,
        "minutes": None if ret is None else ret - s,
        "peak_min": maxat - s,
        "reach": {str(k): v for k, v in reach.items()},
        # 진입가: X% 이격선 가격, 청산가: 복귀한 봉의 구름선, 최악: 이탈 중 최고가/최저가
        "entry": {str(k): (up[v] * (1 + k / 100) if side == "up" else dn[v] * (1 - k / 100)) for k, v in reach.items()},
        "exit": None if ret is None else (up[ret] if side == "up" else dn[ret]),
        "peak_px": hi[maxat] if side == "up" else lo[maxat],
        # 이격이 줄어든 몫: 가격이 되돌아온 부분 vs 구름이 따라온 부분
        "gap_px": (hi[maxat] - up[maxat]) if side == "up" else (dn[maxat] - lo[maxat]),
        "cloud_move": None if ret is None else ((up[ret] - up[maxat]) if side == "up" else (dn[maxat] - dn[ret])),
    })
    i = (ret if ret is not None else n)
    # 복귀한 봉에서 바로 반대편/같은 편 재이탈 가능 → 다음 봉부터 다시 판단
    i += 1

print("excursions:", len(events), "open at end:", sum(e["ret"] is None for e in events))

def summary(evs):
    done = [e for e in evs if e["ret"] is not None]
    md = np.array([e["maxdev"] for e in evs])
    mins = np.array([e["minutes"] for e in done])
    q = lambda a, p: float(np.percentile(a, p)) if len(a) else None
    return {
        "count": len(evs), "returned": len(done),
        "dev_mean": float(md.mean()), "dev_median": q(md, 50),
        "dev_p75": q(md, 75), "dev_p90": q(md, 90), "dev_p95": q(md, 95), "dev_p99": q(md, 99), "dev_max": float(md.max()),
        "min_mean": float(mins.mean()), "min_median": q(mins, 50),
        "min_p75": q(mins, 75), "min_p90": q(mins, 90), "min_p95": q(mins, 95), "min_max": float(mins.max()),
    }

def conditional(evs):
    """이격도 X% 이상 벌어진 이탈만 골라서: 복귀 확률, 걸린 시간(이탈 시작부터 / X% 도달부터)."""
    rows = []
    for x in THRESH:
        sel = [e for e in evs if str(x) in e["reach"]]
        if not sel:
            continue
        done = [e for e in sel if e["ret"] is not None]
        t_from_x = np.array([e["ret"] - e["reach"][str(x)] for e in done])
        t_total = np.array([e["minutes"] for e in done])
        win = lambda m: sum(1 for e in sel if e["ret"] is not None and e["ret"] - e["reach"][str(x)] <= m) / len(sel)
        # X% 도달 후 그만큼 더 벌어지기 전에 복귀했는가 (예: 1% → 2% 가기 전에 복귀)
        more = sum(1 for e in sel if e["maxdev"] < 2 * x) / len(sel)
        # 역추세 매매 가정: X% 이격에서 구름 방향으로 진입 → 구름 닿으면 청산 (손절 없음, 수수료 0.1% 차감)
        sgn = lambda e: 1 if e["side"] == "up" else -1
        pnl = np.array([sgn(e) * (e["entry"][str(x)] - e["exit"]) / e["entry"][str(x)] * 100 - 0.1 for e in done])
        mae = np.array([sgn(e) * (e["peak_px"] - e["entry"][str(x)]) / e["entry"][str(x)] * 100 for e in sel])
        share = np.array([min(max(e["cloud_move"] / e["gap_px"], 0), 1) for e in done if e["gap_px"] > 0])
        rows.append({
            "x": x, "n": len(sel), "returned": len(done),
            "p_ever": len(done) / len(sel),
            "p_1h": win(60), "p_4h": win(240), "p_24h": win(1440), "p_72h": win(4320),
            "p_not_double": more,
            "from_x_median": float(np.median(t_from_x)) if len(done) else None,
            "from_x_mean": float(t_from_x.mean()) if len(done) else None,
            "total_median": float(np.median(t_total)) if len(done) else None,
            "total_mean": float(t_total.mean()) if len(done) else None,
            "fade_win": float((pnl > 0).mean()) if len(done) else None,
            "fade_mean": float(pnl.mean()) if len(done) else None,
            "fade_median": float(np.median(pnl)) if len(done) else None,
            "mae_median": float(np.median(mae)), "mae_p90": float(np.percentile(mae, 90)),
            "cloud_share_median": float(np.median(share)) if len(share) else None,
        })
    return rows

DEV_BINS = [0, 0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 100]
MIN_BINS = [0, 5, 15, 30, 60, 120, 240, 480, 1440, 4320, 10**9]

def hist(vals, bins):
    c, _ = np.histogram(vals, bins=bins)
    return c.tolist()

res = {"period": [str(ts[start]), str(ts[-1])], "ema_len": EMA_LEN,
       "dev_bins": DEV_BINS, "min_bins": MIN_BINS, "sides": {}}
for side in ("up", "down", "all"):
    evs = [e for e in events if side == "all" or e["side"] == side]
    done = [e for e in evs if e["ret"] is not None]
    # 이격도 × 복귀시간 2차원 표 (복귀한 것만)
    grid = np.zeros((len(DEV_BINS) - 1, len(MIN_BINS) - 1), int)
    for e in done:
        a = np.searchsorted(DEV_BINS, e["maxdev"], side="right") - 1
        b = np.searchsorted(MIN_BINS, e["minutes"], side="right") - 1
        grid[min(a, len(DEV_BINS) - 2), min(b, len(MIN_BINS) - 2)] += 1
    # 이격도 구간별 복귀시간 중앙값
    by_dev = []
    for k in range(len(DEV_BINS) - 1):
        sel = [e for e in evs if DEV_BINS[k] <= e["maxdev"] < DEV_BINS[k + 1]]
        d2 = [e["minutes"] for e in sel if e["ret"] is not None]
        by_dev.append({"n": len(sel), "returned": len(d2),
                       "median": float(np.median(d2)) if d2 else None,
                       "mean": float(np.mean(d2)) if d2 else None})
    res["sides"][side] = {
        "summary": summary(evs), "conditional": conditional(evs),
        "dev_hist": hist([e["maxdev"] for e in evs], DEV_BINS),
        "min_hist": hist([e["minutes"] for e in done], MIN_BINS),
        "grid": grid.tolist(), "by_dev": by_dev,
        "open": [{"start": str(ts[e["start"]]), "maxdev": e["maxdev"]} for e in evs if e["ret"] is None],
    }
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
for side in ("up", "down"):
    s = res["sides"][side]["summary"]
    print(side, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
    for r in res["sides"][side]["conditional"]:
        print("  ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
