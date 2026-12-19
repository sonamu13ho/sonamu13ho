import glob, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib import font_manager as fm
for f in glob.glob("/usr/share/fonts/truetype/nanum/*.ttf"): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family":"NanumGothic","axes.unicode_minus":False})
RAW="/tmp/claude-0/s/777926776002/scratchpad/raw"; OUT="/home/user/sonamu13ho/btc_christmas"
UP,DN,TXT,SUB,GRID="#ec4647","#257de0","#191919","#666666","#e6e6e6"
def load(iv):
    fr=[]
    for f in sorted(glob.glob(f"{RAW}/BTCUSDT-{iv}-*.csv")):
        d=pd.read_csv(f,header=None).iloc[:,:6]; d.columns=["t","o","h","l","c","v"]
        d["t"]=pd.to_datetime(np.where(d.t>1e14,d.t//1000,d.t),unit="ms"); fr.append(d)
    return pd.concat(fr).drop_duplicates("t").set_index("t").sort_index()
D,H=load("1d"),load("1h")
YEARS=[2021,2022,2023,2024,2025]
def win(df,y): return df[(df.index>=f"{y}-12-15")&(df.index<f"{y+1}-01-05")]

def candles(ax,d,width,title,xmas):
    off=pd.Timedelta(hours=12) if width>0.1 else pd.Timedelta(minutes=30)
    for t,r in d.iterrows():
        t=t+off
        col=UP if r.c>=r.o else DN
        ax.vlines(t,r.l,r.h,color=col,lw=0.8 if width<0.1 else 1.2)
        ax.bar(t,max(abs(r.c-r.o),r.o*0.0003),width,bottom=min(r.o,r.c),color=col,edgecolor=col,lw=0)
    ax.axvspan(pd.Timestamp(xmas),pd.Timestamp(xmas)+pd.Timedelta(days=1),color="#f2f2f2",zorder=0)
    ax.text(pd.Timestamp(xmas)+pd.Timedelta(hours=12),1.0,"12/25",transform=ax.get_xaxis_transform(),ha="center",va="bottom",fontsize=9,color=SUB)
    ax.set_title(title,loc="left",fontsize=12,color=TXT,pad=14)
    ax.grid(axis="y",color=GRID,lw=0.6); ax.set_axisbelow(True)
    for s in ["top","right"]: ax.spines[s].set_visible(False)
    for s in ["left","bottom"]: ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=SUB,labelsize=8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,_: f"${v:,.0f}"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))

rows=[]
for kind,df,w in [("일봉",D,0.6),("1시간봉",H,0.03)]:
    fig,axs=plt.subplots(5,1,figsize=(13,20))
    for ax,y in zip(axs,YEARS):
        d=win(df,y); chg=(d.c.iloc[-1]/d.o.iloc[0]-1)*100
        candles(ax,d,w,f"{y}/12/15 – {y+1}/01/04  ·  구간 {chg:+.1f}%",f"{y}-12-25")
    fig.suptitle(f"비트코인(BTC/USDT) 크리스마스 전후 {kind} · 2021–2025",fontsize=16,color=TXT,x=0.01,ha="left",y=0.997,va="top")
    fig.text(0.01,0.978,"상승 빨강 · 하락 파랑 · 회색 음영 = 12월 25일 · 시간 기준 UTC (KST = UTC+9) · 데이터: Binance",fontsize=9,color=SUB)
    fig.tight_layout(rect=[0,0,1,0.972]); fn="daily" if kind=="일봉" else "hourly"
    fig.savefig(f"{OUT}/btc_xmas_{fn}.png",dpi=130); plt.close(fig)
    # per-year single files
    for y in YEARS:
        fig,ax=plt.subplots(figsize=(12,4.5)); d=win(df,y)
        candles(ax,d,w,f"BTC {kind} {y}/12/15 – {y+1}/01/04",f"{y}-12-25"); fig.tight_layout()
        fig.savefig(f"{OUT}/btc_xmas_{fn}_{y}.png",dpi=130); plt.close(fig)

# stats
for y in YEARS:
    d=win(D,y); h=win(H,y)
    pre=d[d.index<f"{y}-12-25"]; x=d.loc[f"{y}-12-25"]; post=d[d.index>f"{y}-12-25"]
    hr=np.log(h.c).diff()
    hp=hr[hr.index<f"{y}-12-25"]; hq=hr[hr.index>=f"{y}-12-26"]
    rows.append(dict(year=y,start=d.o.iloc[0],xmas_open=x.o,xmas_close=x.c,end=d.c.iloc[-1],
      pre_pct=(pre.c.iloc[-1]/pre.o.iloc[0]-1)*100, xmas_pct=(x.c/x.o-1)*100,
      post_pct=(post.c.iloc[-1]/post.o.iloc[0]-1)*100, total_pct=(d.c.iloc[-1]/d.o.iloc[0]-1)*100,
      xmas_range_pct=(x.h/x.l-1)*100, pre_range_pct=((pre.h/pre.l-1)*100).mean(), post_range_pct=((post.h/post.l-1)*100).mean(),
      pre_vol_h=hp.std()*100, post_vol_h=hq.std()*100,
      pre_volume=pre.v.mean(), xmas_volume=x.v, post_volume=post.v.mean(),
      low=d.l.min(), low_day=d.l.idxmin().strftime("%m/%d"), high=d.h.max(), high_day=d.h.idxmax().strftime("%m/%d"),
      d24_26=(d.loc[f"{y}-12-26"].c/d.loc[f"{y}-12-24"].o-1)*100,
      up_days_pre=int((pre.c>pre.o).sum()), up_days_post=int((post.c>post.o).sum())))
S=pd.DataFrame(rows).set_index("year"); pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
print(S.round(2).T); S.round(3).to_csv(f"{OUT}/stats.csv")
print(S[["pre_pct","xmas_pct","post_pct","total_pct","xmas_range_pct","pre_range_pct","post_range_pct","pre_vol_h","post_vol_h"]].mean().round(2))
# hour-of-day on Dec 24-26 volume share
for y in YEARS:
    h=win(H,y); print(y, "12/25 hourly volume vs window hourly avg:", round(h.loc[f"{y}-12-25"].v.mean()/h.v.mean(),2))
