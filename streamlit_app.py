import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

st.set_page_config(page_title="BEI Stock Pattern Scanner", page_icon="📈", layout="wide")

PATTERNS = [
    "Double Bottom", "Inverse Head and Shoulders", "Falling Wedge",
    "Bullish Rectangle", "Bullish Pennant", "Ascending Triangle",
    "Symmetrical Triangle"
]
REQUIRED = ["date", "ticker", "open", "high", "low", "close", "volume"]

st.title("📈 Daily Stock Pattern Scanner BEI")
st.caption("MVP 1.0 · Import CSV manual · Daily & Weekly · Experimental pattern detection")

with st.sidebar:
    st.header("Pengaturan")
    timeframe = st.radio("Timeframe chart", ["Daily", "Weekly"], horizontal=True)
    lookback = st.selectbox("Tampilan chart", ["4 minggu", "8 minggu", "12 minggu", "6 bulan", "1 tahun"], index=2)
    min_score = st.slider("Skor minimum untuk hasil scanner", 0, 100, 50, 5)
    st.divider()
    st.caption("Format standar: date,ticker,open,high,low,close,volume. Kolom value, frequency, adj_close opsional.")

uploaded = st.file_uploader("Upload satu file CSV berisi seluruh saham BEI", type=["csv"])

def normalize_columns(df):
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    aliases = {
        "symbol":"ticker", "code":"ticker", "stock":"ticker", "kode_saham":"ticker",
        "tanggal":"date", "trading_date":"date",
        "open_price":"open", "high_price":"high", "low_price":"low",
        "close_price":"close", "last":"close", "adj_close_price":"adj_close",
        "vol":"volume", "qty":"volume", "nilai":"value"
    }
    df = df.rename(columns={c: aliases[c] for c in df.columns if c in aliases})
    return df

def load_and_validate(file):
    raw = pd.read_csv(file)
    df = normalize_columns(raw)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Kolom wajib tidak ditemukan: " + ", ".join(missing))
    df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=False)
    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
    for c in ["open","high","low","close","volume","value","frequency","adj_close"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["date","ticker","open","high","low","close","volume"])
    df = df[df["ticker"].str.match(r"^[A-Z0-9.-]+$", na=False)]
    df = df[(df[["open","high","low","close"]] > 0).all(axis=1) & (df["volume"] >= 0)]
    df = df[(df["high"] >= df[["open","close","low"]].max(axis=1)) &
            (df["low"] <= df[["open","close","high"]].min(axis=1))]
    before = len(df)
    df = df.sort_values(["ticker","date"]).drop_duplicates(["ticker","date"], keep="last")
    return df, before - len(df), raw.shape[0]

def add_indicators(g):
    g = g.sort_values("date").copy()
    g["ma20"] = g["close"].rolling(20, min_periods=5).mean()
    g["ma50"] = g["close"].rolling(50, min_periods=10).mean()
    g["ma200"] = g["close"].rolling(200, min_periods=30).mean()
    g["vol_ma20"] = g["volume"].rolling(20, min_periods=5).mean()
    return g

def pivots(arr, order=3, highs=True):
    out = []
    a = np.asarray(arr, dtype=float)
    for i in range(order, len(a)-order):
        w = a[i-order:i+order+1]
        if highs and a[i] == np.max(w) and np.sum(w == a[i]) == 1:
            out.append(i)
        if not highs and a[i] == np.min(w) and np.sum(w == a[i]) == 1:
            out.append(i)
    return out

def detect_patterns(g):
    """Heuristic screening, not a certified chart-pattern classifier."""
    g = g.dropna(subset=["close"]).tail(100).reset_index(drop=True)
    if len(g) < 25:
        return []
    close = g.close.to_numpy(float)
    high = g.high.to_numpy(float)
    low = g.low.to_numpy(float)
    vol = g.volume.to_numpy(float)
    hi = pivots(high, 3, True)
    lo = pivots(low, 3, False)
    results = []
    def add(name, score, confirmed, reason):
        if score >= 35:
            results.append({"Pattern":name, "Score":int(min(score,100)),
                            "Confirmation":"Breakout" if confirmed else "Belum breakout",
                            "Reason":reason})
    # Common measures
    last = close[-1]
    vratio = (vol[-1] / np.mean(vol[-21:-1])) if np.mean(vol[-21:-1]) > 0 else 1
    # Double bottom: similar troughs with intervening peak
    if len(lo) >= 2:
        a,b = lo[-2],lo[-1]
        if b-a >= 5:
            similarity = abs(low[a]-low[b]) / max((low[a]+low[b])/2, 1e-9)
            between = high[a:b+1].max()
            confirmed = last > between * 1.005
            if similarity <= .04:
                score = 55 + (15 if similarity < .02 else 0) + (15 if confirmed else 0) + (10 if vratio > 1.3 else 0)
                add("Double Bottom",score,confirmed,"Dua lembah relatif sejajar; neckline diuji.")
    # Inverse H&S: three lows with middle lowest and shoulders similar
    if len(lo) >= 3:
        a,b,c = lo[-3:]
        sh_sim = abs(low[a]-low[c]) / max((low[a]+low[c])/2,1e-9)
        if a < b < c and low[b] < low[a] and low[b] < low[c] and sh_sim < .06:
            neckline = max(high[a:b+1].max(), high[b:c+1].max())
            confirmed = last > neckline * 1.005
            score = 60 + (15 if sh_sim < .03 else 0) + (15 if confirmed else 0) + (5 if vratio > 1.3 else 0)
            add("Inverse Head and Shoulders",score,confirmed,"Tiga lembah; kepala lebih rendah dari bahu.")
    # Linear regression slopes over last 30 bars
    n = min(30,len(g)); x = np.arange(n)
    hs = np.polyfit(x, high[-n:], 1)[0]; ls = np.polyfit(x, low[-n:], 1)[0]
    # Wedge: both boundaries falling, upper falls faster, converging
    if hs < 0 and ls < 0 and hs < ls:
        confirmed = last > np.max(high[-10:-1])
        score = 55 + (15 if abs(hs) > abs(ls)*1.15 else 0) + (15 if confirmed else 0)
        add("Falling Wedge",score,confirmed,"Batas atas dan bawah menurun dan menyempit.")
    # Rectangle: stable range after rising prior move
    recent_hi, recent_lo = np.max(high[-20:]), np.min(low[-20:])
    range_pct = (recent_hi-recent_lo)/max((recent_hi+recent_lo)/2,1e-9)
    prior_up = close[-20] > close[-40] if len(close)>=40 else False
    if range_pct < .12 and prior_up:
        confirmed = last > recent_hi * .998
        score = 50 + (15 if range_pct < .07 else 0) + (15 if confirmed else 0) + (10 if vratio > 1.3 else 0)
        add("Bullish Rectangle",score,confirmed,"Konsolidasi dalam rentang setelah kenaikan.")
    # Pennant approximation: strong pole then contracting short range
    if len(g) >= 35:
        pole = close[-15] / max(close[-30],1e-9) - 1
        early_rng = (high[-10:-5].max()-low[-10:-5].min())/max(close[-10:-5].mean(),1e-9)
        late_rng = (high[-5:].max()-low[-5:].min())/max(close[-5:].mean(),1e-9)
        if pole > .10 and late_rng < early_rng:
            confirmed = last > np.max(high[-6:-1])
            score = 55 + (15 if pole > .18 else 0) + (15 if confirmed else 0)
            add("Bullish Pennant",score,confirmed,"Kenaikan impulsif diikuti konsolidasi menyempit.")
    # Ascending triangle: flat highs, rising lows
    if len(hi)>=2 and len(lo)>=2:
        h1,h2=hi[-2:]
        l1,l2=lo[-2:]
        flat = abs(high[h1]-high[h2])/max((high[h1]+high[h2])/2,1e-9) < .025
        rising = low[l2] > low[l1]
        if flat and rising:
            resistance=max(high[h1],high[h2])
            confirmed=last>resistance*1.005
            score=60+(15 if confirmed else 0)+(10 if vratio>1.3 else 0)
            add("Ascending Triangle",score,confirmed,"Resistance relatif datar; higher lows.")
    # Symmetrical triangle: falling highs and rising lows
    if len(hi)>=2 and len(lo)>=2:
        h1,h2=hi[-2:]; l1,l2=lo[-2:]
        if high[h2] < high[h1] and low[l2] > low[l1]:
            upper_slope=(high[h2]-high[h1])/(h2-h1)
            lower_slope=(low[l2]-low[l1])/(l2-l1)
            if upper_slope < 0 < lower_slope:
                resistance=np.polyfit([h1,h2],[high[h1],high[h2]],1)[0]*(len(g)-1)+np.polyfit([h1,h2],[high[h1],high[h2]],1)[1]
                confirmed=last>resistance
                score=50+(15 if confirmed else 0)+(10 if vratio>1.3 else 0)
                add("Symmetrical Triangle",score,confirmed,"Lower highs dan higher lows; arah bullish belum pasti sebelum breakout.")
    return results

def weekly_ohlcv(g):
    z = g.set_index("date").sort_index()
    agg = {"open":"first","high":"max","low":"min","close":"last","volume":"sum"}
    for c in ["value","frequency"]:
        if c in z.columns: agg[c]="sum"
    return z.resample("W-FRI").agg(agg).dropna(subset=["open","high","low","close"]).reset_index()

if not uploaded:
    st.info("Mulai dengan mengunggah satu CSV berisi banyak ticker. Template dan panduan tersedia di file paket aplikasi.")
    st.subheader("Format kolom wajib")
    st.code("date,ticker,open,high,low,close,volume", language="text")
    st.markdown("Kolom opsional: `value`, `frequency`, `adj_close`.")
    st.stop()

try:
    df, duplicates, raw_count = load_and_validate(uploaded)
except Exception as e:
    st.error(f"Gagal membaca CSV: {e}")
    st.stop()

if df.empty:
    st.error("Tidak ada baris valid setelah pemeriksaan. Periksa format tanggal dan angka.")
    st.stop()

st.success(f"Import berhasil: {len(df):,} baris valid · {df.ticker.nunique():,} ticker · {duplicates:,} duplikat dihapus · {raw_count-len(df)-duplicates:,} baris tidak valid/terbuang.")
date_min, date_max = df.date.min().date(), df.date.max().date()
c1,c2,c3,c4 = st.columns(4)
c1.metric("Jumlah ticker", f"{df.ticker.nunique():,}")
c2.metric("Baris valid", f"{len(df):,}")
c3.metric("Tanggal awal", str(date_min))
c4.metric("Tanggal akhir", str(date_max))

df = df.groupby("ticker", group_keys=False).apply(add_indicators).reset_index(drop=True)
tickers = sorted(df.ticker.unique())
tab_scan, tab_chart, tab_data = st.tabs(["🔎 Pattern Scanner","📊 Chart Explorer","🧹 Data Quality"])

with tab_scan:
    st.subheader("Hasil pemindaian")
    rows=[]
    progress=st.progress(0)
    for i,t in enumerate(tickers):
        g=df[df.ticker==t].sort_values("date")
        found=detect_patterns(g)
        last=g.iloc[-1]
        for p in found:
            # Simple status: breakout + score threshold; SELL means invalidated/weak trend, not bearish pattern
            if p["Confirmation"]=="Breakout" and p["Score"]>=min_score:
                status="BUY candidate"
            elif p["Score"]>=min_score:
                status="WATCH"
            else:
                status="REJECT"
            rows.append({"Ticker":t,"Pattern":p["Pattern"],"Score":p["Score"],
                         "Confirmation":p["Confirmation"],"Signal":status,
                         "Close":last.close,"Date":last.date.date(),"Volume":last.volume,
                         "Reason":p["Reason"]})
        progress.progress((i+1)/len(tickers))
    progress.empty()
    results=pd.DataFrame(rows)
    if results.empty:
        st.warning("Belum ada pola yang memenuhi ambang deteksi pada data ini. Coba turunkan skor minimum atau periksa cakupan histori.")
    else:
        results=results[results.Score>=min_score].sort_values(["Score","Ticker"],ascending=[False,True])
        st.caption("BUY candidate adalah kandidat breakout algoritmik, bukan rekomendasi investasi. Verifikasi chart, likuiditas, corporate action, dan risiko.")
        st.dataframe(results, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download hasil scanner CSV", results.to_csv(index=False).encode("utf-8"), "bei_pattern_scan_results.csv", "text/csv")
    st.caption("Algoritma heuristik awal. Hasil dapat mengandung false positive/negative dan belum tervalidasi melalui backtesting.")

with tab_chart:
    st.subheader("Chart Explorer")
    selected=st.selectbox("Pilih ticker",tickers)
    g=df[df.ticker==selected].sort_values("date").copy()
    if timeframe=="Weekly":
        g=weekly_ohlcv(g)
        g=add_indicators(g)
    periods={"4 minggu":20,"8 minggu":40,"12 minggu":60,"6 bulan":130,"1 tahun":260}
    g=g.tail(periods[lookback])
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=.04,row_heights=[.72,.28])
    fig.add_trace(go.Candlestick(x=g.date,open=g.open,high=g.high,low=g.low,close=g.close,name="OHLC"),row=1,col=1)
    for col,name in [("ma20","MA20"),("ma50","MA50"),("ma200","MA200")]:
        if col in g and g[col].notna().any():
            fig.add_trace(go.Scatter(x=g.date,y=g[col],name=name,mode="lines"),row=1,col=1)
    fig.add_trace(go.Bar(x=g.date,y=g.volume,name="Volume"),row=2,col=1)
    fig.update_layout(height=680,xaxis_rangeslider_visible=False,legend_orientation="h",margin=dict(l=10,r=10,t=30,b=10))
    st.plotly_chart(fig,use_container_width=True)
    last=g.iloc[-1]
    st.write(f"**{selected}** · Close terakhir: {last.close:,.2f} · Tanggal: {last.date.date()}")
    patterns=detect_patterns(df[df.ticker==selected])
    if patterns:
        st.dataframe(pd.DataFrame(patterns),use_container_width=True,hide_index=True)
    else:
        st.info("Belum ada pola yang terdeteksi pada ticker ini.")

with tab_data:
    st.subheader("Data Quality")
    q1,q2,q3=st.columns(3)
    q1.metric("Ticker unik",df.ticker.nunique())
    q2.metric("Tanggal unik",df.date.nunique())
    q3.metric("Duplikat dihapus",duplicates)
    coverage=df.groupby("ticker").agg(first_date=("date","min"),last_date=("date","max"),rows=("date","count")).reset_index()
    st.dataframe(coverage,use_container_width=True,hide_index=True)
    st.download_button("⬇️ Download data bersih CSV",df.to_csv(index=False).encode("utf-8"),"bei_ohlcv_clean.csv","text/csv")
    st.caption("Catatan: kelengkapan universe ALL bergantung pada file sumber. Aplikasi tidak dapat mengetahui ticker BEI yang tidak disertakan dalam CSV.")
