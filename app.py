import streamlit as st
import pandas as pd
import numpy as np
import pytz
from datetime import datetime
import csv

st.set_page_config(page_title="Option Chain Dashboard (CSV)", layout="wide")
st.title("Option Chain Dashboard (Upload CSV)")

def format_inr(value: float) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "-"
    v = float(value)
    if v >= 1e7:
        return f"{v/1e7:.2f} Cr"
    elif v >= 1e5:
        return f"{v/1e5:.2f} Lakh"
    else:
        return f"{v:.0f}"

def _parse_num(x):
    if x in (None, "", "-", "–"):
        return np.nan
    try:
        return float(str(x).replace(",", ""))
    except Exception:
        return np.nan

def load_option_chain_csv(uploaded_file):
    rows = list(csv.reader(uploaded_file.read().decode("utf-8", errors="replace").splitlines()))
    if len(rows) < 3:
        raise ValueError("CSV looks too short to be an NSE option-chain export.")
    header = rows[1]
    data = [r for r in rows[2:] if len(r) == len(header)]
    df = pd.DataFrame(data, columns=header)

    newcols = []
    for i, name in enumerate(df.columns):
        if i == 0:
            newcols.append("junk")
        elif 1 <= i <= 10:
            newcols.append("call_" + name.lower().replace(" ", "_"))
        elif i == 11:
            newcols.append("strike")
        elif 12 <= i <= 21:
            newcols.append("put_" + name.lower().replace(" ", "_"))
        else:
            newcols.append("extra")
    df.columns = newcols

    for c in df.columns:
        if c in ("junk", "extra"):
            continue
        df[c] = df[c].apply(_parse_num)
    return df

def compute_max_pain(df):
    strikes = sorted(df["strike"].dropna().unique().tolist())
    if not strikes:
        return None
    call_oi = df.set_index("strike")["call_oi"].fillna(0).to_dict()
    put_oi  = df.set_index("strike")["put_oi"].fillna(0).to_dict()
    best, best_pay = None, None
    for s in strikes:
        pay = 0.0
        for k in strikes:
            if s > k:
                pay += call_oi.get(k, 0.0) * (s - k)
            if k > s:
                pay += put_oi.get(k, 0.0) * (k - s)
        if best_pay is None or pay < best_pay:
            best, best_pay = s, pay
    return best

def compute_iv_skew(df):
    strikes = sorted(df["strike"].dropna().unique().tolist())
    if not strikes:
        return None
    temp = df.copy()
    temp["total_oi"] = temp["call_oi"].fillna(0) + temp["put_oi"].fillna(0)
    center = temp.loc[temp["total_oi"].idxmax(), "strike"]
    window = 2
    call_strikes = [s for s in strikes if s >= center][: window + 1]
    put_strikes  = [s for s in strikes if s <= center][-window - 1 :]
    call_ivs = [temp.loc[temp["strike"] == s, "call_iv"].mean() for s in call_strikes]
    put_ivs  = [temp.loc[temp["strike"] == s, "put_iv"].mean() for s in put_strikes]
    call_ivs = [x for x in call_ivs if pd.notna(x)]
    put_ivs  = [x for x in put_ivs if pd.notna(x)]
    if not call_ivs or not put_ivs:
        return None
    return float(np.mean(put_ivs) - np.mean(call_ivs))

def compute_metrics_from_df(df):
    df = df.copy()
    for c in ("junk", "extra"):
        if c in df.columns:
            df.drop(columns=c, inplace=True, errors="ignore")

    call_iv_sum = df["call_iv"].fillna(0).sum()
    put_iv_sum  = df["put_iv"].fillna(0).sum()
    min_call_q = float(df["call_bid_qty"].replace(0, np.nan).min(skipna=True) or 1)
    min_put_q  = float(df["put_bid_qty"].replace(0, np.nan).min(skipna=True) or 1)

    call_value_sum = (df["call_oi"].fillna(0) * min_call_q * df["call_ltp"].fillna(0)).sum()
    put_value_sum  = (df["put_oi"].fillna(0) * min_put_q  * df["put_ltp"].fillna(0)).sum()

    tot_call_oi = df["call_oi"].fillna(0).sum()
    tot_put_oi  = df["put_oi"].fillna(0).sum()
    pcr = float(tot_put_oi / tot_call_oi) if tot_call_oi > 0 else None

    df["call_value"] = df["call_oi"].fillna(0) * min_call_q * df["call_ltp"].fillna(0)
    df["put_value"]  = df["put_oi"].fillna(0)  * min_put_q  * df["put_ltp"].fillna(0)

    top_calls = df[["strike", "call_iv", "call_oi", "call_ltp", "call_value"]].sort_values(
        "call_value", ascending=False
    ).head(2).to_dict("records")
    top_puts  = df[["strike", "put_iv", "put_oi", "put_ltp", "put_value"]].sort_values(
        "put_value", ascending=False
    ).head(2).to_dict("records")

    max_pain = compute_max_pain(df)
    iv_skew  = compute_iv_skew(df)

    return {
        "call_iv_sum": float(call_iv_sum),
        "put_iv_sum": float(put_iv_sum),
        "call_value_sum": float(call_value_sum),
        "put_value_sum": float(put_value_sum),
        "total_call_oi": float(tot_call_oi),
        "total_put_oi": float(tot_put_oi),
        "pcr": pcr,
        "iv_skew": iv_skew,
        "max_pain": float(max_pain) if max_pain is not None else None,
        "top_calls": top_calls,
        "top_puts": top_puts,
    }

uploaded = st.sidebar.file_uploader("Upload NSE Option-Chain CSV", type=["csv"])
if st.sidebar.button("Clear History"):
    st.session_state["history"] = []

if not uploaded:
    st.info("Upload an option-chain CSV to view the dashboard.")
    st.stop()

df = load_option_chain_csv(uploaded)
m = compute_metrics_from_df(df)

st.subheader("📊 Metrics")
c0, c1, c2 = st.columns(3)
temp = df.copy()
temp["total_oi"] = temp["call_oi"].fillna(0) + temp["put_oi"].fillna(0)
proxy_spot = float(temp.loc[temp["total_oi"].idxmax(), "strike"]) if not temp.empty else None
c0.metric("Center Strike (by OI)", f"{proxy_spot:.0f}" if proxy_spot else "-")
c1.metric("Call IV Sum", f"{m['call_iv_sum']:.2f}")
c1.metric("Call Value", format_inr(m["call_value_sum"]))
c2.metric("Put IV Sum", f"{m['put_iv_sum']:.2f}")
c2.metric("Put Value", format_inr(m["put_value_sum"]))

st.subheader("Derived Metrics")
d1, d2, d3, d4 = st.columns(4)
d1.metric("PCR", f"{m['pcr']:.2f}" if m["pcr"] else "-")
d2.metric("Max Pain", f"{m['max_pain']:.0f}" if m["max_pain"] else "-")
d3.metric("IV Skew", f"{m['iv_skew']:.2f}" if m["iv_skew"] is not None else "-")
d4.metric("Total OI", f"C:{int(m['total_call_oi']):,} / P:{int(m['total_put_oi']):,}")

st.subheader("Top Strikes (by Value Proxy)")
c1, c2 = st.columns(2)
with c1:
    st.write("**Top Calls**")
    for r in m["top_calls"]:
        st.write(f"{int(r['strike'])}: {format_inr(r['call_value'])}")
with c2:
    st.write("**Top Puts**")
    for r in m["top_puts"]:
        st.write(f"{int(r['strike'])}: {format_inr(r['put_value'])}")

if "history" not in st.session_state:
    st.session_state["history"] = []
ts = datetime.now(pytz.timezone("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M:%S")
st.session_state["history"].append({
    "Time": ts,
    "Center Strike": proxy_spot,
    "Call IV Sum": m["call_iv_sum"],
    "Put IV Sum": m["put_iv_sum"],
    "Call Value": m["call_value_sum"],
    "Put Value": m["put_value_sum"],
    "PCR": m["pcr"],
    "Max Pain": m["max_pain"],
    "IV Skew": m["iv_skew"],
    "Total Call OI": m["total_call_oi"],
    "Total Put OI": m["total_put_oi"],
})

st.subheader("📜 Snapshot (this session)")
hdf = pd.DataFrame(st.session_state["history"])
st.dataframe(hdf, use_container_width=True)
st.download_button("Download CSV", hdf.to_csv(index=False).encode(), "history.csv")
