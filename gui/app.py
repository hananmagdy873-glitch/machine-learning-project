"""Motion Decoder GUI. Run from this folder: streamlit run app.py."""
import base64
import sys
from pathlib import Path

# Keep project modules importable after moving the GUI into its own folder.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import base64

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import pipeline as P

st.set_page_config(page_title="Motion Decoder", page_icon="🟣", layout="wide")

INK, VIOLET, LILAC, ORCHID, DIM = "#EDE7FA", "#9D5CFF", "#C9A7FF", "#E45CFF", "#8D7FAE"

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Unbounded:wght@400;700;900&family=Space+Grotesk:wght@400;600&display=swap');
.stApp{background:radial-gradient(900px 500px at 85% -10%,#3b116955,transparent 70%),
  radial-gradient(700px 500px at -10% 60%,#5b17a533,transparent 70%),#07040D}
html,body,.stApp p,.stApp label,.stApp button{font-family:'Space Grotesk',sans-serif}
.block-container{padding-top:2.2rem;max-width:1200px}
header[data-testid="stHeader"]{background:transparent}
.hero h1{font-family:'Unbounded',sans-serif;font-weight:900;font-size:clamp(2rem,5vw,3.8rem);line-height:1;margin:0;padding:0;
  background:linear-gradient(90deg,#fff 10%,#C9A7FF 45%,#9D5CFF 70%,#E45CFF);-webkit-background-clip:text;color:transparent}
.hero p{color:#8D7FAE;margin:.6rem 0 1.2rem}
.verdict{border:1px solid #9D5CFF66;border-radius:22px;padding:22px 26px;
  background:linear-gradient(135deg,#1b0f33,#0c0718);box-shadow:0 0 40px #9D5CFF2e}
.verdict small{color:#8D7FAE}
.verdict .act{font-family:'Unbounded',sans-serif;font-weight:700;font-size:clamp(1.6rem,3.4vw,2.6rem);color:#fff;
  text-shadow:0 0 24px #9D5CFF;text-transform:capitalize;line-height:1.2;margin:4px 0 8px}
.bar{display:grid;grid-template-columns:130px 1fr 44px;gap:10px;align-items:center;margin:5px 0;font-size:.85rem}
.bar i{display:block;height:8px;border-radius:8px;background:linear-gradient(90deg,#6D28D9,#E45CFF)}
.bar span.t{background:#ffffff0f;border-radius:8px}
[role="tablist"]{gap:8px}
[role="tab"]{border:1px solid #9D5CFF44;border-radius:999px!important;padding:4px 18px!important}
[role="tab"][aria-selected="true"]{background:#9D5CFF33;border-color:#9D5CFF}
[role="tab"] p{color:#EDE7FA}
[data-testid="stAlertContainer"]{background:#9D5CFF1f;color:#EDE7FA}
[data-testid="stAlertContainer"] p{color:#EDE7FA}
[role="tablist"]~div[data-baseweb="tab-highlight"],[data-testid="stTabs"] [data-baseweb="tab-highlight"],.react-aria-SelectionIndicator{display:none}
@media (prefers-reduced-motion:reduce){svg *{animation:none!important}}
</style>""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>MOTION<br>DECODER</h1><p>Three body sensors and a heart-rate monitor. '
            'Two seconds of signal. K-Means guesses what you were doing.</p></div>', unsafe_allow_html=True)


def name(a):
    return P.NAMES.get(int(a), f"activity {a}")


@st.cache_data
def demo():
    return pd.read_csv(P.HERE / "demo_windows.csv")


def body_svg(feats):
    """Signature visual: each sensor glows and beats according to its own movement."""
    hr = float(np.clip(feats["heart_rate_mean"], 40, 220))
    level = {}
    for s in P.SENSORS:
        col = f"{s}_acc_mag_std"
        col = col if col in feats.index else f"{s}_acc16_x_std"
        level[s] = float(np.clip(feats[col] / P.PREP["upper"][col], 0, 1))
    pos = {"hand": (64, 182), "chest": (130, 112), "ankle": (164, 318)}
    nodes = ""
    for s, (x, y) in pos.items():
        v = level[s]
        r, dur = 9 + 24 * v ** .6, 2.4 - 1.9 * v ** .5
        nodes += (f'<circle cx="{x}" cy="{y}" r="{r:.0f}" fill="#9D5CFF" opacity=".28">'
                  f'<animate attributeName="r" values="{r*.6:.0f};{r*1.25:.0f};{r*.6:.0f}" dur="{dur:.2f}s" repeatCount="indefinite"/></circle>'
                  f'<circle cx="{x}" cy="{y}" r="6" fill="#E45CFF"/>'
                  f'<text x="{x + (-16 if s == "hand" else 20)}" y="{y - 14}" fill="#C9A7FF" font-size="12" '
                  f'text-anchor="{"end" if s == "hand" else "start"}">{"wrist" if s == "hand" else s} {v:.0%}</text>')
    beat = "M0 30 H30 l6 -6 6 6 H56 l5 8 7 -34 8 42 6 -16 H118 q10 -14 20 0 H160 "
    wave = beat + " ".join(f"M{k*160} 30 H{k*160+30} l6 -6 6 6 h14 l5 8 7 -34 8 42 6 -16 h30 q10 -14 20 0 h22" for k in (1, 2))
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="-20 0 290 420" font-family="sans-serif">
<g fill="none" stroke="#6D4BA8" stroke-width="9" stroke-linecap="round" stroke-linejoin="round" opacity=".75">
<circle cx="130" cy="42" r="23"/><path d="M130 70 V196 M130 88 L94 132 L64 182 M130 88 L170 128 L190 180
M130 196 L104 262 L94 340 M130 196 L164 256 L164 318 L172 344"/></g>{nodes}
<svg x="25" y="362" width="220" height="56" viewBox="0 0 160 60" overflow="hidden">
<g><path d="{wave}" fill="none" stroke="#E45CFF" stroke-width="2.5"/>
<animateTransform attributeName="transform" type="translate" from="0 0" to="-160 0" dur="{60/hr*2:.2f}s" repeatCount="indefinite"/></g></svg>
</svg>"""
    data = base64.b64encode(svg.encode()).decode()
    return (f'<div style="text-align:center"><img style="height:420px;max-width:100%" src="data:image/svg+xml;base64,{data}" '
            f'alt="Sensor movement on wrist, chest and ankle"><div style="font-family:Unbounded,sans-serif;font-size:1.6rem">{hr:.0f} '
            f'<span style="color:#8D7FAE;font-size:.8rem">bpm</span></div></div>')


def style(fig, height):
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=INK, family="Space Grotesk"), showlegend=False)
    return fig


def cluster_map(z, cluster):
    m = P.INFO["map"]
    color = ["rgba(228,92,255,.55)" if c == cluster else "rgba(141,127,174,.22)" for c in m["c"]]
    fig = go.Figure(go.Scattergl(x=m["x"], y=m["y"], mode="markers", marker=dict(size=4, color=color), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[z[0]], y=[z[1]], mode="markers", name="your window",
                             marker=dict(size=19, symbol="star", color="#fff", line=dict(color=VIOLET, width=3))))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style(fig, 300)


def show_result(z, feats, key, truth=None):
    clusters, acts, dist = P.predict(z)
    c, a = int(clusters[0]), int(acts[0])
    mix = {int(k): v for k, v in P.INFO["composition"][str(c)].items()}
    total = sum(mix.values())
    top = sorted(mix.items(), key=lambda kv: -kv[1])[:4]
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown(body_svg(feats), unsafe_allow_html=True)
    with right:
        bars = "".join(f'<div class="bar"><span>{name(k)}</span><span class="t"><i style="width:{v/total:.0%}"></i></span>'
                       f'<span>{v/total:.0%}</span></div>' for k, v in top)
        note = ""
        if truth is not None:
            note = (f"<div>✓ Correct. It really was <b>{name(truth)}</b>.</div>" if int(truth) == a
                    else f"<div>✕ Missed. It was really <b>{name(truth)}</b>.</div>")
        st.markdown(f'<div class="verdict"><small>Most likely activity (cluster {c})</small>'
                    f'<div class="act">{name(a)}</div>{note}<small style="display:block;margin:12px 0 4px">'
                    f'What this cluster contained in training</small>{bars}</div>', unsafe_allow_html=True)
        if mix[a] / total < .6:
            st.caption(f"Mixed cluster: only {mix[a]/total:.0%} of it is {name(a)}, so treat this answer with care.")
        if dist[0] > P.INFO["far_distance"]:
            st.warning("This window is unlike almost everything seen in training. The answer is unreliable.")
        st.caption("Your window (star) on the first two PCA components. Its cluster is highlighted.")
        st.plotly_chart(cluster_map(z, c), width="stretch", key=key, config={"displayModeBar": False})


pick, shape, upload, about = st.tabs(["Pick a moment", "Shape your own", "Upload a recording", "About the model"])
D = demo()
acts_list = sorted(D.activity_id.unique())

with pick:
    c1, c2 = st.columns(2)
    act = c1.selectbox("Real activity", acts_list, format_func=lambda a: name(a).capitalize(), index=acts_list.index(4))
    pool = D[D.activity_id == act].reset_index(drop=True)
    n = c2.slider("Which 2-second window", 1, len(pool), 1)
    row = pool.iloc[n - 1]
    z = row[P.PCA_COLS].to_numpy(float)
    st.caption(f"Recorded from subject {int(row.subject_id)}. The model never receives the activity label.")
    show_result(z, P.rebuild_features(z), "map_pick", truth=act)

with shape:
    a0 = st.selectbox("Start from a typical window of", acts_list, format_func=lambda a: name(a).capitalize(),
                      index=acts_list.index(4), key="start")
    st.caption("Try walking with movement × 0 and then × 2. Lying barely reacts: the model knows it mostly from "
               "body position, not from movement.")
    pool = D[D.activity_id == a0]
    Z = pool[P.PCA_COLS].to_numpy(float)
    z0 = Z[np.argmin(((Z - np.median(Z, axis=0)) ** 2).sum(1))]
    base = P.rebuild_features(z0)
    new = base.copy()
    k = st.columns(4)
    lo, hi = float(P.PREP["lower"]["heart_rate_mean"]), float(P.PREP["upper"]["heart_rate_mean"])
    hr0 = int(round(float(np.clip(base["heart_rate_mean"], lo, hi))))
    hr = k[0].number_input("Heart rate (bpm)", int(lo), int(np.ceil(hi)), hr0, key=f"hr{a0}")
    if hr != hr0:
        for col in [c for c in P.FEATS if c.startswith("heart_rate_") and not c.endswith("_std")]:
            new[col] = base[col] + (hr - hr0)
    for box, s, label in zip(k[1:], P.SENSORS, ["Wrist", "Chest", "Ankle"]):
        f = box.slider(f"{label} movement ×", 0.0, 4.0, 1.0, 0.1, key=f"{s}{a0}")
        if f != 1.0:
            for col in [c for c in P.FEATS if c.startswith((f"{s}_acc", f"{s}_gyro"))]:
                signal, stat = col.rsplit("_", 1)
                centre = base.get(f"{signal}_mean", 0.0)
                if stat == "std":
                    new[col] = max(base[col], 0) * f
                elif stat in ("min", "max"):
                    new[col] = centre + (base[col] - centre) * f
    with st.expander("Type any of the model's sensor features yourself"):
        st.caption("Values are rebuilt from the stored window, so they are close to the original readings, not exact.")
        table = pd.DataFrame({"feature": P.FEATS, "value": new.values.round(3)})
        edited = st.data_editor(table, disabled=["feature"], hide_index=True, width="stretch",
                                key=f"ed{a0}_{hr}_{'_'.join(str(st.session_state[s + str(a0)]) for s in P.SENSORS)}")
        typed = ~np.isclose(edited["value"].to_numpy(float), table["value"].to_numpy(float), equal_nan=True)
        for i in np.flatnonzero(typed):
            if np.isfinite(edited["value"].iloc[i]):
                new.iloc[i] = edited["value"].iloc[i]
    z1 = P.apply_edits(z0, base, new)
    show_result(z1, new, "map_shape")

with upload:
    st.write("A raw PAMAP2 `.dat` recording (one person), or a `.csv` with the 136 window features from notebook 03.")
    up = st.file_uploader("Recording", type=["dat", "csv"])
    sample = P.HERE / "sample_upload.csv"
    if sample.exists():
        st.download_button("Download an example CSV", sample.read_bytes(), "sample_upload.csv", "text/csv")
    if up:
        try:
            with st.spinner("Cutting the signal into windows..."):
                W = P.windows_from_dat(up) if up.name.lower().endswith(".dat") else pd.read_csv(up)
                if W.empty:
                    raise ValueError("The file has no rows.")
                Zu = P.to_pca(W)
            _, au, du = P.predict(Zu)
            out = pd.DataFrame({"window": np.arange(1, len(au) + 1), "predicted": [name(a) for a in au]})
            share = out.predicted.value_counts(normalize=True)
            st.subheader(f"{len(out):,} windows, mostly {share.index[0]} ({share.iloc[0]:.0%})")
            fig = go.Figure(go.Scattergl(x=out.window, y=out.predicted, mode="markers",
                                         marker=dict(size=7, symbol="line-ns-open", color=ORCHID)))
            st.plotly_chart(style(fig, 380), width="stretch", key="timeline")
            if "activity_id" in W.columns:
                st.metric("Matches the recorded labels", f"{(au == W.activity_id.to_numpy()).mean():.0%}")
            if (du > P.INFO["far_distance"]).mean() > .2:
                st.warning("Many windows look unlike the training data, so these predictions are unreliable.")
            st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv", "text/csv")
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as e:
            st.error(f"Could not read this file. {e}")

with about:
    a, b, c = st.columns(3)
    a.metric("Final model", "K-Means, k=12")
    b.metric("Training windows", "38,478")
    c.metric("Agreement on a balanced set", f"{P.INFO['balanced_accuracy']:.0%}")
    rec = pd.Series({name(int(k)): v for k, v in P.INFO["recall"].items()}).sort_values()
    fig = go.Figure(go.Bar(x=rec.values, y=rec.index, orientation="h", marker_color=VIOLET,
                           text=[f"{v:.0%}" for v in rec.values], textposition="outside"))
    fig.update_xaxes(visible=False, range=[0, 1.12])
    st.write("Share of each real activity that gets its correct name (11,604 balanced windows, also part of training):")
    st.plotly_chart(style(fig, 420), width="stretch", key="recall")
    st.info("No cluster is named sitting or rope jumping, so the model can never answer with either of them. "
            "HDBSCAN ranked first in notebook 07 but cannot assign new data, so K-Means is used here.")
