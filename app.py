import json
import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from sklearn.linear_model import LinearRegression, LogisticRegression

st.set_page_config(page_title="StudyPilot Neon", page_icon="🎓", layout="wide",
                   initial_sidebar_state="collapsed")

PASS_MARK = 60
FEATURES = ["study_hours", "attendance", "previous_score", "sleep_hours",
            "mobile_hours", "assignments_done", "extra_activities"]
LABELS = {"study_hours": "Study hours/day", "attendance": "Attendance %",
          "previous_score": "Previous score", "sleep_hours": "Sleep hours",
          "mobile_hours": "Mobile hours/day", "assignments_done": "Assignments done %",
          "extra_activities": "Extra activities"}
DEFAULT = {"study_hours": 3.0, "attendance": 75, "previous_score": 60,
           "sleep_hours": 7.0, "mobile_hours": 3.0, "assignments_done": 70,
           "extra_activities": 0}

# ---------- Style and animations ----------
st.markdown("""
<style>
@keyframes gradientMove {0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%}}
@keyframes fadeUp {from{opacity:0; transform:translateY(26px)} to{opacity:1; transform:none}}
@keyframes floaty {0%,100%{transform:translateY(0) rotate(-4deg)} 50%{transform:translateY(-10px) rotate(4deg)}}
@keyframes pulse {0%{box-shadow:0 0 0 0 rgba(139,92,246,.7)} 70%{box-shadow:0 0 0 16px rgba(139,92,246,0)} 100%{box-shadow:0 0 0 0 rgba(139,92,246,0)}}

.hero {padding: 30px 36px; border-radius: 22px; margin-bottom: 20px; color: white;
       background: linear-gradient(120deg, #6d28d9, #2563eb, #06b6d4, #8b5cf6);
       background-size: 300% 300%; animation: gradientMove 10s ease infinite, fadeUp .8s ease both;}
.hero h1 {margin: 0; font-size: 2.4rem; color: white;}
.hero p {margin: 8px 0 0 0; font-size: 1.05rem; opacity: .95; color: white;}
.hero .icon {display: inline-block; animation: floaty 3.5s ease-in-out infinite;}

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 18px; background: rgba(255,255,255,0.04);
    border: 1px solid rgba(139,92,246,0.25);
    animation: fadeUp .7s ease both;
    transition: transform .25s ease, box-shadow .25s ease, border-color .25s ease;}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    transform: translateY(-4px); border-color: rgba(34,211,238,0.6);
    box-shadow: 0 14px 34px rgba(99,102,241,0.35);}

div[data-testid="stMetric"] {transition: transform .2s ease;}
div[data-testid="stMetric"]:hover {transform: scale(1.05);}
button[data-baseweb="tab"] {transition: all .25s ease; font-weight: 600;}
button[data-baseweb="tab"]:hover {transform: translateY(-2px);}

.badge {display:inline-block; padding: 8px 22px; border-radius: 24px;
        font-weight: 800; font-size: 1.1rem; animation: pulse 2s infinite;}
.pass {background:#14532d; color:#bbf7d0;}
.fail {background:#7f1d1d; color:#fecaca;}
.center {text-align:center; margin: 4px 0 10px 0;}
</style>
<div class="hero">
  <h1><span class="icon">🎓</span> StudyPilot Neon</h1>
  <p>Move the sliders. Watch the predicted score glide, and see what helps or hurts.</p>
</div>
""", unsafe_allow_html=True)


# ---------- Data and the REAL saved models ----------
@st.cache_data
def load_data(file):
    return pd.read_csv(file)


@st.cache_resource
def load_regressor():
    try:
        return joblib.load("model.joblib")
    except Exception:
        # Fallback if the saved file can't load (for example a version mismatch)
        d = pd.read_csv("students.csv")
        return LinearRegression().fit(d[FEATURES], d["final_score"])


@st.cache_resource
def load_classifier():
    try:
        return joblib.load("classifier.joblib")
    except Exception:
        d = pd.read_csv("students.csv")
        return LogisticRegression(max_iter=2000, class_weight="balanced").fit(
            d[FEATURES], d["passed"])


@st.cache_data
def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


with st.expander("📂 Use your own data (optional)"):
    uploaded = st.file_uploader("Upload students CSV", type="csv")
df = load_data(uploaded if uploaded else "students.csv")
reg = load_regressor()
clf = load_classifier()
means = df[FEATURES].mean()


def raw_predict(row: dict) -> float:
    return float(reg.predict(pd.DataFrame([row])[FEATURES])[0])


def predict(row: dict) -> float:
    return float(np.clip(raw_predict(row), 0, 100))


def pass_probability(row: dict) -> float:
    proba = clf.predict_proba(pd.DataFrame([row])[FEATURES])[0]
    return float(proba[list(clf.classes_).index(1)])


def contributions(row: dict) -> pd.Series:
    """Points each factor adds or removes versus an average student.
    Replace one factor at a time with the class average and see how the score moves.
    For a linear model this equals SHAP: coefficient x (value - average)."""
    base = raw_predict(row)
    out = {}
    for f in FEATURES:
        out[LABELS[f]] = base - raw_predict({**row, f: means[f]})
    return pd.Series(out)


def grade(s: float) -> str:
    return "A" if s >= 80 else "B" if s >= 70 else "C" if s >= 60 else "D" if s >= 50 else "F"


def styled(fig, height=380):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", height=height,
                      margin=dict(t=40, b=30, l=10, r=10),
                      transition={"duration": 500})
    return fig


def student_form(prefix: str, d: dict) -> dict:
    a, b = st.columns(2)
    with a:
        study = st.slider("Study hours/day", 0.0, 8.0, float(d["study_hours"]), 0.5, key=prefix + "s")
        attend = st.slider("Attendance %", 40, 100, int(d["attendance"]), key=prefix + "a")
        prev = st.slider("Previous score", 20, 100, int(d["previous_score"]), key=prefix + "p")
        assign = st.slider("Assignments done %", 30, 100, int(d["assignments_done"]), key=prefix + "as")
    with b:
        sleep = st.slider("Sleep hours", 4.0, 9.0, float(d["sleep_hours"]), 0.5, key=prefix + "sl")
        mobile = st.slider("Mobile hours/day", 0.0, 8.0, float(d["mobile_hours"]), 0.5, key=prefix + "m")
        extra = st.toggle("Extra activities", value=bool(d["extra_activities"]), key=prefix + "e")
    return {"study_hours": study, "attendance": attend, "previous_score": prev,
            "sleep_hours": sleep, "mobile_hours": mobile,
            "assignments_done": assign, "extra_activities": int(extra)}


def score_ring(score: float, start: float, color: str) -> str:
    """Animated SVG ring. Counts from the previous score to the new one."""
    return f"""
<div style="display:flex;flex-direction:column;align-items:center;font-family:sans-serif;">
<svg width="250" height="250" viewBox="0 0 120 120">
  <defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0%" stop-color="{color}"/><stop offset="100%" stop-color="#22d3ee"/></linearGradient></defs>
  <circle cx="60" cy="60" r="50" fill="none" stroke="rgba(255,255,255,0.12)" stroke-width="10"/>
  <circle id="arc" cx="60" cy="60" r="50" fill="none" stroke="url(#g)" stroke-width="10"
          stroke-linecap="round" transform="rotate(-90 60 60)"
          stroke-dasharray="314.16" stroke-dashoffset="314.16"/>
  <text id="num" x="60" y="64" text-anchor="middle" font-size="26" font-weight="700" fill="#ffffff">0</text>
  <text x="60" y="80" text-anchor="middle" font-size="6.5" fill="#9aa4d6">PREDICTED SCORE</text>
</svg></div>
<script>
const v0 = {start}, v1 = {score}, C = 314.16, t0 = performance.now(), dur = 1100;
function step(t) {{
  const p = Math.min((t - t0) / dur, 1), e = 1 - Math.pow(1 - p, 3);
  const v = v0 + (v1 - v0) * e;
  document.getElementById('arc').setAttribute('stroke-dashoffset', C * (1 - v / 100));
  document.getElementById('num').textContent = v.toFixed(1);
  if (p < 1) requestAnimationFrame(step);
}}
requestAnimationFrame(step);
</script>"""


tab1, tab2, tab3, tab4 = st.tabs(
    ["🎯 Predictor", "⚖️ Compare students", "🏫 Class insights", "🧠 Model"])

# =====================================================================
with tab1:
    left, right = st.columns([1.1, 1], gap="large")

    with left:
        with st.container(border=True):
            st.subheader("Student details")
            row = student_form("one_", DEFAULT)

    pred = predict(row)
    p_pass = pass_probability(row)
    percentile = (df["final_score"] < pred).mean() * 100
    passed = p_pass >= 0.5
    color = "#22c55e" if pred >= 70 else "#f59e0b" if pred >= PASS_MARK else "#ef4444"
    prev_score = st.session_state.get("prev_score", 0.0)
    st.session_state["prev_score"] = pred

    with right:
        with st.container(border=True):
            components.html(score_ring(round(pred, 1), round(prev_score, 1), color), height=265)
            st.markdown(f'<div class="center"><span class="badge {"pass" if passed else "fail"}">'
                        f'{"PASS ✅" if passed else "AT RISK ⚠️"}</span></div>', unsafe_allow_html=True)
            g1, g2, g3 = st.columns(3)
            g1.metric("Grade", grade(pred))
            g2.metric("Pass chance", f"{p_pass * 100:.0f}%")
            g3.metric("Better than", f"{percentile:.0f}% of students")

    with st.container(border=True):
        st.subheader("⚡ Quick wins: what if this student…")
        tweaks = [
            ("📚 studies +1 hour", {"study_hours": min(8.0, row["study_hours"] + 1)}),
            ("📵 uses phone −1 hour", {"mobile_hours": max(0.0, row["mobile_hours"] - 1)}),
            ("🏫 attends +10%", {"attendance": min(100, row["attendance"] + 10)}),
            ("📝 does +10% assignments", {"assignments_done": min(100, row["assignments_done"] + 10)}),
        ]
        cols = st.columns(4)
        for col, (name, change) in zip(cols, tweaks):
            new = predict({**row, **change})
            col.metric(name, f"{new:.1f}", f"{new - pred:+.1f} points")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.subheader("Student vs class average")
            lo, hi = df[FEATURES].min(), df[FEATURES].max()
            scale = lambda s: ((s - lo) / (hi - lo) * 100).tolist()
            student, avg = scale(pd.Series(row)[FEATURES]), scale(means)
            names = [LABELS[f] for f in FEATURES]
            radar = go.Figure()
            radar.add_trace(go.Scatterpolar(r=student + student[:1], theta=names + names[:1],
                                            fill="toself", name="This student",
                                            line=dict(color="#22d3ee")))
            radar.add_trace(go.Scatterpolar(r=avg + avg[:1], theta=names + names[:1],
                                            fill="toself", name="Class average", opacity=0.45,
                                            line=dict(color="#a78bfa")))
            radar.update_layout(polar=dict(radialaxis=dict(range=[0, 100])))
            st.plotly_chart(styled(radar, 400), use_container_width=True)

    with c2:
        with st.container(border=True):
            st.subheader("Why this score? (points vs average student)")
            contrib = contributions(row).sort_values()
            bar = px.bar(contrib, orientation="h",
                         color=contrib.gt(0).map({True: "Helps", False: "Hurts"}),
                         color_discrete_map={"Helps": "#22c55e", "Hurts": "#ef4444"},
                         labels={"value": "Points added or removed", "index": ""})
            bar.update_layout(legend_title_text="")
            st.plotly_chart(styled(bar, 400), use_container_width=True)
            avg_score = raw_predict(means.to_dict())
            st.caption(f"An average student scores about {avg_score:.1f}. Each bar shows how this "
                       "student's habit moves the score up or down from there.")

    with st.container(border=True):
        st.subheader("📈 Score vs study hours for this student")
        xs = np.arange(0, 8.5, 0.5)
        ys = [predict({**row, "study_hours": float(x)}) for x in xs]
        curve = go.Figure()
        curve.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="Predicted score",
                                   fill="tozeroy", line=dict(color="#8b5cf6", width=4),
                                   fillcolor="rgba(139,92,246,0.18)"))
        curve.add_trace(go.Scatter(x=[row["study_hours"]], y=[pred], mode="markers",
                                   name="This student",
                                   marker=dict(size=16, color="#22d3ee",
                                               line=dict(color="white", width=2))))
        curve.add_hline(y=PASS_MARK, line_dash="dash", line_color="#ef4444",
                        annotation_text=f"Pass mark ({PASS_MARK})")
        curve.update_layout(xaxis_title="Study hours/day", yaxis_title="Predicted score",
                            yaxis_range=[0, 100])
        st.plotly_chart(styled(curve, 340), use_container_width=True)

# =====================================================================
with tab2:
    ca, cb = st.columns(2, gap="large")
    with ca:
        with st.container(border=True):
            st.markdown("### 🅰️ Student A")
            ra = student_form("A_", DEFAULT)
    with cb:
        with st.container(border=True):
            st.markdown("### 🅱️ Student B")
            rb = student_form("B_", {**DEFAULT, "study_hours": 5.0, "mobile_hours": 1.5})

    pa, pb = predict(ra), predict(rb)
    with st.container(border=True):
        m1, m2, m3 = st.columns(3)
        m1.metric("Student A", f"{pa:.1f}", f"{grade(pa)} | pass {pass_probability(ra) * 100:.0f}%")
        m2.metric("Student B", f"{pb:.1f}", f"{grade(pb)} | pass {pass_probability(rb) * 100:.0f}%")
        m3.metric("Difference (B − A)", f"{pb - pa:+.1f} points")

        comp = pd.DataFrame({"Factor": [LABELS[f] for f in FEATURES],
                             "Student A": [ra[f] for f in FEATURES],
                             "Student B": [rb[f] for f in FEATURES]}).melt("Factor", var_name="Student")
        fig = px.bar(comp, x="Factor", y="value", color="Student", barmode="group",
                     color_discrete_map={"Student A": "#8b5cf6", "Student B": "#22d3ee"})
        st.plotly_chart(styled(fig, 380), use_container_width=True)

# =====================================================================
with tab3:
    with st.container(border=True):
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Students", len(df))
        k2.metric("Average score", f"{df['final_score'].mean():.1f}")
        k3.metric("Pass rate", f"{df['passed'].mean() * 100:.0f}%")
        k4.metric("Avg study hours", f"{df['study_hours'].mean():.1f}")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("**▶ Press Play: score by study hours, for low → high phone use**")
            d = df.copy()
            d["Study band"] = pd.cut(d["study_hours"], [-0.1, 2, 4, 6, 8.1],
                                     labels=["0-2h", "2-4h", "4-6h", "6-8h"]).astype(str)
            d["Phone use"] = pd.cut(d["mobile_hours"], [-0.1, 2.7, 5.3, 8.1],
                                    labels=["1 Low phone", "2 Medium phone", "3 High phone"]).astype(str)
            g = (d.groupby(["Phone use", "Study band"])["final_score"].mean()
                 .reset_index().sort_values(["Phone use", "Study band"]))
            anim = px.bar(g, x="Study band", y="final_score", color="Study band",
                          animation_frame="Phone use", range_y=[0, 100],
                          labels={"final_score": "Average score"},
                          color_discrete_sequence=px.colors.sequential.Plasma_r)
            anim.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 900
            anim.layout.updatemenus[0].buttons[0].args[1]["transition"]["duration"] = 600
            st.plotly_chart(styled(anim, 430), use_container_width=True)

    with c2:
        with st.container(border=True):
            st.markdown("**Study vs mobile hours: average score**")
            heat = px.density_heatmap(df, x="study_hours", y="mobile_hours", z="final_score",
                                      histfunc="avg", nbinsx=8, nbinsy=8,
                                      color_continuous_scale="Turbo")
            st.plotly_chart(styled(heat, 430), use_container_width=True)
            st.caption("Brighter = higher average score.")

    with st.container(border=True):
        factor = st.selectbox("Average score by…", FEATURES, format_func=LABELS.get)
        bins = pd.cut(df[factor], 6 if df[factor].nunique() > 2 else 2)
        by = df.groupby(bins, observed=True)["final_score"].mean().reset_index()
        by[factor] = by[factor].astype(str)
        fig = px.bar(by, x=factor, y="final_score", labels={"final_score": "Average score"},
                     color="final_score", color_continuous_scale="Viridis")
        st.plotly_chart(styled(fig, 340), use_container_width=True)

    with st.expander("🗂️ View data"):
        st.dataframe(df)
        st.download_button("⬇️ Download CSV", df.to_csv(index=False), "students.csv", "text/csv")

# =====================================================================
with tab4:
    metrics = load_json("metrics.json")
    importance = load_json("importance.json")

    st.subheader("How the models were trained and tested")
    if metrics:
        a, b = st.columns(2, gap="large")
        with a:
            with st.container(border=True):
                st.markdown(f"**Score prediction** (best: {metrics['regression_best']})")
                reg_tbl = pd.DataFrame(metrics["regression"]).T.rename(
                    columns={"mae": "MAE (marks)", "r2": "R²"})
                st.dataframe(reg_tbl)
                st.caption("MAE = average error in marks. R² = share of score variation explained. "
                           "The baseline always predicts the average.")
        with b:
            with st.container(border=True):
                st.markdown(f"**Pass / fail** (best: {metrics['classification_best']})")
                clf_tbl = pd.DataFrame(metrics["classification"]).T.rename(columns={
                    "accuracy": "Accuracy", "fail_precision": "Fail precision",
                    "fail_recall": "Fail recall", "fail_f1": "Fail F1"})
                st.dataframe(clf_tbl)
                st.caption(f"Always guessing the majority class scores "
                           f"{metrics['majority_baseline_accuracy'] * 100:.0f}% accuracy, "
                           "so a useful classifier must beat that.")
    else:
        st.info("metrics.json not found. Run train.py first.")

    if importance:
        with st.container(border=True):
            st.markdown("**Which factors matter most?** (drop in R² when the factor is shuffled)")
            imp = pd.Series(importance["permutation_r2_drop"]).sort_values()
            imp.index = [LABELS.get(i, i) for i in imp.index]
            st.plotly_chart(styled(px.bar(imp, orientation="h",
                                          labels={"value": "Importance", "index": ""},
                                          color=imp.values, color_continuous_scale="Purples"), 360),
                            use_container_width=True)

    if os.path.exists("shap_summary.png"):
        with st.container(border=True):
            st.markdown("**SHAP summary:** each dot is a student. Right of zero means the factor "
                        "pushed the score up.")
            st.image("shap_summary.png")

    st.warning("⚠️ **Synthetic data.** The scores are generated from a formula plus random noise, "
               "so these results show the pipeline works, not that it predicts real students. "
               "Importance also shows what the model relies on, not what causes scores.")