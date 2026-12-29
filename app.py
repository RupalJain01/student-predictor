import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="StudyPilot", page_icon="🎓", layout="wide",
                   initial_sidebar_state="collapsed")

FEATURES = ["study_hours", "attendance", "previous_score", "sleep_hours",
            "mobile_hours", "assignments_done", "extra_activities"]
LABELS = {"study_hours": "Study hours/day", "attendance": "Attendance %",
          "previous_score": "Previous score", "sleep_hours": "Sleep hours",
          "mobile_hours": "Mobile hours/day", "assignments_done": "Assignments done %",
          "extra_activities": "Extra activities"}

# ---------- Style ----------
st.markdown("""
<style>
.hero {padding: 28px 32px; border-radius: 18px; margin-bottom: 18px;
       background: linear-gradient(120deg, #4f46e5, #06b6d4); color: white;}
.hero h1 {margin: 0; font-size: 2.2rem; color: white;}
.hero p {margin: 6px 0 0 0; font-size: 1.05rem; opacity: 0.95; color: white;}
.badge {display:inline-block; padding: 6px 16px; border-radius: 20px;
        font-weight: 700; font-size: 1.1rem;}
.pass {background:#d4f5dd; color:#166534;}
.fail {background:#fde2e2; color:#991b1b;}
</style>
<div class="hero">
  <h1>🎓 StudyPilot</h1>
  <p>Tell us how a student studies. We predict the final score and show what helps or hurts.</p>
</div>
""", unsafe_allow_html=True)


# ---------- Data and model ----------
@st.cache_data
def load_data(file):
    return pd.read_csv(file)


@st.cache_resource
def get_model(data: pd.DataFrame):
    # Placeholder model, replaced by the real compared models on Day 2.
    return LinearRegression().fit(data[FEATURES], data["final_score"])


with st.expander("📂 Use your own data (optional)"):
    uploaded = st.file_uploader("Upload students CSV", type="csv")
df = load_data(uploaded if uploaded else "students.csv")
model = get_model(df)
means = df[FEATURES].mean()


def predict(row: dict) -> float:
    x = pd.DataFrame([row])[FEATURES]
    return float(np.clip(model.predict(x)[0], 0, 100))


def grade(score: float) -> str:
    return "A" if score >= 75 else "B" if score >= 60 else "C" if score >= 50 else "D" if score >= 40 else "F"


def student_form(prefix: str, d: dict) -> dict:
    a, b = st.columns(2)
    with a:
        study = st.slider("Study hours/day", 0.0, 8.0, d["study_hours"], 0.5, key=prefix + "s")
        attend = st.slider("Attendance %", 40, 100, d["attendance"], key=prefix + "a")
        prev = st.slider("Previous score", 20, 100, d["previous_score"], key=prefix + "p")
        assign = st.slider("Assignments done %", 30, 100, d["assignments_done"], key=prefix + "as")
    with b:
        sleep = st.slider("Sleep hours", 4.0, 9.0, d["sleep_hours"], 0.5, key=prefix + "sl")
        mobile = st.slider("Mobile hours/day", 0.0, 8.0, d["mobile_hours"], 0.5, key=prefix + "m")
        extra = st.toggle("Extra activities", value=bool(d["extra_activities"]), key=prefix + "e")
    return {"study_hours": study, "attendance": attend, "previous_score": prev,
            "sleep_hours": sleep, "mobile_hours": mobile,
            "assignments_done": assign, "extra_activities": int(extra)}


DEFAULT = {"study_hours": 3.0, "attendance": 75, "previous_score": 60,
           "sleep_hours": 7.0, "mobile_hours": 3.0, "assignments_done": 70,
           "extra_activities": 0}

# ---------- Navigation ----------
page = st.radio("Navigate", ["🎯 Predictor", "⚖️ Compare students", "🏫 Class insights"],
                horizontal=True, label_visibility="collapsed")
st.divider()

# =====================================================================
if page == "🎯 Predictor":
    left, right = st.columns([1, 1.2], gap="large")

    with left:
        with st.container(border=True, height=480):
            st.subheader("Student details")
            row = student_form("one_", DEFAULT)

    pred = predict(row)
    percentile = (df["final_score"] < pred).mean() * 100
    passed = pred >= 40
    color = "#16a34a" if pred >= 60 else "#f59e0b" if pred >= 40 else "#dc2626"

    with right:
        with st.container(border=True, height=480):
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=round(pred, 1),
                title={"text": "Predicted final score"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
                       "steps": [{"range": [0, 40], "color": "#fde2e2"},
                                 {"range": [40, 70], "color": "#fff3cd"},
                                 {"range": [70, 100], "color": "#d4f5dd"}],
                       "threshold": {"line": {"color": "black", "width": 3}, "value": 40}}))
            fig.update_layout(height=300, margin=dict(t=60, b=10, l=30, r=30))
            st.plotly_chart(fig, use_container_width=True)

            g1, g2, g3 = st.columns(3)
            g1.metric("Result", "PASS ✅" if passed else "AT RISK ⚠️")
            g2.metric("Grade", grade(pred))
            g3.metric("Better than", f"{percentile:.0f}% of students")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True,height=500):
            st.subheader("Student vs class average")
            lo, hi = df[FEATURES].min(), df[FEATURES].max()
            scale = lambda s: ((s - lo) / (hi - lo) * 100).tolist()
            student = scale(pd.Series(row)[FEATURES])
            avg = scale(means)
            names = [LABELS[f] for f in FEATURES]
            radar = go.Figure()
            radar.add_trace(go.Scatterpolar(r=student + student[:1], theta=names + names[:1],
                                            fill="toself", name="This student"))
            radar.add_trace(go.Scatterpolar(r=avg + avg[:1], theta=names + names[:1],
                                            fill="toself", name="Class average", opacity=0.5))
            radar.update_layout(height=380, polar=dict(radialaxis=dict(range=[0, 100])),
                                margin=dict(t=30, b=30))
            st.plotly_chart(radar, use_container_width=True)

    with c2:
        with st.container(border=True,height=500):
            st.subheader("What helps and what hurts")
            contrib = pd.Series(model.coef_ * (pd.Series(row)[FEATURES] - means).values,
                                index=[LABELS[f] for f in FEATURES]).sort_values()
            bar = px.bar(contrib, orientation="h",
                         color=contrib.gt(0).map({True: "Helps", False: "Hurts"}),
                         color_discrete_map={"Helps": "#16a34a", "Hurts": "#dc2626"},
                         labels={"value": "Effect on score (points) vs average student",
                                 "index": ""})
            bar.update_layout(height=380, legend_title_text="", margin=dict(t=30, b=30))
            st.plotly_chart(bar, use_container_width=True)
            st.caption("Placeholder explanation from a linear model. "
                       "SHAP-based explanations come on Day 3.")

# =====================================================================
elif page == "⚖️ Compare students":
    st.subheader("Compare two students")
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
    m1, m2, m3 = st.columns(3)
    m1.metric("Student A", f"{pa:.1f}", grade(pa))
    m2.metric("Student B", f"{pb:.1f}", grade(pb))
    m3.metric("Difference (B − A)", f"{pb - pa:+.1f} points")

    comp = pd.DataFrame({"Factor": [LABELS[f] for f in FEATURES],
                         "Student A": [ra[f] for f in FEATURES],
                         "Student B": [rb[f] for f in FEATURES]}).melt("Factor", var_name="Student")
    st.plotly_chart(px.bar(comp, x="Factor", y="value", color="Student", barmode="group"),
                    use_container_width=True)

# =====================================================================
else:
    st.subheader("Class insights")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Students", len(df))
    k2.metric("Average score", f"{df['final_score'].mean():.1f}")
    k3.metric("Pass rate", f"{df['passed'].mean() * 100:.0f}%")
    k4.metric("Avg study hours", f"{df['study_hours'].mean():.1f}")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("**Study vs mobile hours: average score**")
            heat = px.density_heatmap(df, x="study_hours", y="mobile_hours", z="final_score",
                                      histfunc="avg", nbinsx=8, nbinsy=8,
                                      color_continuous_scale="RdYlGn")
            st.plotly_chart(heat, use_container_width=True)
            st.caption("Green = higher average score. Top-left of green means more study and less phone time.")
    with c2:
        with st.container(border=True):
            factor = st.selectbox("Average score by…", FEATURES, format_func=LABELS.get)
            bins = pd.cut(df[factor], 6 if df[factor].nunique() > 2 else 2)
            by = df.groupby(bins, observed=True)["final_score"].mean().reset_index()
            by[factor] = by[factor].astype(str)
            st.plotly_chart(px.bar(by, x=factor, y="final_score",
                                   labels={"final_score": "Average score"}),
                            use_container_width=True)

    with st.expander("🗂️ View data"):
        st.dataframe(df)
        st.download_button("⬇️ Download CSV", df.to_csv(index=False), "students.csv", "text/csv")