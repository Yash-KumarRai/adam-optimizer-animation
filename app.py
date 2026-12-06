"""Interactive Streamlit app: change the learning rate, beta1, beta2, noise, surface.

Run:  streamlit run app.py
"""
import time
import matplotlib
matplotlib.use("Agg")
import streamlit as st
from adam_core import SURFACES, run_all
from viz import make_figure, draw_frame

st.set_page_config(page_title="Adam optimiser animation", layout="wide")
st.title("Adam (Adaptive Moment Estimation): interactive step-by-step demo")

with st.sidebar:
    surface = st.selectbox("Loss surface", list(SURFACES))
    s = SURFACES[surface]
    lr = st.slider("Learning rate α", 0.005, 1.0, float(s["lr"]), 0.005)
    beta1 = st.slider("β1 (momentum / 1st moment)", 0.0, 0.99, 0.9, 0.01)
    beta2 = st.slider("β2 (2nd moment)", 0.5, 0.9999, 0.999, 0.0001, format="%.4f")
    noise = st.slider("Gradient noise (stochastic)", 0.0, 3.0, 0.0, 0.1)
    steps = st.slider("Total steps", 10, 300, int(s["steps"]))
    x0 = st.slider("Start θ1", float(s["xlim"][0]), float(s["xlim"][1]), float(s["start"][0]), 0.1)
    y0 = st.slider("Start θ2", float(s["ylim"][0]), float(s["ylim"][1]), float(s["start"][1]), 0.1)
    others = st.checkbox("Also show SGD / Momentum / RMSProp", True)

res = run_all(surface, (x0, y0), lr, beta1, beta2, 1e-8, steps, noise)
t = st.slider("Step t (drag to scrub)", 0, steps, min(5, steps), key="t")
play = st.button("▶ Play from the start")

holder = st.empty()
fig, axes = make_figure()
if play:
    for k in range(steps + 1):
        draw_frame(fig, axes, res, surface, k, lr, beta1, beta2, 1e-8, others)
        holder.pyplot(fig, clear_figure=False)
        time.sleep(0.15)
else:
    draw_frame(fig, axes, res, surface, t, lr, beta1, beta2, 1e-8, others)
    holder.pyplot(fig, clear_figure=False)
