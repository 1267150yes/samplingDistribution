import streamlit as st
import numpy as np
import pandas as pd
import altair as alt

st.set_page_config(page_title="Sampling Distributions Simulator", layout="wide")

st.title("Sampling Distributions Simulator")

# Sidebar controls
dist_type = st.sidebar.selectbox(
    "Population Distribution",
    ["Normal", "Uniform", "Skewed (Exponential)", "Bimodal", "Categorical (0/1)"]
)

stat_type = st.sidebar.selectbox(
    "Statistic to Analyze",
    ["Sample Mean", "Sample Standard Deviation", "Sample Variance", "Sample Proportion"]
)

n = st.sidebar.slider("Sample size (n)", 1, 200, 30)
num_sims = st.sidebar.slider("Number of samples", 10, 2000, 500)
show_normal = st.sidebar.checkbox("Overlay Normal curve", value=True)

@st.cache_data
def generate_population(dist, size=20000):
    if dist == "Normal":
        return np.random.normal(0, 1, size)
    if dist == "Uniform":
        return np.random.uniform(-2, 2, size)
    if dist == "Skewed (Exponential)":
        return np.random.exponential(1, size)
    if dist == "Bimodal":
        return np.concatenate([
            np.random.normal(-2, 0.5, size // 2),
            np.random.normal(2, 0.5, size // 2)
        ])
    if dist == "Categorical (0/1)":
        return np.random.choice([0, 1], size=size)

population = generate_population(dist_type)

st.subheader("Population Distribution")
pop_df = pd.DataFrame({"value": population[:5000]})
pop_chart = alt.Chart(pop_df).mark_bar(opacity=0.6).encode(
    alt.X("value:Q", bin=alt.Bin(maxbins=40)),
    alt.Y("count()")
).properties(height=250)

st.altair_chart(pop_chart, use_container_width=True)

sim_stats = []
for _ in range(num_sims):
    sample = np.random.choice(population, size=n, replace=True)
    if stat_type == "Sample Mean":
        sim_stats.append(np.mean(sample))
    elif stat_type == "Sample Standard Deviation":
        sim_stats.append(np.std(sample, ddof=1))
    elif stat_type == "Sample Variance":
        sim_stats.append(np.var(sample, ddof=1))
    elif stat_type == "Sample Proportion":
        sim_stats.append(np.mean(sample))

sim_stats = np.array(sim_stats)

st.subheader(f"Sampling Distribution of {stat_type}")
sim_df = pd.DataFrame({"stat": sim_stats})
hist = alt.Chart(sim_df).mark_bar(opacity=0.6).encode(
    alt.X("stat:Q", bin=alt.Bin(maxbins=40)),
    alt.Y("count()")
).properties(height=300)

if show_normal:
    mu = sim_stats.mean()
    sigma = sim_stats.std()
    x = np.linspace(sim_stats.min(), sim_stats.max(), 200)
    pdf = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)
    norm_df = pd.DataFrame({"x": x, "y": pdf * len(sim_stats)})
    curve = alt.Chart(norm_df).mark_line(color="red").encode(x="x", y="y")
    st.altair_chart(hist + curve, use_container_width=True)
else:
    st.altair_chart(hist, use_container_width=True)

st.markdown("### Summary Statistics")
st.write(f"Mean: {sim_stats.mean():.4f}")
st.write(f"Standard Deviation: {sim_stats.std():.4f}")
