import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

st.set_page_config(
    page_title="Instacart Basket Analytics | DCS 402",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1320px;
    }
    .kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #1E3A8A;
        border-radius: 8px;
        padding: 16px 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .kpi-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #475569;
        margin-top: 4px;
    }
</style>
""",
    unsafe_allow_html=True,
)

CVD_MATRICES = {
    "Normal Vision (Trichromacy)": np.array(
        [[1.000, 0.000, 0.000], [0.000, 1.000, 0.000], [0.000, 0.000, 1.000]]
    ),
    "Deuteranopia (Red-Green, ~6% of males)": np.array(
        [[0.367, 0.861, -0.228], [0.280, 0.673, 0.047], [-0.012, 0.043, 0.969]]
    ),
    "Protanopia (Red-Weak, ~2% of males)": np.array(
        [[0.152, 1.053, -0.205], [0.115, 0.786, 0.099], [-0.004, -0.048, 1.052]]
    ),
    "Tritanopia (Blue-Yellow, Rare)": np.array(
        [[1.256, -0.077, -0.179], [-0.078, 0.931, 0.148], [0.005, 0.691, 0.304]]
    ),
}

DAY_OPTIONS = {
    "Saturday": 0,
    "Sunday": 1,
    "Monday": 2,
    "Tuesday": 3,
    "Wednesday": 4,
    "Thursday": 5,
    "Friday": 6,
}

TIMEFRAME_PRESETS = {
    "All Day (00:00–23:00)": (0, 23),
    "Morning (06:00–11:00)": (6, 11),
    "Afternoon (12:00–17:00)": (12, 17),
    "Evening & Night (18:00–23:00)": (18, 23),
    "Custom Hour Range": None,
}


def simulate_cvd_hex(hex_color: str, mode: str) -> str:
    if mode == "Normal Vision (Trichromacy)":
        return hex_color
    hex_clean = hex_color.lstrip("#")
    rgb = np.array([int(hex_clean[i : i + 2], 16) / 255.0 for i in (0, 2, 4)])
    sim_rgb = np.clip(CVD_MATRICES[mode] @ rgb, 0.0, 1.0)
    return "#{:02x}{:02x}{:02x}".format(
        int(sim_rgb[0] * 255), int(sim_rgb[1] * 255), int(sim_rgb[2] * 255)
    )


def get_palette(cvd_mode: str) -> dict:
    base = {
        "primary": "#005AB5",
        "accent": "#DC3220",
        "secondary": "#009E73",
        "muted": "#CBD5E1",
        "dark_text": "#0F172A",
        "heat_low": "#F1F5F9",
        "heat_mid": "#60A5FA",
        "heat_high": "#1E3A8A",
    }
    return {k: simulate_cvd_hex(v, cvd_mode) for k, v in base.items()}


def apply_clean_layout(fig, title: str, subtitle: str = "", height: int = 400):
    full_title = f"<b>{title}</b>"
    if subtitle:
        full_title += f"<br><span style='font-size:13px; color:#64748B;'>{subtitle}</span>"
    fig.update_layout(
        title=dict(text=full_title, x=0, xanchor="left", font=dict(size=17, color="#0F172A")),
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=height,
        margin=dict(l=10, r=25, t=68, b=20),
        font=dict(family="Inter, sans-serif", color="#334155"),
        hoverlabel=dict(bgcolor="#0F172A", font_size=12, font_color="white"),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, showline=True, linecolor="#E2E8F0")
    fig.update_yaxes(showgrid=False, zeroline=False, showline=False)
    return fig


@st.cache_data
def load_data():
    kpis = pd.read_parquet("processed/kpis.parquet").iloc[0]
    temporal = pd.read_parquet("processed/temporal_agg.parquet")
    cadence = pd.read_parquet("processed/cadence_agg.parquet")
    dept = pd.read_parquet("processed/dept_agg.parquet")
    aisle = pd.read_parquet("processed/aisle_agg.parquet")
    cart = pd.read_parquet("processed/cart_pos_agg.parquet")
    return kpis, temporal, cadence, dept, aisle, cart


try:
    kpis, temporal_df, cadence_df, dept_df, aisle_df, cart_df = load_data()
except FileNotFoundError:
    st.error("Processed files not found in `/processed`. Run `python preprocess.py` first.")
    st.stop()

# -----------------------------------------------------------------------------
# SIDEBAR: FILTERS (TIMEFRAME, DAYS, REORDER STATUS) & COBLIS SIMULATOR
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("🛒 Instacart Visual Analytics")
    st.caption("DCS 402: Big Data Analytics & Visualization")

    if st.button("Reset All Filters", use_container_width=True):
        st.session_state.clear()
        st.rerun()

    st.divider()
    st.subheader("⏱️ Timeframe & Criteria Filters")

    selected_days_labels = st.multiselect(
        "Days of Week:",
        options=list(DAY_OPTIONS.keys()),
        default=list(DAY_OPTIONS.keys()),
    )
    selected_dow_codes = [DAY_OPTIONS[d] for d in selected_days_labels] or list(DAY_OPTIONS.values())

    preset_choice = st.selectbox("Time-of-Day Window:", list(TIMEFRAME_PRESETS.keys()), index=0)
    if TIMEFRAME_PRESETS[preset_choice] is not None:
        hour_start, hour_end = TIMEFRAME_PRESETS[preset_choice]
    else:
        hour_start, hour_end = st.slider("Hour Range (0–23):", min_value=0, max_value=23, value=(0, 23))

    cadence_filter = st.selectbox(
        "Reorder Cadence Window:",
        options=["All Cadences", "First Order", "1–7 Days (Weekly)", "8–14 Days (Biweekly)", "15–30+ Days (Monthly+)"],
        index=0,
    )

    reorder_filter = st.radio(
        "Item Purchase Type:",
        options=["All Items", "Reordered Only", "First-Time Items Only"],
        index=0,
    )

    st.divider()
    st.subheader("🔍 Category & Highlight Controls")
    top_n_depts = st.slider("Highlight Top N Departments:", min_value=2, max_value=8, value=3)
    all_depts_sorted = (
        dept_df.groupby("department", as_index=False)["total_items"]
        .sum()
        .sort_values("total_items", ascending=False)["department"]
        .tolist()
    )
    selected_dept = st.selectbox("Drill Down into Department Aisles:", ["All Departments"] + all_depts_sorted, index=0)

    st.divider()
    st.subheader("👁️ Coblis Color Blindness Simulator")
    cvd_mode = st.selectbox("Simulate Color Vision Deficiency:", list(CVD_MATRICES.keys()), index=0)
    palette = get_palette(cvd_mode)

# -----------------------------------------------------------------------------
# APPLY ACTIVE FILTERS
# -----------------------------------------------------------------------------
t_filt = temporal_df[
    (temporal_df["order_dow"].isin(selected_dow_codes))
    & (temporal_df["order_hour_of_day"].between(hour_start, hour_end))
]
if cadence_filter != "All Cadences":
    t_filt = t_filt[t_filt["cadence_bucket"] == cadence_filter]

c_filt = cadence_df[
    (cadence_df["order_dow"].isin(selected_dow_codes))
    & (cadence_df["order_hour_of_day"].between(hour_start, hour_end))
]

d_filt = dept_df[
    (dept_df["order_dow"].isin(selected_dow_codes))
    & (dept_df["order_hour_of_day"].between(hour_start, hour_end))
]
a_filt = aisle_df[
    (aisle_df["order_dow"].isin(selected_dow_codes))
    & (aisle_df["order_hour_of_day"].between(hour_start, hour_end))
]
ct_filt = cart_df[
    (cart_df["order_dow"].isin(selected_dow_codes))
    & (cart_df["order_hour_of_day"].between(hour_start, hour_end))
]

if reorder_filter == "Reordered Only":
    d_filt = d_filt[d_filt["reordered"] == 1]
    a_filt = a_filt[a_filt["reordered"] == 1]
    ct_filt = ct_filt[ct_filt["reordered"] == 1]
elif reorder_filter == "First-Time Items Only":
    d_filt = d_filt[d_filt["reordered"] == 0]
    a_filt = a_filt[a_filt["reordered"] == 0]
    ct_filt = ct_filt[ct_filt["reordered"] == 0]

filtered_orders = int(t_filt["order_count"].sum())
filtered_items = int(d_filt["total_items"].sum())
reordered_items_sum = int(d_filt[d_filt["reordered"] == 1]["total_items"].sum())
filtered_reorder_rate = (reordered_items_sum / filtered_items * 100) if filtered_items > 0 else 0.0

# Active filter summary badge
active_days_txt = ", ".join(selected_days_labels) if len(selected_days_labels) < 7 else "All Days"
st.title("Consumer Grocery Habits at Scale: Interactive Timeframe & Basket Explorer")
st.caption(
    f"Active Scope — Days: **{active_days_txt}** | Hours: **{hour_start:02d}:00–{hour_end:02d}:00** | "
    f"Cadence: **{cadence_filter}** | Items: **{reorder_filter}**"
)

# -----------------------------------------------------------------------------
# KPI ROW
# -----------------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
k1.markdown(
    f"""<div class="kpi-card" style="border-left-color:{palette['primary']};">
        <div class="kpi-label">Filtered Orders</div>
        <div class="kpi-value">{filtered_orders:,}</div>
        <div class="kpi-sub">Out of {kpis['total_orders']:,.0f} total orders</div>
    </div>""",
    unsafe_allow_html=True,
)
k2.markdown(
    f"""<div class="kpi-card" style="border-left-color:{palette['primary']};">
        <div class="kpi-label">Filtered Line Items</div>
        <div class="kpi-value">{filtered_items/1e6:.2f}M</div>
        <div class="kpi-sub">Matching selected timeframe & criteria</div>
    </div>""",
    unsafe_allow_html=True,
)
k3.markdown(
    f"""<div class="kpi-card" style="border-left-color:{palette['accent']};">
        <div class="kpi-label">Reorder Share in Slice</div>
        <div class="kpi-value">{filtered_reorder_rate:.1f}%</div>
        <div class="kpi-sub">Repeat purchases within filtered items</div>
    </div>""",
    unsafe_allow_html=True,
)
k4.markdown(
    f"""<div class="kpi-card" style="border-left-color:{palette['secondary']};">
        <div class="kpi-label">Vision Mode</div>
        <div class="kpi-value" style="font-size:1.15rem;">{cvd_mode.split(" (")[0]}</div>
        <div class="kpi-sub">Coblis accessibility filter active</div>
    </div>""",
    unsafe_allow_html=True,
)

st.write("")

# -----------------------------------------------------------------------------
# VISUALS
# -----------------------------------------------------------------------------
col1, col2 = st.columns([1.2, 1])

with col1:
    heat_src = t_filt.groupby(["day_name", "order_hour_of_day"], as_index=False)["order_count"].sum()
    day_order = [d[:3] for d in selected_days_labels] or ["Sat", "Sun", "Mon", "Tue", "Wed", "Thu", "Fri"]
    heat_pivot = heat_src.pivot(index="day_name", columns="order_hour_of_day", values="order_count").reindex(day_order)

    fig_heat = go.Figure(
        data=go.Heatmap(
            z=heat_pivot.values,
            x=[f"{h:02d}:00" for h in heat_pivot.columns],
            y=heat_pivot.index,
            colorscale=[[0.0, palette["heat_low"]], [0.5, palette["heat_mid"]], [1.0, palette["heat_high"]]],
            hovertemplate="<b>%{y} at %{x}</b><br>Orders: %{z:,}<extra></extra>",
            colorbar=dict(title="Orders", thickness=12),
        )
    )
    fig_heat = apply_clean_layout(
        fig_heat,
        title="Order Concentration Across Selected Days & Hours",
        subtitle="Sequential luminance highlights high-volume ordering windows",
    )
    fig_heat.update_yaxes(autorange="reversed")
    st.plotly_chart(fig_heat, use_container_width=True)

with col2:
    cad_src = c_filt.groupby("days_since_prior_order", as_index=False)["order_count"].sum()
    cad_colors = [
        palette["accent"] if d in (7.0, 30.0) else palette["muted"] for d in cad_src["days_since_prior_order"]
    ]
    fig_cad = go.Figure(
        data=go.Bar(
            x=cad_src["days_since_prior_order"],
            y=cad_src["order_count"],
            marker_color=cad_colors,
            hovertemplate="<b>Day %{x:.0f}</b><br>Orders: %{y:,}<extra></extra>",
        )
    )
    fig_cad = apply_clean_layout(
        fig_cad,
        title="Reorder Cadence Spikes at Day 7 & Day 30",
        subtitle="Highlighted in accent color vs. muted baseline days",
    )
    fig_cad.update_xaxes(title="Days Since Prior Order", dtick=5)
    fig_cad.update_yaxes(showticklabels=False)
    st.plotly_chart(fig_cad, use_container_width=True)

col3, col4 = st.columns([1.15, 1])

with col3:
    dept_summary = (
        d_filt.groupby("department", as_index=False)["total_items"]
        .sum()
        .sort_values("total_items", ascending=False)
        .head(12)
        .iloc[::-1]
    )
    top_names = set(dept_summary.tail(top_n_depts)["department"])
    bar_colors = [palette["primary"] if d in top_names else palette["muted"] for d in dept_summary["department"]]

    fig_dept = go.Figure(
        data=go.Bar(
            x=dept_summary["total_items"],
            y=dept_summary["department"].str.title(),
            orientation="h",
            marker_color=bar_colors,
            text=[f" {v:,}" for v in dept_summary["total_items"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Items: %{x:,}<extra></extra>",
        )
    )
    fig_dept = apply_clean_layout(
        fig_dept,
        title=f"Top Departments in Selected Timeframe ({reorder_filter})",
        subtitle=f"Top {top_n_depts} highlighted; sorted descending by item volume",
        height=420,
    )
    xmax = dept_summary["total_items"].max() * 1.25 if len(dept_summary) else 1
    fig_dept.update_xaxes(showticklabels=False, range=[0, xmax])
    st.plotly_chart(fig_dept, use_container_width=True)

with col4:
    if selected_dept != "All Departments":
        a_src = a_filt[a_filt["department"] == selected_dept]
        c_title = f"Top Aisles in {selected_dept.title()} (Filtered)"
        c_sub = "Ordered by filtered item count"
    else:
        a_src = a_filt
        c_title = "Top 10 Aisles Under Active Filters"
        c_sub = "Select a department in the sidebar to drill down"

    aisle_summary = (
        a_src.groupby("aisle", as_index=False)["total_items"]
        .sum()
        .sort_values("total_items", ascending=False)
        .head(10)
        .iloc[::-1]
    )
    aisle_colors = [
        palette["secondary"] if i >= len(aisle_summary) - 2 else palette["muted"]
        for i in range(len(aisle_summary))
    ]
    fig_aisle = go.Figure(
        data=go.Bar(
            x=aisle_summary["total_items"],
            y=aisle_summary["aisle"].str.title(),
            orientation="h",
            marker_color=aisle_colors,
            text=[f" {v:,}" for v in aisle_summary["total_items"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Items: %{x:,}<extra></extra>",
        )
    )
    fig_aisle = apply_clean_layout(fig_aisle, title=c_title, subtitle=c_sub, height=420)
    axmax = aisle_summary["total_items"].max() * 1.25 if len(aisle_summary) else 1
    fig_aisle.update_xaxes(showticklabels=False, range=[0, axmax])
    st.plotly_chart(fig_aisle, use_container_width=True)