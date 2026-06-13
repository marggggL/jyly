import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import time
import random
import numpy as np

st.set_page_config(page_title="Jyly", page_icon="🔥", layout="wide")

# Session state for building selection
if 'selected_building_id' not in st.session_state:
    st.session_state.selected_building_id = "baiterek_tower"
if 'selected_building_name' not in st.session_state:
    st.session_state.selected_building_name = "Baiterek Tower"

# Backend connection
try:
    API = "http://localhost:8000"
    requests.get(f"{API}/health", timeout=2)
    backend = True
except:
    backend = False

# Buildings data (matching backend)
BUILDINGS = [
    {"id":"baiterek_tower","name":"Baiterek Tower","lat":51.1283,"lon":71.4305,"status":"online","alerts":0},
    {"id":"presidential_palace","name":"Presidential Palace","lat":51.1247,"lon":71.4456,"status":"online","alerts":1},
    {"id":"nazarbayev_university","name":"Nazarbayev University","lat":51.0908,"lon":71.3980,"status":"warning","alerts":2},
    {"id":"expo_center","name":"EXPO Center","lat":51.0889,"lon":71.4137,"status":"online","alerts":0},
    {"id":"central_hospital","name":"Central Hospital","lat":51.1655,"lon":71.4212,"status":"online","alerts":0},
    {"id":"school_42","name":"School No. 42","lat":51.1472,"lon":71.4689,"status":"online","alerts":0},
]
building_dict = {b["id"]: b for b in BUILDINGS}

# Sidebar
with st.sidebar:
    st.header("📍 Building")
    names = [b["name"] for b in BUILDINGS]
    idx = [b["id"] for b in BUILDINGS].index(st.session_state.selected_building_id)
    sel_name = st.selectbox("Choose", names, index=idx, key="sidebar_building")
    for b in BUILDINGS:
        if b["name"] == sel_name:
            st.session_state.selected_building_id = b["id"]
            st.session_state.selected_building_name = b["name"]
    st.divider()
    if backend:
        st.success("🟢 Backend")
    else:
        st.warning("🟡 Demo mode")

bid = st.session_state.selected_building_id
bname = st.session_state.selected_building_name

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["🗺️ Map","📊 Telemetry","🚨 Alerts","🔍 AI Analysis"])

# --- MAP ---
with tab1:
    st.header("Astana Building Network")
    fig = go.Figure()
    for b in BUILDINGS:
        is_sel = b["id"] == bid
        color = "#ef4444" if is_sel else ("#10b981" if b["status"]=="online" else "#f59e0b")
        fig.add_trace(go.Scattermapbox(
            lat=[b["lat"]], lon=[b["lon"]], mode='markers+text',
            marker=dict(size=18 if is_sel else 12, color=color, symbol="star" if is_sel else "circle"),
            text=[b["name"]], textposition="top center",
            customdata=[[b["id"]]], name=b["name"],
            hovertemplate=f"<b>{b['name']}</b><br>Alerts: {b['alerts']}<extra></extra>"
        ))
    fig.update_layout(mapbox=dict(style="carto-positron", center=dict(lat=51.12,lon=71.43), zoom=11),
                      margin=dict(l=0,r=0,t=0,b=0), height=550, showlegend=False)
    clicked = st.plotly_chart(fig, use_container_width=True, on_select="rerun", key="map_select")
    if clicked and clicked.selection and clicked.selection.points:
        pt = clicked.selection.points[0]
        clicked_id = pt.get("customdata", [None])[0]
        if clicked_id and clicked_id in building_dict:
            st.session_state.selected_building_id = clicked_id
            st.session_state.selected_building_name = building_dict[clicked_id]["name"]
            st.rerun()

# --- TELEMETRY ---
with tab2:
    st.header(f"Telemetry — {bname}")
    times = pd.date_range(end=datetime.now(), periods=100, freq='15min')
    np.random.seed(hash(bid)%10000)
    sup = 45 + 3*np.sin(np.linspace(0,4*np.pi,100)) + np.random.normal(0,0.5,100)
    ret = 35 + 2*np.sin(np.linspace(0,4*np.pi,100)) + np.random.normal(0,0.3,100)
    flow = 50 + 8*np.sin(np.linspace(0,4*np.pi,100)) + np.random.normal(0,2,100)
    curr = 15 + 1.5*np.sin(np.linspace(0,4*np.pi,100)) + np.random.normal(0,0.3,100)
    fig = make_subplots(rows=2, cols=2, subplot_titles=("Supply Temp","Return Temp","Flow Rate","Pump Current"))
    fig.add_trace(go.Scatter(x=times, y=sup, line_color='red'), row=1,col=1)
    fig.add_trace(go.Scatter(x=times, y=ret, line_color='blue'), row=1,col=2)
    fig.add_trace(go.Scatter(x=times, y=flow, line_color='green'), row=2,col=1)
    fig.add_trace(go.Scatter(x=times, y=curr, line_color='orange'), row=2,col=2)
    fig.update_layout(height=500, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

# --- ALERTS ---
with tab3:
    st.header(f"Alerts — {bname}")
    st.metric("Active Alerts", building_dict[bid]["alerts"])
    st.markdown("🔴 **Valve malfunction** — 2h ago — Dispatch technician")

# --- AI ANALYSIS ---
with tab4:
    st.header("SHAP Explanation")
    st.bar_chart({"ΔT":0.35, "Supply Temp":0.28, "Pump Current":0.22, "Flow Rate":0.15})
    st.markdown(f"**{bname}**: Elevated ΔT and pump current indicate possible valve issue. Recommend inspection.")

# Auto-refresh
if st.checkbox("Auto-refresh"):
    time.sleep(10)
    st.rerun()