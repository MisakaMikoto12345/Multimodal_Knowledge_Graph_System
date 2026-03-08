"""Graph visualization page — link to Neo4j Browser + stats."""

import streamlit as st
import httpx
import os

st.set_page_config(page_title="图谱可视化", page_icon="🕸️", layout="wide")

API_BASE = os.environ.get("API_BASE_URL", "http://localhost:8000")
NEO4J_BROWSER_URL = os.environ.get("NEO4J_BROWSER_URL", "http://localhost:7474/browser/")


def render():
    st.header("🕸️ 图谱可视化")

    st.markdown(f'### [🔗 打开 Neo4j Browser]({NEO4J_BROWSER_URL})')
    st.caption(
        "点击上方链接，在新标签页中打开 Neo4j Browser，"
        "可直接编写 Cypher 查询、拖拽节点、展开关系。"
    )

    st.markdown("---")
    st.subheader("📊 图谱统计")
    try:
        with httpx.Client(timeout=30.0, trust_env=False) as client:
            resp = client.get(f"{API_BASE}/graph/stats")
            if resp.status_code == 200:
                stats = resp.json()
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("实体节点", stats.get("nodes", 0))
                c2.metric("关系边", stats.get("edges", 0))
                c3.metric("Episodes", stats.get("episodes", 0))
                c4.metric("社区", stats.get("communities", 0))
    except Exception:
        st.caption("无法获取统计信息")


render()
