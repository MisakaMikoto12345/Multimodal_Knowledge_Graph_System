"""Streamlit application entry point."""

import streamlit as st

st.set_page_config(
    page_title="多模态知识图谱系统",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🕸️ 多模态知识图谱系统")
st.markdown("---")

st.markdown(
    """
    欢迎使用 **多模态知识图谱系统**！请从左侧导航栏选择功能页面：

    | 页面 | 功能 |
    |------|------|
    | 💬 **对话问答** | 基于知识图谱的智能问答 |
    | 🏗️ **图谱构建** | 上传多模态文件或输入文本，构建知识图谱 |
    | 🕸️ **图谱可视化** | 查看图谱统计，跳转 Neo4j Browser 交互式探索 |
    | 📊 **图谱管理** | 自然语言操作、搜索图谱、统计信息 |
    """
)
