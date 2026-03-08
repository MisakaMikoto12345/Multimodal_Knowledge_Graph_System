"""Data management page — graph CRUD via natural language."""

import streamlit as st
import httpx
import os

st.set_page_config(page_title="图谱管理", page_icon="📊", layout="wide")

API_BASE = os.environ.get("API_BASE_URL", "http://localhost:8000")


def render():
    st.header("📊 图谱管理")

    tab_cmd, tab_search, tab_stats = st.tabs(
        ["🗣️ 自然语言操作", "🔍 图谱搜索", "📈 统计信息"]
    )

    with tab_cmd:
        st.subheader("用自然语言管理知识图谱")
        st.markdown(
            "示例指令:\n"
            '- "查看所有关于张三的信息"\n'
            '- "删除关于测试数据的所有记录"\n'
            '- "导出图谱统计"\n'
        )

        instruction = st.text_area("输入指令", height=100)
        group_ids_text = st.text_input("Group IDs（逗号分隔，可选）", value="")
        group_ids = [g.strip() for g in group_ids_text.split(",") if g.strip()] or None

        if st.button("执行", type="primary") and instruction:
            status = st.status("正在执行指令...", expanded=True)
            status.write("1/3 解析自然语言指令...")
            try:
                payload = {"instruction": instruction, "group_ids": group_ids}
                status.write("2/3 调用后端执行操作...")
                with httpx.Client(timeout=120.0, trust_env=False) as client:
                    resp = client.post(f"{API_BASE}/graph/command", json=payload)
                    resp.raise_for_status()
                    result = resp.json()

                status.write("3/3 操作完成，整理结果...")

                if result.get("success"):
                    status.update(label="指令执行成功", state="complete")
                    st.success(result.get("message", "操作成功"))
                else:
                    status.update(label="指令执行未成功", state="error")
                    st.warning(result.get("message", "操作未成功"))

                st.metric("影响的项目", result.get("affected_items", 0))

                if result.get("data"):
                    st.subheader("结果数据")
                    st.json(result["data"])

            except Exception as e:
                status.update(label="指令执行失败", state="error")
                st.error(f"执行失败: {e}")

    with tab_search:
        st.subheader("搜索图谱内容")
        search_query = st.text_input("搜索查询", key="mgmt_search")
        search_group = st.text_input("Group ID（可选）", key="mgmt_group")

        if st.button("搜索", key="btn_mgmt_search") and search_query:
            with st.spinner("正在搜索..."):
                try:
                    payload = {"query": search_query, "limit": 20}
                    if search_group:
                        payload["group_ids"] = [search_group]

                    with httpx.Client(timeout=60.0, trust_env=False) as client:
                        resp = client.post(f"{API_BASE}/search/", json=payload)
                        resp.raise_for_status()
                        data = resp.json()

                    results = data.get("results", [])
                    st.info(f"找到 {len(results)} 条结果")
                    for r in results:
                        with st.container():
                            st.markdown(f"**{r.get('fact', '')}**")
                            cols = st.columns(3)
                            cols[0].caption(f"UUID: {r.get('uuid', '')[:16]}...")
                            cols[1].caption(f"Valid: {r.get('valid_at', 'N/A')}")
                            cols[2].caption(f"Invalid: {r.get('invalid_at', 'N/A')}")
                            st.divider()

                except Exception as e:
                    st.error(f"搜索失败: {e}")

    with tab_stats:
        st.subheader("图谱统计信息")
        if st.button("刷新统计", key="btn_refresh_stats"):
            pass

        try:
            with httpx.Client(timeout=30.0, trust_env=False) as client:
                resp = client.get(f"{API_BASE}/graph/stats")
                if resp.status_code == 200:
                    stats = resp.json()
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("🔵 实体节点", stats.get("nodes", 0))
                    col2.metric("🔗 关系边", stats.get("edges", 0))
                    col3.metric("📄 Episodes", stats.get("episodes", 0))
                    col4.metric("🏘️ 社区", stats.get("communities", 0))
                else:
                    st.warning("无法获取统计信息")
        except Exception:
            st.warning("API 未连接，请确保后端服务正在运行")


render()
