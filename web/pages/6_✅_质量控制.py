"""Quality control and validation dashboard."""

import streamlit as st
import httpx
import os

st.set_page_config(page_title="质量控制", page_icon="✅", layout="wide")
API_BASE = os.environ.get("API_BASE_URL", "http://localhost:8000")


def render():
    st.header("✅ 图谱质量控制")

    tab_check, tab_fix = st.tabs(["🔍 质量检测", "🔧 问题修复"])

    with tab_check:
        st.subheader("运行质量检查")
        group_ids_text = st.text_input("Group IDs（逗号分隔，留空检查全部）", key="qc_groups")
        group_ids = [g.strip() for g in group_ids_text.split(",") if g.strip()] or None

        if st.button("开始检测", type="primary", key="btn_qc"):
            status = st.status("正在运行质量检查...", expanded=True)
            try:
                with httpx.Client(timeout=120.0, trust_env=False) as client:
                    resp = client.post(f"{API_BASE}/quality/check",
                                       json={"group_ids": group_ids})
                    resp.raise_for_status()
                    report = resp.json()

                status.update(label="质量检查完成", state="complete")

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("质量评分", f"{report['quality_score']:.1%}")
                col2.metric("🔴 错误", report["errors"])
                col3.metric("🟡 警告", report["warnings"])
                col4.metric("🔵 提示", report["info"])

                st.divider()

                col_n, col_e, col_ep = st.columns(3)
                col_n.metric("实体节点", report["total_nodes"])
                col_e.metric("关系边", report["total_edges"])
                col_ep.metric("Episodes", report["total_episodes"])

                if report.get("by_type"):
                    st.subheader("问题分布")
                    for issue_type, count in report["by_type"].items():
                        st.write(f"- **{issue_type}**: {count} 个")

                issues = report.get("issues", [])
                if issues:
                    st.subheader(f"问题详情（共 {len(issues)} 条）")
                    for i, issue in enumerate(issues[:50]):
                        severity_icon = {"error": "🔴", "warning": "🟡", "info": "🔵"}.get(
                            issue["severity"], "⚪"
                        )
                        with st.expander(
                            f"{severity_icon} [{issue['issue_type']}] {issue['description'][:80]}"
                        ):
                            st.write(f"**类型**: {issue['issue_type']}")
                            st.write(f"**严重性**: {issue['severity']}")
                            if issue.get("entity_name"):
                                st.write(f"**实体**: {issue['entity_name']}")
                            if issue.get("entity_uuid"):
                                st.write(f"**UUID**: {issue['entity_uuid']}")
                            st.write(f"**描述**: {issue['description']}")
                            st.write(f"**建议**: {issue['suggestion']}")
                else:
                    st.success("未发现质量问题！")

            except Exception as e:
                status.update(label="质量检查失败", state="error")
                st.error(f"检查失败: {e}")

    with tab_fix:
        st.subheader("问题修复")

        fix_groups = st.text_input("Group IDs（逗号分隔，可选）", key="fix_groups")
        fix_gids = [g.strip() for g in fix_groups.split(",") if g.strip()] or None

        st.markdown("**1) 修复孤立节点**")
        st.caption("孤立节点是指没有任何关系的实体节点。")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("预览孤立节点修复（Dry Run）", key="btn_fix_dry"):
                try:
                    with httpx.Client(timeout=60.0, trust_env=False) as client:
                        resp = client.post(
                            f"{API_BASE}/quality/fix-orphans",
                            json={"group_ids": fix_gids, "dry_run": True},
                        )
                        resp.raise_for_status()
                        result = resp.json()
                    st.info(f"预览结果: 将影响 {result['affected_count']} 个孤立节点")
                except Exception as e:
                    st.error(f"预览失败: {e}")

        with col2:
            if st.button("执行孤立节点清理", key="btn_fix_exec", type="primary"):
                try:
                    with httpx.Client(timeout=60.0, trust_env=False) as client:
                        resp = client.post(
                            f"{API_BASE}/quality/fix-orphans",
                            json={"group_ids": fix_gids, "dry_run": False},
                        )
                        resp.raise_for_status()
                        result = resp.json()
                    st.success(f"已删除 {result['affected_count']} 个孤立节点")
                except Exception as e:
                    st.error(f"清理失败: {e}")

        st.markdown("---")
        st.markdown("**2) 自动补全缺失摘要**")
        st.caption("为 summary 为空的实体，自动从其关联事实生成摘要（可先 Dry Run 预览）。")
        col3, col4 = st.columns(2)
        with col3:
            if st.button("预览摘要补全（Dry Run）", key="btn_fix_summary_dry"):
                try:
                    with httpx.Client(timeout=60.0, trust_env=False) as client:
                        resp = client.post(
                            f"{API_BASE}/quality/fix-summaries",
                            json={"group_ids": fix_gids, "dry_run": True},
                        )
                        resp.raise_for_status()
                        result = resp.json()
                    st.info(f"预览结果: 将影响 {result['affected_count']} 个实体摘要")
                except Exception as e:
                    st.error(f"预览失败: {e}")

        with col4:
            if st.button("执行摘要补全", key="btn_fix_summary_exec", type="primary"):
                try:
                    with httpx.Client(timeout=60.0, trust_env=False) as client:
                        resp = client.post(
                            f"{API_BASE}/quality/fix-summaries",
                            json={"group_ids": fix_gids, "dry_run": False},
                        )
                        resp.raise_for_status()
                        result = resp.json()
                    st.success(f"已更新 {result['affected_count']} 个实体摘要")
                except Exception as e:
                    st.error(f"执行失败: {e}")


render()
