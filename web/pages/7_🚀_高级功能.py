"""Advanced features page — export, reasoning, changelog, expiration, scheduler."""

import streamlit as st
import httpx
import os

st.set_page_config(page_title="高级功能", page_icon="🚀", layout="wide")
API_BASE = os.environ.get("API_BASE_URL", "http://localhost:8000")


def render():
    st.header("🚀 高级功能")

    tab_export, tab_reason, tab_changelog, tab_expire, tab_sched, tab_entity = st.tabs(
        ["📤 图谱导出", "🧠 图推理", "📝 变更日志", "⏰ 自动过期", "⚙️ 定时任务", "🔍 实体操作"]
    )

    # ---- Export ----
    with tab_export:
        st.subheader("导出图谱为标准格式")
        fmt = st.selectbox("导出格式", ["rdf_xml", "turtle", "json_ld"], key="exp_fmt")
        exp_groups = st.text_input("Group IDs（逗号分隔，可选）", key="exp_groups")
        gids = [g.strip() for g in exp_groups.split(",") if g.strip()] or None

        if st.button("导出", type="primary", key="btn_export"):
            with st.spinner("正在导出..."):
                try:
                    with httpx.Client(timeout=120.0, trust_env=False) as client:
                        resp = client.post(
                            f"{API_BASE}/advanced/export",
                            json={"format": fmt, "group_ids": gids},
                        )
                        resp.raise_for_status()
                        data = resp.json()
                    st.success(f"导出完成（{fmt}）")
                    content = data.get("content", "")
                    st.text_area("导出内容预览", content[:5000], height=400)
                    ext_map = {"rdf_xml": "rdf", "turtle": "ttl", "json_ld": "jsonld"}
                    st.download_button(
                        "下载文件",
                        content,
                        file_name=f"knowledge_graph.{ext_map.get(fmt, 'txt')}",
                        mime="text/plain",
                    )
                except Exception as e:
                    st.error(f"导出失败: {e}")

    # ---- Reasoning ----
    with tab_reason:
        st.subheader("图推理")

        reason_mode = st.radio("推理模式", ["路径查找", "推理规则", "共同邻居"], key="reason_mode")

        if reason_mode == "路径查找":
            src = st.text_input("起始实体", key="path_src")
            tgt = st.text_input("目标实体", key="path_tgt")
            depth = st.slider("最大深度", 1, 8, 4, key="path_depth")
            if st.button("查找路径", type="primary", key="btn_path") and src and tgt:
                with st.spinner("搜索中..."):
                    try:
                        with httpx.Client(timeout=60.0, trust_env=False) as client:
                            resp = client.post(
                                f"{API_BASE}/advanced/reasoning/paths",
                                json={"source": src, "target": tgt, "max_depth": depth},
                            )
                            resp.raise_for_status()
                            data = resp.json()
                        paths = data.get("paths", [])
                        st.info(f"找到 {len(paths)} 条路径")
                        for i, path in enumerate(paths):
                            with st.expander(f"路径 {i + 1}"):
                                for step in path:
                                    if step.get("type") == "node":
                                        st.write(f"🔵 **{step.get('name', '')}**")
                                    else:
                                        st.write(f"  ➡️ _{step.get('name', '')}_ : {step.get('fact', '')}")
                    except Exception as e:
                        st.error(f"查找失败: {e}")

        elif reason_mode == "推理规则":
            if st.button("查看内置规则", key="btn_rules"):
                try:
                    with httpx.Client(timeout=30.0, trust_env=False) as client:
                        resp = client.get(f"{API_BASE}/advanced/reasoning/rules")
                        resp.raise_for_status()
                        rules = resp.json()
                    for r in rules:
                        with st.expander(f"📐 {r['name']}"):
                            st.write(r.get("description", ""))
                            st.code(r.get("pattern_cypher", ""), language="cypher")
                except Exception as e:
                    st.error(f"获取规则失败: {e}")

            dry_run = st.checkbox("仅预览（不写入）", value=True, key="infer_dry")
            if st.button("执行推理", type="primary", key="btn_infer"):
                with st.spinner("推理中..."):
                    try:
                        with httpx.Client(timeout=120.0, trust_env=False) as client:
                            resp = client.post(
                                f"{API_BASE}/advanced/reasoning/inference",
                                json={"dry_run": dry_run},
                            )
                            resp.raise_for_status()
                            results = resp.json()
                        for r in results:
                            st.write(f"**{r['rule_name']}**: 发现 {r['count']} 条可推理关系")
                    except Exception as e:
                        st.error(f"推理失败: {e}")

        else:
            nb_name = st.text_input("实体名称", key="nb_entity")
            if st.button("查找共同邻居", type="primary", key="btn_nb") and nb_name:
                try:
                    with httpx.Client(timeout=60.0, trust_env=False) as client:
                        resp = client.post(
                            f"{API_BASE}/advanced/reasoning/neighbors",
                            params={"entity_name": nb_name},
                        )
                        resp.raise_for_status()
                        data = resp.json()
                    for item in data.get("results", []):
                        st.write(
                            f"- **{item.get('name', '')}** — "
                            f"共享 {item.get('shared', 0)} 个邻居: {item.get('shared_names', [])}"
                        )
                except Exception as e:
                    st.error(f"查找失败: {e}")

    # ---- Change Log ----
    with tab_changelog:
        st.subheader("知识变更日志")
        cl_uuid = st.text_input("按 UUID 过滤", key="cl_uuid")
        cl_group = st.text_input("按 Group ID 过滤", key="cl_group")
        cl_action = st.selectbox("按操作过滤", ["", "create", "update", "delete", "merge", "expire"], key="cl_action")
        cl_limit = st.number_input("返回条数", value=50, min_value=1, max_value=500, key="cl_limit")

        if st.button("查询日志", type="primary", key="btn_cl"):
            try:
                payload = {"limit": cl_limit}
                if cl_uuid:
                    payload["item_uuid"] = cl_uuid
                if cl_group:
                    payload["group_id"] = cl_group
                if cl_action:
                    payload["action"] = cl_action
                with httpx.Client(timeout=60.0, trust_env=False) as client:
                    resp = client.post(f"{API_BASE}/advanced/changelog/query", json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                entries = data.get("entries", [])
                st.info(f"找到 {len(entries)} 条日志")
                for entry in entries:
                    action_icon = {
                        "create": "🟢", "update": "🟡", "delete": "🔴",
                        "merge": "🔵", "expire": "⚫",
                    }.get(entry.get("action", ""), "⚪")
                    st.write(
                        f"{action_icon} [{entry.get('timestamp', '')}] "
                        f"**{entry.get('action', '')}** {entry.get('item_type', '')} "
                        f"`{entry.get('item_name', '') or entry.get('item_uuid', '')[:12]}`"
                    )
            except Exception as e:
                st.error(f"查询失败: {e}")

    # ---- Expiration ----
    with tab_expire:
        st.subheader("自动过期管理")

        if st.button("查看当前策略", key="btn_exp_list"):
            try:
                with httpx.Client(timeout=30.0, trust_env=False) as client:
                    resp = client.get(f"{API_BASE}/advanced/expiration/policies")
                    resp.raise_for_status()
                    policies = resp.json()
                for p in policies:
                    with st.expander(f"📋 {p['name']} — TTL {p['ttl_days']} 天"):
                        st.json(p)
            except Exception as e:
                st.error(f"获取策略失败: {e}")

        st.divider()
        exp_dry = st.checkbox("仅预览", value=True, key="exp_dry")
        if st.button("执行过期检查", type="primary", key="btn_exp_run"):
            with st.spinner("执行中..."):
                try:
                    with httpx.Client(timeout=120.0, trust_env=False) as client:
                        resp = client.post(
                            f"{API_BASE}/advanced/expiration/run",
                            json={"dry_run": exp_dry},
                        )
                        resp.raise_for_status()
                        data = resp.json()
                    for r in data.get("results", []):
                        st.write(
                            f"**{r['policy_name']}**: 检查 {r['edges_checked']} 条边, "
                            f"{'将' if exp_dry else '已'}过期 {r['edges_expired']} 条"
                        )
                except Exception as e:
                    st.error(f"执行失败: {e}")

    # ---- Scheduler ----
    with tab_sched:
        st.subheader("定时任务管理")

        if st.button("刷新任务列表", key="btn_sched_refresh"):
            pass

        try:
            with httpx.Client(timeout=30.0, trust_env=False) as client:
                resp = client.get(f"{API_BASE}/advanced/scheduler/tasks")
                if resp.status_code == 200:
                    tasks = resp.json()
                    for t in tasks:
                        enabled = "✅" if t.get("enabled") else "❌"
                        st.write(
                            f"{enabled} **{t['name']}** — 间隔 {t['interval_seconds']}s | "
                            f"已运行 {t.get('run_count', 0)} 次 | "
                            f"上次运行: {t.get('last_run', 'N/A')}"
                        )
                        if t.get("last_error"):
                            st.warning(f"最后错误: {t['last_error']}")
                        if st.button(f"立即执行 {t['name']}", key=f"run_{t['name']}"):
                            try:
                                with httpx.Client(timeout=120.0, trust_env=False) as c2:
                                    r2 = c2.post(
                                        f"{API_BASE}/advanced/scheduler/run",
                                        json={"task_name": t["name"]},
                                    )
                                    r2.raise_for_status()
                                    st.success(f"任务 '{t['name']}' 执行完成")
                            except Exception as e:
                                st.error(f"执行失败: {e}")
        except Exception:
            st.warning("API 未连接")

    # ---- Entity Operations ----
    with tab_entity:
        st.subheader("实体消歧与对齐")

        entity_mode = st.radio("操作模式", ["实体消歧", "跨源对齐", "多语言别名"], key="entity_mode")

        if entity_mode == "实体消歧":
            mention = st.text_input("实体提及", key="dis_mention")
            context = st.text_area("上下文", key="dis_context", height=100)
            if st.button("消歧", type="primary", key="btn_dis") and mention:
                with st.spinner("正在消歧..."):
                    try:
                        with httpx.Client(timeout=60.0, trust_env=False) as client:
                            resp = client.post(
                                f"{API_BASE}/advanced/entity/disambiguate",
                                json={"mention": mention, "context": context, "candidates": []},
                            )
                            resp.raise_for_status()
                            result = resp.json()
                        st.json(result)
                    except Exception as e:
                        st.error(f"消歧失败: {e}")

        elif entity_mode == "跨源对齐":
            align_groups = st.text_input("Group IDs（逗号分隔）", key="align_groups")
            threshold = st.slider("相似度阈值", 0.5, 1.0, 0.85, key="align_thresh")
            st.markdown("**写回策略（可选）**")
            writeback = st.checkbox("对齐后写回 SAME_AS_CANDIDATE 关系", value=False, key="align_writeback")
            writeback_dry = st.checkbox("写回 Dry Run（仅预估）", value=True, key="align_writeback_dry")
            min_conf = st.slider("写回最小置信度", 0.5, 1.0, 0.9, key="align_writeback_conf")
            require_verified = st.checkbox("仅写回 LLM 校验通过项", value=True, key="align_require_verified")

            gids = [g.strip() for g in align_groups.split(",") if g.strip()]
            if st.button("开始对齐", type="primary", key="btn_align") and gids:
                with st.spinner("正在跨源对齐..."):
                    try:
                        with httpx.Client(timeout=120.0, trust_env=False) as client:
                            resp = client.post(
                                f"{API_BASE}/advanced/entity/align",
                                json={
                                    "group_ids": gids,
                                    "similarity_threshold": threshold,
                                    "writeback": writeback,
                                    "writeback_dry_run": writeback_dry,
                                    "writeback_min_confidence": min_conf,
                                    "require_llm_verified": require_verified,
                                },
                            )
                            resp.raise_for_status()
                            data = resp.json()
                        proposals = data.get("proposals", [])
                        st.info(f"发现 {len(proposals)} 组对齐候选")
                        wb = data.get("writeback")
                        if wb is not None:
                            st.success(
                                f"写回结果: selected={wb.get('selected', 0)}, "
                                f"written={wb.get('written', 0)}, dry_run={wb.get('dry_run', True)}"
                            )
                        for p in proposals:
                            st.write(
                                f"- **{p.get('source_name', '')}** ({p.get('source_group', '')}) "
                                f"↔ **{p.get('target_name', '')}** ({p.get('target_group', '')}) "
                                f"— 置信度 {p.get('confidence', 0):.2f}"
                            )
                    except Exception as e:
                        st.error(f"对齐失败: {e}")

        else:
            alias_name = st.text_input("实体名称", key="alias_name")
            if st.button("生成多语言别名", type="primary", key="btn_alias") and alias_name:
                with st.spinner("生成中..."):
                    try:
                        with httpx.Client(timeout=60.0, trust_env=False) as client:
                            resp = client.post(
                                f"{API_BASE}/advanced/entity/multilingual-aliases",
                                params={"entity_name": alias_name},
                            )
                            resp.raise_for_status()
                            result = resp.json()
                        st.json(result)
                    except Exception as e:
                        st.error(f"生成失败: {e}")


render()
