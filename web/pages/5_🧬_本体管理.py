"""Ontology / Schema management page."""

import streamlit as st
import httpx
import os
import json

st.set_page_config(page_title="本体管理", page_icon="🧬", layout="wide")
API_BASE = os.environ.get("API_BASE_URL", "http://localhost:8000")


def _api(method, path, **kwargs):
    with httpx.Client(timeout=60.0, trust_env=False) as c:
        resp = getattr(c, method)(f"{API_BASE}{path}", **kwargs)
        resp.raise_for_status()
        return resp.json()


def render():
    st.header("🧬 本体 / 模式管理")

    tab_list, tab_create, tab_entity, tab_edge, tab_synonym = st.tabs(
        ["📋 查看模式", "➕ 创建模式", "🏷️ 实体类型", "🔗 关系类型", "🔄 同义词映射"]
    )

    with tab_list:
        st.subheader("已有模式列表")
        try:
            schemas = _api("get", "/ontology/schemas")
            if schemas:
                for name in schemas:
                    with st.expander(f"📄 {name}"):
                        try:
                            detail = _api("get", f"/ontology/schemas/{name}")
                            st.json(detail)
                            if st.button(f"同步到 Neo4j", key=f"sync_{name}"):
                                _api("post", f"/ontology/schemas/{name}/sync")
                                st.success(f"已同步 '{name}' 到 Neo4j")
                            if st.button(f"删除", key=f"del_{name}", type="secondary"):
                                _api("delete", f"/ontology/schemas/{name}")
                                st.rerun()
                        except Exception as e:
                            st.error(f"加载失败: {e}")
            else:
                st.info("暂无模式定义，请先创建")
        except Exception:
            st.warning("API 未连接")

    with tab_create:
        st.subheader("创建新模式")
        name = st.text_input("模式名称", value="", key="new_schema_name")
        desc = st.text_area("描述", value="", key="new_schema_desc")
        version = st.text_input("版本号", value="1.0.0", key="new_schema_ver")
        if st.button("创建模式", type="primary") and name:
            try:
                result = _api("post", "/ontology/schemas",
                              json={"name": name, "description": desc, "version": version})
                st.success(f"模式 '{name}' 创建成功")
                st.json(result)
            except Exception as e:
                st.error(f"创建失败: {e}")

    with tab_entity:
        st.subheader("添加实体类型")
        schema_name = st.text_input("所属模式", value="default", key="et_schema")
        et_name = st.text_input("实体类型名称", key="et_name")
        et_display = st.text_input("显示名称", key="et_display")
        et_desc = st.text_area("描述", key="et_desc", height=80)
        et_parent = st.text_input("父类型（可选）", key="et_parent")
        et_aliases = st.text_input("别名（逗号分隔）", key="et_aliases")
        et_props_raw = st.text_area(
            "属性定义（JSON）",
            value='{"name": {"data_type": "str", "required": true}}',
            key="et_props", height=100,
        )

        if st.button("添加实体类型", type="primary", key="btn_add_et") and et_name:
            try:
                props = json.loads(et_props_raw) if et_props_raw.strip() else None
                aliases = [a.strip() for a in et_aliases.split(",") if a.strip()] if et_aliases else None
                payload = {
                    "schema_name": schema_name, "name": et_name,
                    "display_name": et_display, "description": et_desc,
                    "parent_type": et_parent or None, "properties": props, "aliases": aliases,
                }
                result = _api("post", "/ontology/entity-types", json=payload)
                st.success(f"实体类型 '{et_name}' 添加成功")
                st.json(result)
            except Exception as e:
                st.error(f"添加失败: {e}")

    with tab_edge:
        st.subheader("添加关系类型")
        schema_name_e = st.text_input("所属模式", value="default", key="rt_schema")
        rt_name = st.text_input("关系类型名称", key="rt_name")
        rt_display = st.text_input("显示名称", key="rt_display")
        rt_desc = st.text_area("描述", key="rt_desc", height=80)
        rt_source = st.text_input("允许的源实体类型（逗号分隔）", key="rt_source")
        rt_target = st.text_input("允许的目标实体类型（逗号分隔）", key="rt_target")
        rt_card = st.selectbox("基数", ["many-to-many", "one-to-many", "one-to-one"], key="rt_card")
        rt_aliases = st.text_input("别名（逗号分隔）", key="rt_aliases")

        if st.button("添加关系类型", type="primary", key="btn_add_rt") and rt_name:
            try:
                src_types = [s.strip() for s in rt_source.split(",") if s.strip()] if rt_source else None
                tgt_types = [s.strip() for s in rt_target.split(",") if s.strip()] if rt_target else None
                aliases = [a.strip() for a in rt_aliases.split(",") if a.strip()] if rt_aliases else None
                payload = {
                    "schema_name": schema_name_e, "name": rt_name,
                    "display_name": rt_display, "description": rt_desc,
                    "source_entity_types": src_types, "target_entity_types": tgt_types,
                    "cardinality": rt_card, "aliases": aliases,
                }
                result = _api("post", "/ontology/edge-types", json=payload)
                st.success(f"关系类型 '{rt_name}' 添加成功")
                st.json(result)
            except Exception as e:
                st.error(f"添加失败: {e}")

    with tab_synonym:
        st.subheader("同义词 / 别名映射")
        syn_schema = st.text_input("所属模式", value="default", key="syn_schema")
        syn_alias = st.text_input("别名 / 同义词", key="syn_alias")
        syn_canonical = st.text_input("规范名称", key="syn_canonical")
        if st.button("添加同义词", type="primary", key="btn_add_syn") and syn_alias and syn_canonical:
            try:
                _api("post", "/ontology/synonyms",
                     json={"schema_name": syn_schema, "alias": syn_alias, "canonical": syn_canonical})
                st.success(f"已添加映射: '{syn_alias}' → '{syn_canonical}'")
            except Exception as e:
                st.error(f"添加失败: {e}")


render()
