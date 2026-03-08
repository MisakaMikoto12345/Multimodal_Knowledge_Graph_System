"""Graph building page — multimodal tabs for building knowledge graphs."""

import json
import streamlit as st
import httpx
import os

st.set_page_config(page_title="图谱构建", page_icon="🏗️", layout="wide")

API_BASE = os.environ.get("API_BASE_URL", "http://localhost:8000")


def _consume_sse_stream(response, progress_bar, log_container, status_widget):
    """Read an SSE event stream and update Streamlit widgets in real time.

    Returns the final result dict from the 'complete' event, or None.
    """
    logs: list[str] = []
    final_result: dict | None = None

    for line in response.iter_lines():
        if not line or not line.startswith('data: '):
            continue
        try:
            event = json.loads(line[6:])
        except json.JSONDecodeError:
            continue

        etype = event.get('type', '')
        message = event.get('message', '')
        progress = event.get('progress')

        if progress is not None:
            progress_bar.progress(
                min(1.0, max(0.0, float(progress))),
                text=message,
            )

        if etype == 'log':
            logs.append(f'[LOG] {message}')
            log_container.code('\n'.join(logs), language='text')
        elif etype == 'chunk_start':
            ci = event.get('chunk_index', '?')
            tc = event.get('total_chunks', '?')
            logs.append(f'[>>>] 文本块 {ci}/{tc} 开始处理...')
            log_container.code('\n'.join(logs), language='text')
            status_widget.update(label=f'正在处理文本块 {ci}/{tc}...', state='running')
        elif etype == 'chunk_done':
            logs.append(f'[OK ] {message}')
            log_container.code('\n'.join(logs), language='text')
        elif etype == 'chunk_error':
            logs.append(f'[ERR] {message}')
            log_container.code('\n'.join(logs), language='text')
        elif etype == 'error':
            logs.append(f'[ERR] {message}')
            log_container.code('\n'.join(logs), language='text')
        elif etype == 'complete':
            final_result = event.get('result', {})
            logs.append('[DONE] 构建流程结束')
            log_container.code('\n'.join(logs), language='text')

    return final_result

_FILE_TYPES = {
    "image": ["jpg", "jpeg", "png", "gif", "bmp", "webp"],
    "audio": ["mp3", "wav", "m4a", "flac", "ogg"],
    "video": ["mp4", "avi", "mkv", "mov", "webm"],
    "mixed": [
        "txt", "md", "pdf", "docx",
        "jpg", "jpeg", "png", "gif", "bmp", "webp",
        "mp3", "wav", "m4a", "flac", "ogg",
        "mp4", "avi", "mkv", "mov", "webm",
    ],
}


def _render_http_error(prefix: str, err: Exception):
    if isinstance(err, httpx.HTTPStatusError):
        response_text = ''
        try:
            response_text = err.response.text
        except Exception:
            response_text = ''
        detail = response_text[:1200] if response_text else str(err)
        st.error(f'❌ {prefix}: HTTP {err.response.status_code}')
        if detail:
            st.code(detail, language='text')
    else:
        st.error(f'❌ {prefix}: {err}')


_METHOD_LABELS = {
    'exact': ('精确匹配', '🟢'),
    'fuzzy': ('模糊匹配 (MinHash/Jaccard)', '🟡'),
    'embedding': ('语义向量匹配', '🔵'),
    'llm': ('LLM 判定', '🟣'),
    'new': ('新实体', '⚪'),
}


def _render_dedup_panel(dedup_items: list[dict], alignment_items: list[dict]):
    """Render the entity disambiguation & alignment visualisation panel."""
    if not dedup_items and not alignment_items:
        return

    with st.expander('🔍 实体消歧与对齐详情', expanded=True):
        if dedup_items:
            total = len(dedup_items)
            duplicates = [d for d in dedup_items if d.get('is_duplicate')]
            new_entities = [d for d in dedup_items if not d.get('is_duplicate')]
            dup_count = len(duplicates)

            # ── summary metrics ──
            m1, m2, m3, m4 = st.columns(4)
            m1.metric('提取实体总数', total)
            m2.metric('合并 (去重)', dup_count)
            m3.metric('新增实体', len(new_entities))
            m4.metric('去重率', f'{dup_count / total * 100:.1f}%' if total else '0%')

            # ── method breakdown ──
            from collections import Counter
            method_counts = Counter(d.get('method', 'new') for d in dedup_items)
            st.markdown('**消歧方法分布**')
            cols = st.columns(len(_METHOD_LABELS))
            for col, (method, (label, icon)) in zip(cols, _METHOD_LABELS.items()):
                cnt = method_counts.get(method, 0)
                col.markdown(f'{icon} **{label}**')
                col.markdown(f'&nbsp;&nbsp;&nbsp;{cnt} 个')

            # ── duplicate table ──
            if duplicates:
                st.markdown('**合并详情（重复实体 → 已有实体）**')
                rows = []
                for d in duplicates:
                    method = d.get('method', '')
                    label, icon = _METHOD_LABELS.get(method, (method, ''))
                    rows.append({
                        '提取名称': d.get('extracted_name', ''),
                        '合并到': d.get('resolved_name', ''),
                        '方法': f'{icon} {label}',
                        '置信度': f"{d.get('confidence', 0):.2%}",
                        '文本块': d.get('chunk_index', ''),
                    })
                st.dataframe(rows, use_container_width=True, hide_index=True)
            else:
                st.info('本次构建未检测到重复实体')

        if alignment_items:
            st.markdown('---')
            st.markdown('**跨组实体对齐候选**')
            align_rows = []
            for p in alignment_items:
                align_rows.append({
                    '源实体': p.get('source_name', ''),
                    '源组': p.get('source_group', ''),
                    '目标实体': p.get('target_name', ''),
                    '目标组': p.get('target_group', ''),
                    '置信度': f"{p.get('confidence', 0):.2%}",
                    '原因': p.get('reason', ''),
                })
            st.dataframe(align_rows, use_container_width=True, hide_index=True)


def _render_build_report(result: dict):
    st.markdown('---')
    st.subheader('📡 构建过程可观测面板')

    total_chunks = int(result.get('total_chunks', 0) or 0)
    episodes_created = int(result.get('episodes_created', 0) or 0)
    progress = 0.0 if total_chunks <= 0 else min(1.0, episodes_created / total_chunks)
    st.progress(progress, text=f'构建进度: {episodes_created}/{total_chunks} chunks')

    logs = result.get('processing_logs', []) or []
    with st.expander('🖥️ 后台处理日志', expanded=True):
        if logs:
            st.code('\n'.join(logs), language='text')
        else:
            st.caption('暂无处理日志')

    previews = result.get('processed_text_previews', []) or []
    with st.expander('🔄 多模态数据转文本预览', expanded=False):
        if not previews:
            st.caption('暂无转换预览')
        for i, item in enumerate(previews, start=1):
            st.markdown(
                f"**{i}. {item.get('source_name', 'unknown')}** "
                f"（{item.get('source_type', 'unknown')}，{item.get('text_length', 0)} 字符）"
            )
            preview = (item.get('text_preview', '') or '').strip()
            st.text_area(
                f'文本预览 #{i}',
                value=preview,
                height=120,
                key=f'preview_{i}_{item.get("source_name", "unknown")}',
            )

    # ── 消歧与对齐面板 ──
    dedup_items = result.get('dedup_summary', []) or []
    alignment_items = result.get('alignment_proposals', []) or []
    _render_dedup_panel(dedup_items, alignment_items)

    details = result.get('chunk_details', []) or []
    with st.expander('🧠 每个文本块构建出的图谱信息', expanded=False):
        if not details:
            st.caption('暂无分块明细')
        for idx, d in enumerate(details, start=1):
            status = d.get('status', 'unknown')
            title = (
                f"{idx}. {d.get('episode_name', 'N/A')} | "
                f"chunk={d.get('chunk_index', 'N/A')} | status={status}"
            )
            with st.container():
                st.markdown(f'**{title}**')
                st.caption(f"来源: {d.get('source_name', '')} ({d.get('source_type', '')})")
                st.caption(f"Chunk 长度: {d.get('chunk_length', 0)} 字符")
                st.text_area(
                    f'Chunk 预览 #{idx}',
                    value=d.get('chunk_preview', '') or '',
                    height=90,
                    key=f'chunk_{idx}_{d.get("chunk_index", 0)}',
                )

                if status == 'success':
                    st.success(
                        f"提取成功：实体 {d.get('nodes_count', 0)} 个，关系 {d.get('edges_count', 0)} 条"
                    )
                    nodes = d.get('extracted_nodes', []) or []
                    edges = d.get('extracted_edges', []) or []
                    if nodes:
                        st.markdown('**实体（Nodes）**')
                        st.write(', '.join([n for n in nodes if n][:20]))
                    if edges:
                        st.markdown('**关系（Edges / Facts）**')
                        for e in edges[:10]:
                            st.markdown(f'- {e}')
                else:
                    st.error(f"构建失败：{d.get('error', '未知错误')}")


def _fetch_schemas() -> tuple[list[str], bool]:
    """Fetch available ontology schema names from API. Returns (names, api_reachable)."""
    try:
        with httpx.Client(timeout=10.0, trust_env=False) as client:
            resp = client.get(f"{API_BASE}/ontology/schemas")
            resp.raise_for_status()
            return resp.json(), True
    except Exception:
        return [], False


def _schema_selector(tab_key: str) -> str:
    """Render an ontology schema selector, return selected schema_name or empty string."""
    schemas, api_ok = _fetch_schemas()

    with st.expander("🧬 本体约束（可选，指定实体/关系类型）", expanded=bool(schemas)):
        if not api_ok:
            st.warning("⚠️ 无法连接后端 API，本体约束不可用。请确认后端已启动。")
            return ""

        if not schemas:
            st.info("当前没有可用的本体 Schema。请先到 **🧬 本体管理** 页面创建 Schema 并定义实体类型和关系类型，即可在此处选择使用。")
            return ""

        options = ["（不使用本体约束）"] + schemas
        selected = st.selectbox(
            "选择本体 Schema",
            options,
            index=0,
            key=f"schema_{tab_key}",
            help="选择一个本体 Schema 后，图谱构建时将按本体定义的实体类型和关系类型进行约束提取",
        )
        if selected and selected != "（不使用本体约束）":
            try:
                with httpx.Client(timeout=10.0, trust_env=False) as client:
                    resp = client.get(f"{API_BASE}/ontology/schemas/{selected}")
                    resp.raise_for_status()
                    schema_info = resp.json()
                entity_types = list(schema_info.get("entity_types", {}).keys())
                edge_types = list(schema_info.get("edge_types", {}).keys())
                st.success(f"✅ 将使用本体 **{selected}** 约束图谱构建")
                if entity_types:
                    st.caption(f"实体类型: {', '.join(entity_types)}")
                if edge_types:
                    st.caption(f"关系类型: {', '.join(edge_types)}")
                if not entity_types and not edge_types:
                    st.caption("⚠️ 该 Schema 尚未定义任何实体或关系类型，请先到本体管理页面添加。")
            except Exception:
                st.success(f"✅ 将使用本体 **{selected}** 约束图谱构建")
            return selected
        return ""


def _build_upload_tab(
    tab_key: str,
    file_types: list[str],
    label: str,
    accept_multiple: bool = True,
):
    """Render a file-upload sub-tab with context text area and shared controls."""
    format_hint = ', '.join(t.upper() for t in file_types[:12])
    if len(file_types) > 12:
        format_hint += ' ...'

    uploaded = st.file_uploader(
        f"支持的格式: {format_hint}",
        type=file_types,
        accept_multiple_files=accept_multiple,
        key=f"uploader_{tab_key}",
    )

    schema_name = _schema_selector(tab_key)

    context_text = st.text_area(
        "补充上下文（可选）",
        height=120,
        key=f"context_{tab_key}",
        placeholder="在此填写背景说明，会和文件内容拼接后一起构建图谱。\n例如：这是2024年部门会议录音，参会人员有张三、李四。",
    )

    col1, col2 = st.columns(2)
    with col1:
        group_id = st.text_input("Group ID (知识域标识)", value="default", key=f"group_{tab_key}")
    with col2:
        source_desc = st.text_input("来源描述", value="", key=f"source_{tab_key}")

    instructions = st.text_area(
        "提取指令（可选）",
        value="",
        key=f"instr_{tab_key}",
        placeholder="例如: 重点关注人物和机构之间的关系",
    )

    if st.button("开始构建", key=f"btn_{tab_key}", type="primary") and uploaded:
        for f in uploaded:
            status_widget = st.status(f'正在构建 {f.name} 的知识图谱...', expanded=True)
            if schema_name:
                status_widget.write(f'使用本体 Schema: {schema_name}')

            progress_bar = st.progress(0.0, text='准备中...')
            log_container = st.empty()

            try:
                files = {"file": (f.name, f.getvalue(), f.type)}
                data = {
                    "group_id": group_id,
                    "source_description": source_desc,
                    "extraction_instructions": instructions,
                    "context_text": context_text,
                    "schema_name": schema_name,
                }
                with httpx.Client(timeout=600.0, trust_env=False) as client:
                    with client.stream("POST", f"{API_BASE}/upload/stream", files=files, data=data) as resp:
                        resp.raise_for_status()
                        result = _consume_sse_stream(resp, progress_bar, log_container, status_widget)

                if result:
                    status_widget.update(label=f'{f.name} 构建完成', state='complete')
                    st.success(
                        f"✅ {f.name}: 生成 {result.get('episodes_created', 0)} 个知识片段, "
                        f"共 {result.get('total_chunks', 0)} 个文本块"
                    )
                    if result.get("errors"):
                        for err in result["errors"]:
                            st.warning(err)
                    _render_build_report(result)
                else:
                    status_widget.update(label=f'{f.name} 构建完成（无返回数据）', state='complete')
            except Exception as e:
                status_widget.update(label=f'{f.name} 构建失败', state='error')
                _render_http_error(f'{f.name} 构建失败', e)


def _build_text_tab():
    """Render the pure-text input tab."""
    text = st.text_area("输入要构建图谱的文本内容", height=300, key="text_input")
    name = st.text_input("名称标识", value="text-input", key="text_name")

    schema_name = _schema_selector("text")

    col1, col2 = st.columns(2)
    with col1:
        group_id = st.text_input("Group ID", value="default", key="text_group")
    with col2:
        source_desc = st.text_input("来源描述", value="", key="text_source")

    instructions = st.text_area("提取指令（可选）", value="", key="text_instructions")

    if st.button("开始构建", key="btn_text", type="primary") and text:
        status_widget = st.status('正在构建文本输入的知识图谱...', expanded=True)
        if schema_name:
            status_widget.write(f'使用本体 Schema: {schema_name}')

        progress_bar = st.progress(0.0, text='准备中...')
        log_container = st.empty()

        try:
            payload = {
                "text": text,
                "name": name,
                "group_id": group_id or None,
                "source_description": source_desc or None,
                "extraction_instructions": instructions or None,
                "schema_name": schema_name or None,
            }
            with httpx.Client(timeout=600.0, trust_env=False) as client:
                with client.stream("POST", f"{API_BASE}/ingest/text/stream", json=payload) as resp:
                    resp.raise_for_status()
                    result = _consume_sse_stream(resp, progress_bar, log_container, status_widget)

            if result:
                status_widget.update(label='文本图谱构建完成', state='complete')
                st.success(
                    f"✅ 构建完成: 生成 {result.get('episodes_created', 0)} 个知识片段, "
                    f"共 {result.get('total_chunks', 0)} 个文本块"
                )
                _render_build_report(result)
            else:
                status_widget.update(label='文本图谱构建完成（无返回数据）', state='complete')
        except Exception as e:
            status_widget.update(label='文本图谱构建失败', state='error')
            _render_http_error('文本处理失败', e)


def _render_server_logs():
    """Fetch and display backend server logs."""
    st.markdown('---')
    st.subheader('🖥️ 后端运行日志')
    col_refresh, col_lines = st.columns([1, 3])
    with col_refresh:
        refresh = st.button('刷新日志', key='refresh_logs')
    with col_lines:
        n_lines = st.slider('显示行数', 20, 500, 100, step=20, key='log_lines')

    if refresh or st.session_state.get('_logs_auto', False):
        try:
            with httpx.Client(timeout=5.0, trust_env=False) as client:
                resp = client.get(f"{API_BASE}/logs/tail", params={"n": n_lines})
                resp.raise_for_status()
                lines = resp.json().get('lines', [])
            if lines:
                st.code('\n'.join(lines), language='text')
            else:
                st.caption('暂无日志')
        except Exception as e:
            st.warning(f'获取日志失败: {e}')
    else:
        st.caption('点击「刷新日志」查看后端实时运行日志')


def render():
    st.header("🏗️ 图谱构建")

    tab_text, tab_image, tab_audio, tab_video, tab_mixed, tab_logs = st.tabs(
        ["📝 文本输入", "🖼️ 图片构建", "🎵 音频构建", "🎬 视频构建", "📦 混合构建", "🖥️ 运行日志"]
    )

    with tab_text:
        _build_text_tab()

    with tab_image:
        st.subheader("从图片构建知识图谱")
        st.caption("上传图片后，系统将通过 视觉大模型理解图片内容，生成结构化文本描述，再提取实体和关系构建图谱。")
        _build_upload_tab("image", _FILE_TYPES["image"], "图片")

    with tab_audio:
        st.subheader("从音频构建知识图谱")
        st.caption("上传音频后，系统将通过语音转录（ASR）提取文本，再构建图谱。")
        _build_upload_tab("audio", _FILE_TYPES["audio"], "音频")

    with tab_video:
        st.subheader("从视频构建知识图谱")
        st.caption("上传视频后，系统将提取音频轨道并转录，再构建图谱。")
        _build_upload_tab("video", _FILE_TYPES["video"], "视频")

    with tab_mixed:
        st.subheader("混合文件构建知识图谱")
        st.caption("支持所有格式，可同时上传文档、图片、音视频，批量构建图谱。")
        _build_upload_tab("mixed", _FILE_TYPES["mixed"], "混合文件")

    with tab_logs:
        st.subheader("后端运行日志")
        st.caption("查看后端 API 服务的实时运行日志，包括图谱构建、消歧对齐、LLM 调用等详细过程。")
        _render_server_logs()


render()
