"""Chat QA page — ask questions about the knowledge graph."""

import streamlit as st
import httpx
import os

st.set_page_config(page_title="对话问答", page_icon="💬", layout="wide")

API_BASE = os.environ.get("API_BASE_URL", "http://localhost:8000")


def render():
    st.header("💬 知识图谱问答")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    group_id = st.sidebar.text_input("知识库 Group ID（可选）", value="")
    mode = st.sidebar.selectbox(
        "问答模式",
        ["auto", "fact", "explore", "reasoning", "temporal", "summary"],
        index=0,
    )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📚 来源引用"):
                    for s in msg["sources"]:
                        st.caption(f"[{s['type']}] {s['content'][:200]}")

    if prompt := st.chat_input("输入你的问题..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("正在从知识图谱中检索..."):
                try:
                    history = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages[-10:]
                    ]
                    payload = {
                        "question": prompt,
                        "mode": mode,
                        "conversation_history": history,
                    }
                    if group_id:
                        payload["group_ids"] = [group_id]

                    with httpx.Client(timeout=120.0, trust_env=False) as client:
                        resp = client.post(f"{API_BASE}/qa/", json=payload)
                        resp.raise_for_status()
                        data = resp.json()

                    answer = data.get("answer", "无法回答")
                    confidence = data.get("confidence", 0)
                    sources = data.get("sources", [])
                    follow_ups = data.get("follow_up_questions", [])

                    st.markdown(answer)
                    st.caption(f"置信度: {confidence:.0%} | 意图: {data.get('intent', '')}")

                    if sources:
                        with st.expander("📚 来源引用"):
                            for s in sources:
                                st.caption(f"[{s['type']}] {s['content'][:300]}")

                    if follow_ups:
                        st.markdown("**建议追问：**")
                        for q in follow_ups:
                            st.markdown(f"- {q}")

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    })

                except Exception as e:
                    error_msg = f"请求失败: {e}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg,
                    })


render()
