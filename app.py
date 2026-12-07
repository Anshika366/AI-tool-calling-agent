import streamlit as st
from google.genai import types

from agent import get_gemini_client, resume_after_confirmation, run_agent_turn
from logger import sanitize_data


@st.cache_resource
def _cached_gemini_client():
    return get_gemini_client()

st.set_page_config(page_title="Tool-Calling AI Agent", page_icon="🤖")
col_title, col_clear = st.columns([5, 1])
with col_title:
    st.title("Tool-Calling AI Agent")
with col_clear:
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.session_state.gemini_history = []
        st.session_state.pending_confirmation = None
        st.rerun()
st.caption("Powered by Google Gemini with Calculator, Web Search, Weather, Notes, and File Reader.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "gemini_history" not in st.session_state:
    st.session_state.gemini_history = []
if "pending_confirmation" not in st.session_state:
    st.session_state.pending_confirmation = None


def _render_activity(activity: list[dict]) -> None:
    if not activity:
        return
    with st.expander("Tool Activity", expanded=False):
        for item in activity:
            st.markdown(f"**Tool:** `{item['tool']}`")
            st.json({"args": sanitize_data(item["args"]), "result": sanitize_data(item["result"])})


def _handle_outcome(outcome: dict) -> None:
    st.session_state.gemini_history = outcome["history"]
    if outcome["status"] == "needs_confirmation":
        st.session_state.pending_confirmation = outcome
    else:
        st.session_state.pending_confirmation = None
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": outcome["response"],
                "activity": outcome.get("activity", []),
            }
        )
    st.rerun()


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("activity"):
            _render_activity(msg["activity"])

if st.session_state.pending_confirmation is not None:
    pending = st.session_state.pending_confirmation["pending_call"]
    note_id = pending["args"].get("note_id")
    st.warning(f"Confirmation required: Delete note with ID `{note_id}`?")
    col1, col2 = st.columns(2)

    if col1.button("Confirm Delete", type="primary"):
        try:
            client = _cached_gemini_client()
            outcome = resume_after_confirmation(
                st.session_state.pending_confirmation, confirmed=True, client=client
            )
            _handle_outcome(outcome)
        except Exception:
            st.session_state.pending_confirmation = None
            st.error("An unexpected error occurred while processing your confirmation. Please try again.")

    if col2.button("Cancel"):
        try:
            client = _cached_gemini_client()
            outcome = resume_after_confirmation(
                st.session_state.pending_confirmation, confirmed=False, client=client
            )
            _handle_outcome(outcome)
        except Exception:
            st.session_state.pending_confirmation = None
            st.error("An unexpected error occurred while cancelling. Please try again.")

if prompt := st.chat_input("Ask me anything...", disabled=st.session_state.pending_confirmation is not None):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.gemini_history.append(
        types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    )

    with st.spinner("Thinking..."):
        try:
            client = _cached_gemini_client()
            outcome = run_agent_turn(st.session_state.gemini_history, client=client)
            _handle_outcome(outcome)
        except Exception:
            st.error("An unexpected error occurred while processing your request. Please try again.")
