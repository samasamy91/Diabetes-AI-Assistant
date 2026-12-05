import json
from datetime import datetime

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from agent.graph import agent_graph


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Diabetes AI Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1100px;
        padding-top: 1.5rem;
    }

    .hero {
        padding: 1.35rem 1.5rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #0f766e, #115e59);
        color: white;
        margin-bottom: 1.25rem;
    }

    .hero h1 {
        color: white;
        margin-bottom: .25rem;
    }

    .hero p {
        color: #e2f5f2;
        margin-bottom: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
      <h1>🩺 Diabetes AI Assistant</h1>
      <p>
        Educational diabetes knowledge, risk estimation,
        and intelligent retrieval.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SESSION STATE
# ============================================================

if "chat_display" not in st.session_state:
    st.session_state.chat_display = []

if "agent_messages" not in st.session_state:
    st.session_state.agent_messages = []

if "session_logs" not in st.session_state:
    st.session_state.session_logs = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

if "last_iteration" not in st.session_state:
    st.session_state.last_iteration = 0


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("Assistant Controls")
    st.caption("Powered by your local LangGraph agent")

    # Iteration counter
    st.markdown("### Agent Statistics")

    st.metric(
        label="Latest Iteration Count",
        value=st.session_state.last_iteration,
    )

    st.caption(
        "Number of LangGraph decision cycles used "
        "for the latest completed response."
    )

    st.divider()

    # Tools information
    st.markdown("### Tools 🍭")

    st.markdown(
        """
        - **ML:** Educational diabetes risk estimation
        - **ChromaDB:** Search local diabetes documents
        - **Neo4j:** Query the diabetes knowledge graph
        """
    )

    st.divider()

    # Example questions
    st.markdown("### Try a question")

    examples = [
        "What are the common symptoms of diabetes?",
        "What are the risk factors for Type 2 diabetes?",
        "Which screening tests are used for diabetes?",
        "Can you predict my diabetes risk?",
        "What can you do?",
    ]

    for idx, example in enumerate(examples):

        if st.button(
            example,
            key=f"example_{idx}",
            use_container_width=True,
        ):
            st.session_state.pending_prompt = example
            st.rerun()

    st.divider()

    # Clear conversation
    if st.button(
        "Clear conversation",
        use_container_width=True,
    ):
        st.session_state.chat_display = []
        st.session_state.agent_messages = []
        st.session_state.session_logs = []
        st.session_state.pending_prompt = None
        st.session_state.last_iteration = 0

        st.rerun()

    st.caption(
        "Educational use only. This assistant does not diagnose "
        "diabetes or replace a healthcare professional."
    )


# ============================================================
# DISPLAY PREVIOUS CONVERSATION
# ============================================================

for item in st.session_state.chat_display:

    with st.chat_message(item["role"]):

        st.markdown(item["content"])

        # Display iteration count for previous assistant responses
        if item.get("iteration_count") is not None:

            st.caption(
                f"🔁 LangGraph iterations used: "
                f"{item['iteration_count']}"
            )

        # Display activity information
        if item.get("activity"):

            with st.expander("Agent activity"):
                st.markdown(item["activity"])


# ============================================================
# CHAT INPUT
# ============================================================

prompt = st.chat_input(
    "Ask about diabetes or provide prediction features..."
)

# Handle example question buttons
if st.session_state.pending_prompt:

    prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None


# ============================================================
# PROCESS USER MESSAGE
# ============================================================

if prompt:

    # Save user message
    st.session_state.chat_display.append(
        {
            "role": "user",
            "content": prompt,
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        answer_area = st.empty()

        try:

            # Add current user message to conversation history
            st.session_state.agent_messages.append(
                HumanMessage(content=prompt)
            )

            with st.spinner(
                "The agent is thinking and selecting tools..."
            ):

                # Execute LangGraph
                result = agent_graph.invoke(
                    {
                        "messages": st.session_state.agent_messages,
                        "iteration": 0,
                        "logs": [],
                    }
                )

            # ------------------------------------------------
            # GET ITERATION COUNT
            # ------------------------------------------------

            iteration_count = result.get("iteration", 0)

            # Save latest iteration count in Streamlit state
            st.session_state.last_iteration = iteration_count

            # Display iteration count for current response
            st.info(
                f"🔁 LangGraph Iterations: {iteration_count}"
            )

            # ------------------------------------------------
            # UPDATE CONVERSATION HISTORY
            # ------------------------------------------------

            st.session_state.agent_messages = result.get(
                "messages",
                st.session_state.agent_messages,
            )

            # ------------------------------------------------
            # FIND FINAL ASSISTANT RESPONSE
            # ------------------------------------------------

            answer = None

            for msg in reversed(
                st.session_state.agent_messages
            ):

                if (
                    isinstance(msg, AIMessage)
                    and not getattr(msg, "tool_calls", [])
                ):

                    if (
                        isinstance(msg.content, str)
                        and msg.content.strip()
                    ):

                        answer = msg.content
                        break

            if not answer:

                answer = (
                    "I couldn't generate a final response. "
                    "Please try again."
                )

            # Display answer
            answer_area.markdown(answer)

            # ------------------------------------------------
            # PROCESS AGENT LOGS
            # ------------------------------------------------

            turn_logs = result.get("logs", [])

            activity_parts = []

            for entry in turn_logs:

                action = entry.get("action")

                if action == "tool_call":

                    names = entry.get(
                        "selected_tools"
                    ) or [
                        entry.get("tool_name", "tool")
                    ]

                    activity_parts.append(
                        "**Tool selected:** "
                        + ", ".join(names)
                    )

                elif action == "tool_result":

                    name = entry.get("tool", "Tool")

                    status = (
                        "success"
                        if entry.get("success")
                        else "try again"
                    )

                    activity_parts.append(
                        f"**{name}:** {status}"
                    )

                elif action == "simple_response":

                    activity_parts.append(
                        "**Simple response:** no tool call"
                    )

                elif action == "maximum_iterations_finalization":

                    activity_parts.append(
                        "**Agent:** iteration limit reached; "
                        "finalized"
                    )

            activity = (
                "\n\n".join(activity_parts)
                if activity_parts
                else None
            )

            # Display agent activity
            if activity:

                with st.expander("Agent activity"):
                    st.markdown(activity)

            # ------------------------------------------------
            # SAVE ASSISTANT RESPONSE
            # ------------------------------------------------

            st.session_state.chat_display.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "iteration_count": iteration_count,
                    "activity": activity,
                }
            )

            # ------------------------------------------------
            # SAVE SESSION DIAGNOSTICS
            # ------------------------------------------------

            st.session_state.session_logs.append(
                {
                    "timestamp": datetime.now().isoformat(
                        timespec="seconds"
                    ),
                    "question": prompt,
                    "answer": answer,
                    "iteration_count": iteration_count,
                    "agent_logs": turn_logs,
                }
            )

        except Exception as error:

            message = (
                "The assistant encountered an error. "
                "Check that Ollama is running and that your "
                "ML model, ChromaDB, and Neo4j are available."
            )

            answer_area.error(message)

            with st.expander("Technical error details"):
                st.code(str(error))

            st.session_state.chat_display.append(
                {
                    "role": "assistant",
                    "content": message,
                }
            )


# ============================================================
# SESSION DIAGNOSTICS
# ============================================================

if st.session_state.session_logs:

    with st.expander("Session diagnostics"):

        st.caption(
            "These records are kept in the current "
            "Streamlit session."
        )

        payload = json.dumps(
            st.session_state.session_logs,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

        st.download_button(
            "Download session log (JSON)",
            data=payload,
            file_name="diabetes_agent_session.json",
            mime="application/json",
        )
