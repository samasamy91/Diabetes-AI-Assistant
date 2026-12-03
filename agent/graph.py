
import json

from langchain_ollama import ChatOllama
from langchain_core.messages import (
    SystemMessage,
    ToolMessage,
    AIMessage
)

from langgraph.graph import StateGraph, START, END

from agent.state import AgentState
from agent.agent_tools import tools, tool_map
from agent.logger import log_event


MAX_ITERATIONS = 5


SYSTEM_PROMPT = """
You are Diabetes AI Assistant, an educational AI agent.

Available tools:

1. diabetes_risk_prediction:
   Predict diabetes risk using the ML model.

2. search_diabetes_documents:
   Retrieve educational information from diabetes documents.

3. query_diabetes_knowledge_graph:
   Retrieve structured relationships from Neo4j.

Agent behavior:
- Understand the user's request before selecting an action.
- Select only relevant tools.
- Do not call every tool automatically.
- You may call multiple tools when necessary.
- After receiving tool results, evaluate whether another action is needed.
- If no further action is needed, answer the user.
- If information is missing, ask the user.
- Never invent tool results, values, probabilities, or sources.
- If a tool fails, explain the failure honestly.
- Do not provide medical diagnoses.
- Do not reveal private chain-of-thought.

Tool selection:
- Greetings and capability questions do not require tools.
- General diabetes educational questions use document search.
- Questions about relationships, symptoms, risk factors, tests,
  or complications may use the knowledge graph.
- Prediction requests use the ML tool only when all eight features
  are available.
- Never assume missing patient values or replace them with zero.
- Remember feature values supplied earlier in the conversation.
- Combine previously supplied features with new information.
- If features are missing, ask the user for them.
- Never use vector or graph results as a replacement for an ML prediction.

The eight ML features are:
Pregnancies, Glucose, BloodPressure, SkinThickness,
Insulin, BMI, DiabetesPedigreeFunction, and Age.

When reporting an ML result:
- Preserve the exact risk_probability and risk_level from the tool.
- Describe the probability as a model-estimated score.
- Do not interpret it as a guaranteed personal or future probability.
- State that the prediction is educational, not a medical diagnosis.
"""


llm = ChatOllama(
    model="llama3.2",
    temperature=0
)

llm_with_tools = llm.bind_tools(tools)


def get_simple_response(user_message: str):
    message = user_message.lower().strip().rstrip("!?., ")

    greetings = [
        "hi", "hello", "hey",
        "good morning", "good afternoon", "good evening"
    ]

    if message in greetings:
        return (
            "Hello! I'm your Diabetes AI Assistant. "
            "I can help with diabetes information, risk factors, "
            "symptoms, and educational risk prediction. "
            "How can I help you?"
        )

    capability_phrases = [
        "what can you do",
        "how can you help",
        "what are your capabilities",
        "who are you",
        "what is your purpose"
    ]

    if any(phrase in message for phrase in capability_phrases):
        return (
            "I'm your Diabetes AI Assistant. I can:\n"
            "1. Predict diabetes risk using an ML model.\n"
            "2. Search educational diabetes documents.\n"
            "3. Explore diabetes relationships using a Neo4j knowledge graph.\n\n"
            "I provide educational information, not medical diagnoses."
        )

    return None


# --------------------------------------------------
# 1. LLM NODE
# --------------------------------------------------

def llm_node(state: AgentState):

    last_message = state["messages"][-1]

    simple_response = get_simple_response(
        str(last_message.content)
    )

    if simple_response:

        log_entry = {
            "iteration": state["iteration"],
            "action": "simple_response",
            "selected_tools": [],
            "response": simple_response
        }

        updated_logs = state.get("logs", []) + [log_entry]

        log_event(log_entry.copy())

        return {
            "messages": [AIMessage(content=simple_response)],
            "iteration": state["iteration"],
            "logs": updated_logs
        }

    current_iteration = state.get("iteration", 0) + 1

    messages = [
        SystemMessage(content=SYSTEM_PROMPT)
    ] + state["messages"]

    response = llm_with_tools.invoke(messages)

    tool_calls = response.tool_calls

    if tool_calls:

        action = "tool_call"

        selected_tools = [
            call["name"] for call in tool_calls
        ]

        tool_inputs = [
            call["args"] for call in tool_calls
        ]

    else:

        action = "respond_to_user"

        selected_tools = []
        tool_inputs = []

    log_entry = {
        "iteration": current_iteration,
        "action": action,
        "selected_tools": selected_tools,
        "tool_inputs": tool_inputs,
        "response": (
            response.content if not tool_calls else None
        )
    }

    updated_logs = state.get("logs", []) + [log_entry]

    log_event(log_entry.copy())

    return {
        "messages": [response],
        "iteration": current_iteration,
        "logs": updated_logs
    }


# --------------------------------------------------
# 2. TOOL NODE
# --------------------------------------------------

def tool_node(state: AgentState):

    last_message = state["messages"][-1]

    tool_messages = []
    updated_logs = list(state.get("logs", []))

    for tool_call in last_message.tool_calls:

        tool_name = tool_call["name"]

        # Copy arguments before modifying them
        tool_input = dict(tool_call["args"])

        tool_call_id = tool_call["id"]

        try:

            selected_tool = tool_map.get(tool_name)

            if selected_tool is None:
                raise ValueError(
                    f"Unknown tool: {tool_name}"
                )

            # Normalize missing ML values
            if tool_name == "diabetes_risk_prediction":

                for key, value in tool_input.items():

                    if (
                        isinstance(value, str)
                        and value.strip().lower()
                        in {"none", "null", ""}
                    ):
                        tool_input[key] = None

            # Execute tool
            result = selected_tool.invoke(tool_input)

            # Convert result into JSON text
            if isinstance(result, str):
                tool_output = result
            else:
                tool_output = json.dumps(
                    result,
                    ensure_ascii=False,
                    default=str
                )

            tool_messages.append(
                ToolMessage(
                    content=tool_output,
                    tool_call_id=tool_call_id,
                    name=tool_name
                )
            )

            try:
                parsed_output = json.loads(tool_output)
                success = parsed_output.get("success", True)
            except (json.JSONDecodeError, AttributeError):
                success = True

        except Exception as e:

            error_result = {
                "success": False,
                "tool": tool_name,
                "error": str(e)
            }

            tool_output = json.dumps(
                error_result,
                ensure_ascii=False
            )

            tool_messages.append(
                ToolMessage(
                    content=tool_output,
                    tool_call_id=tool_call_id,
                    name=tool_name
                )
            )

            success = False

        # Record each tool execution
        log_entry = {
            "iteration": state["iteration"],
            "action": "tool_result",
            "tool": tool_name,
            "tool_input": tool_input,
            "tool_output": tool_output,
            "success": success
        }

        updated_logs.append(log_entry)

        log_event(log_entry.copy())

    return {
        "messages": tool_messages,
        "logs": updated_logs
    }


# --------------------------------------------------
# 3. MAXIMUM ITERATION FINAL NODE
# --------------------------------------------------

def final_node(state: AgentState):

    final_prompt = """
You have reached the maximum number of agent iterations.

Produce a final answer based only on the conversation
and the tool results already available.

Requirements:
- Summarize what was successfully found.
- Mention failed tools and unresolved information.
- If a requested task could not be completed, explain why.
- Never invent missing results or sources.
- Do not request additional tool calls.
- Do not claim that an unsuccessful tool call succeeded.
- Provide a clear educational response.
"""

    # System instructions must come before conversation messages
    messages = [
        SystemMessage(content=final_prompt)
    ] + state["messages"]

    response = llm.invoke(messages)

    log_entry = {
        "iteration": state["iteration"],
        "action": "maximum_iterations_finalization",
        "response": response.content
    }

    updated_logs = state.get("logs", []) + [log_entry]

    log_event(log_entry.copy())

    return {
        "messages": [response],
        "logs": updated_logs
    }


# --------------------------------------------------
# 4. CONDITIONAL ROUTING
# --------------------------------------------------

def route_after_llm(state: AgentState):

    last_message = state["messages"][-1]

    if not isinstance(last_message, AIMessage):
        return END

    # LLM selected tools
    if last_message.tool_calls:

        if state["iteration"] <= MAX_ITERATIONS:
            return "tools"

        return "final"

    # LLM answered or asked the user for information
    return END


def route_after_tools(state: AgentState):

    # Continue only if another decision iteration is available
    if state["iteration"] < MAX_ITERATIONS:
        return "llm"

    # Five iterations have been used
    return "final"


# --------------------------------------------------
# 5. BUILD LANGGRAPH
# --------------------------------------------------

builder = StateGraph(AgentState)

builder.add_node("llm", llm_node)
builder.add_node("tools", tool_node)
builder.add_node("final", final_node)

builder.add_edge(START, "llm")

builder.add_conditional_edges(
    "llm",
    route_after_llm,
    {
        "tools": "tools",
        "final": "final",
        END: END
    }
)

builder.add_conditional_edges(
    "tools",
    route_after_tools,
    {
        "llm": "llm",
        "final": "final"
    }
)

builder.add_edge("final", END)

agent_graph = builder.compile()
