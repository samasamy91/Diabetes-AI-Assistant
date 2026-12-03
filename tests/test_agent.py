
import unittest
from unittest.mock import patch

import agent.graph as graph_module

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)


# --------------------------------------------------
# Fake LLMs and tools
# --------------------------------------------------

class FakeTool:
    """A fake tool that can return a result or raise an error."""

    def __init__(self, result="Fake tool result", should_fail=False):
        self.result = result
        self.should_fail = should_fail
        self.called = False

    def invoke(self, args):
        self.called = True

        if self.should_fail:
            raise RuntimeError("Test tool failure")

        return self.result


class FakeLLMWithTools:
    """Fake LLM that returns predefined tool calls."""

    def __init__(self, responses):
        self.responses = responses
        self.calls = 0

    def invoke(self, messages):
        response = self.responses[self.calls]
        self.calls += 1
        return response


class AlwaysCallToolLLM:
    """Fake LLM that continuously requests a tool."""

    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1

        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_diabetes_documents",
                    "args": {
                        "query": "diabetes information",
                        "top_k": 3
                    },
                    "id": f"call_{self.calls}",
                    "type": "tool_call"
                }
            ]
        )


class FakeFinalLLM:
    """Fake LLM used by the finalization node."""

    def invoke(self, messages):
        return AIMessage(
            content="This is the final response."
        )


# --------------------------------------------------
# Test cases
# --------------------------------------------------

class TestDiabetesAgent(unittest.TestCase):

    def run_agent(self, user_message):
        return graph_module.agent_graph.invoke({
            "messages": [HumanMessage(content=user_message)],
            "iteration": 0,
            "logs": []
        })

    # Test 1: Early stopping
    def test_early_stopping(self):

        fake_llm = FakeLLMWithTools([
            AIMessage(
                content="Diabetes is a condition that affects blood glucose regulation."
            )
        ])

        with patch.object(
            graph_module, "llm_with_tools", fake_llm
        ):
            result = self.run_agent(
                "Please explain what diabetes is briefly."
            )

        # One LLM decision was made
        self.assertEqual(result["iteration"], 1)

        # LLM was called only once
        self.assertEqual(fake_llm.calls, 1)

        # No tool was executed
        tool_messages = [
            msg for msg in result["messages"]
            if isinstance(msg, ToolMessage)
        ]

        self.assertEqual(len(tool_messages), 0)

        # The agent returned an answer
        self.assertIn(
            "Diabetes is a condition",
            result["messages"][-1].content
        )

    # Test 2: Dynamic tool selection
    def test_dynamic_tool_selection(self):

        fake_tool = FakeTool(
            result='{"success": true, "results": ["Diabetes symptoms"]}'
        )

        fake_llm = FakeLLMWithTools([
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_diabetes_documents",
                        "args": {
                            "query": "diabetes symptoms",
                            "top_k": 3
                        },
                        "id": "call_1",
                        "type": "tool_call"
                    }
                ]
            ),
            AIMessage(
                content="Common symptoms include thirst and frequent urination."
            )
        ])

        with (
            patch.object(graph_module, "llm_with_tools", fake_llm),
            patch.object(
                graph_module,
                "tool_map",
                {"search_diabetes_documents": fake_tool}
            )
        ):
            result = self.run_agent("What are diabetes symptoms?")

        self.assertTrue(fake_tool.called)
        self.assertEqual(fake_llm.calls, 2)
        self.assertEqual(result["iteration"], 2)

        tool_messages = [
            msg for msg in result["messages"]
            if isinstance(msg, ToolMessage)
        ]

        self.assertEqual(len(tool_messages), 1)

    # Test 3: Maximum iteration limit
    def test_maximum_iterations(self):

        fake_llm = AlwaysCallToolLLM()
        fake_tool = FakeTool(result="Fake retrieved information")

        with (
            patch.object(graph_module, "llm_with_tools", fake_llm),
            patch.object(graph_module, "llm", FakeFinalLLM()),
            patch.object(graph_module, "MAX_ITERATIONS", 3),
            patch.object(
                graph_module,
                "tool_map",
                {"search_diabetes_documents": fake_tool}
            )
        ):
            result = self.run_agent("Explain diabetes")

        self.assertEqual(result["iteration"], 3)
        self.assertEqual(fake_llm.calls, 3)

        self.assertTrue(
            any(
                isinstance(msg, AIMessage)
                and msg.content == "This is the final response."
                for msg in result["messages"]
            )
        )

    # Test 4: Tool error handling
    def test_tool_error_handling(self):

        fake_tool = FakeTool(should_fail=True)

        fake_llm = FakeLLMWithTools([
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_diabetes_documents",
                        "args": {
                            "query": "diabetes symptoms",
                            "top_k": 3
                        },
                        "id": "call_1",
                        "type": "tool_call"
                    }
                ]
            ),
            AIMessage(
                content="The document search encountered an error."
            )
        ])

        with (
            patch.object(graph_module, "llm_with_tools", fake_llm),
            patch.object(
                graph_module,
                "tool_map",
                {"search_diabetes_documents": fake_tool}
            )
        ):
            result = self.run_agent("What are diabetes symptoms?")

        self.assertTrue(fake_tool.called)

        tool_messages = [
            msg for msg in result["messages"]
            if isinstance(msg, ToolMessage)
        ]

        self.assertEqual(len(tool_messages), 1)

        self.assertIn(
            "Test tool failure",
            str(tool_messages[0].content)
        )

    def test_greeting_bypasses_llm(self):

        fake_llm = FakeLLMWithTools([])

        with patch.object(
            graph_module, "llm_with_tools", fake_llm
        ):
            result = self.run_agent("Hello")

        self.assertEqual(result["iteration"], 0)
        self.assertEqual(fake_llm.calls, 0)

        self.assertIn(
            "Hello!",
            result["messages"][-1].content
        )

        self.assertEqual(
            len([
                msg for msg in result["messages"]
                if isinstance(msg, ToolMessage)
            ]),
            0
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
