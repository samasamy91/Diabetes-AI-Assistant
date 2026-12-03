
from langchain_core.messages import HumanMessage, AIMessage

from agent.graph import agent_graph


def run_agent(user_input: str):

    initial_state = {
        "messages": [
            HumanMessage(content=user_input)
        ],
        "iteration": 0,
        "logs": []
    }

    result = agent_graph.invoke(initial_state)

    # Find the final assistant response
    final_response = None

    for message in reversed(result["messages"]):
        if isinstance(message, AIMessage):
            final_response = message.content
            break

    return {
        "response": final_response,
        "iteration_count": result["iteration"],
        "logs": result.get("logs", [])
    }


def main():
    # Keep conversation history between user turns
    conversation_history = []

    print("Diabetes AI Assistant")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        if not user_input:
            continue

        # Add the new message without discarding previous turns
        conversation_history.append(
            HumanMessage(content=user_input)
        )

        try:
            result = agent_graph.invoke({
                "messages": conversation_history,
                "iteration": 0,
                "logs": []
            })

            # Save the complete conversation, including tool calls/results
            conversation_history = result["messages"]

            # Get the latest assistant response
            final_response = None

            for message in reversed(conversation_history):
                if isinstance(message, AIMessage) and not message.tool_calls:
                    final_response = message.content
                    break

            print("\nAgent:")
            print(final_response or "I couldn't generate a response.")
            print(f"\nIterations used: {result['iteration']}")
            print("-" * 60)

        except Exception as e:
            print(f"\nError: {e}")
            print("Please try again.")


if __name__ == "__main__":
    main()
