
import json
import logging

from datetime import datetime
from pathlib import Path


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Persistent log directory
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "agent_logs.jsonl"


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("diabetes_agent")


def log_event(event: dict):
    """
    Save an agent event to JSONL and display it in the terminal.
    """

    event["timestamp"] = datetime.now().isoformat()

    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(
            json.dumps(
                event,
                ensure_ascii=False,
                default=str
            ) + "\n"
        )

    logger.info(
        "ITERATION %s | ACTION: %s",
        event.get("iteration"),
        event.get("action")
    )

    if event.get("tool"):
        logger.info("TOOL: %s", event["tool"])

    if event.get("tool_input") is not None:
        logger.info("TOOL INPUT: %s", event["tool_input"])

    if event.get("tool_output") is not None:
        logger.info("TOOL OUTPUT: %s", event["tool_output"])

    if event.get("response"):
        logger.info("AGENT RESPONSE: %s", event["response"])
