
import os
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase


PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

URI = os.getenv("NEO4J_URI")
USERNAME = os.getenv("NEO4J_USERNAME")
PASSWORD = os.getenv("NEO4J_PASSWORD")
DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

if not URI or not USERNAME or not PASSWORD:
    raise ValueError("Missing Neo4j configuration. Check your .env file.")


driver = GraphDatabase.driver(
    URI,
    auth=(USERNAME, PASSWORD)
)

def test_graph_connection():
    """Check whether Neo4j is reachable."""

    try:
        driver.verify_connectivity()

        return {
            "success": True,
            "message": "Successfully connected to Neo4j!",
            "database": DATABASE
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


def get_graph_overview():
    """Return the total number of nodes and relationships."""

    try:
        with driver.session(database=DATABASE) as session:

            node_result = session.run("""
                MATCH (n)
                RETURN count(n) AS node_count
            """)

            relationship_result = session.run("""
                MATCH ()-[r]->()
                RETURN count(r) AS relationship_count
            """)

            node_count = node_result.single()["node_count"]
            relationship_count = relationship_result.single()["relationship_count"]

            return {
                "success": True,
                "nodes": node_count,
                "relationships": relationship_count
            }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

def get_condition_knowledge(condition_name: str):
    """
    Retrieve structured knowledge about a condition.

    Returns:
        - Related conditions
        - Symptoms
        - Risk factors
        - Screening tests
        - Complications
    """

    if not isinstance(condition_name, str) or not condition_name.strip():
        return {
            "success": False,
            "error": "Condition name cannot be empty."
        }

    try:
        with driver.session(database=DATABASE) as session:

            # Find the condition
            condition_result = session.run("""
                MATCH (c:Condition)
                WHERE toLower(c.name) = toLower($condition_name)
                RETURN c.name AS name
            """, condition_name=condition_name.strip())

            condition_record = condition_result.single()

            if condition_record is None:
                return {
                    "success": False,
                    "error": f"Condition '{condition_name}' was not found."
                }

            actual_name = condition_record["name"]

            # Retrieve outgoing relationships
            outgoing_result = session.run("""
                MATCH (c:Condition {name: $condition_name})
                      -[r]->(related)
                RETURN type(r) AS relationship,
                       labels(related) AS node_type,
                       related.name AS name
                ORDER BY relationship, name
            """, condition_name=actual_name)

            outgoing = [
                {
                    "relationship": record["relationship"],
                    "node_type": record["node_type"],
                    "name": record["name"]
                }
                for record in outgoing_result
            ]

            # Retrieve incoming relationships
            incoming_result = session.run("""
                MATCH (related)-[r]->(c:Condition {name: $condition_name})
                RETURN type(r) AS relationship,
                       labels(related) AS node_type,
                       related.name AS name
                ORDER BY relationship, name
            """, condition_name=actual_name)

            incoming = [
                {
                    "relationship": record["relationship"],
                    "node_type": record["node_type"],
                    "name": record["name"]
                }
                for record in incoming_result
            ]

            # Organize knowledge by category
            knowledge = {
                "related_conditions": [],
                "symptoms": [],
                "risk_factors": [],
                "screening_tests": [],
                "complications": []
            }

            for item in outgoing:

                node_type = item["node_type"]

                if "Condition" in node_type:
                    knowledge["related_conditions"].append(item["name"])

                elif "Symptom" in node_type:
                    knowledge["symptoms"].append(item["name"])

                elif "RiskFactor" in node_type:
                    knowledge["risk_factors"].append(item["name"])

                elif "ScreeningTest" in node_type:
                    knowledge["screening_tests"].append(item["name"])

                elif "Complication" in node_type:
                    knowledge["complications"].append(item["name"])

            for item in incoming:
                if "Condition" in item["node_type"]:
                    knowledge["related_conditions"].append(item["name"])

            return {
                "success": True,
                "condition": actual_name,
                "knowledge": knowledge
            }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

# 6. SPECIALIZED GRAPH QUERIES

def get_diabetes_symptoms():
    """Retrieve diabetes symptoms."""

    result = get_condition_knowledge("Diabetes")

    if not result["success"]:
        return result

    return {
        "success": True,
        "symptoms": result["knowledge"]["symptoms"]
    }


def get_type2_risk_factors():
    """Retrieve Type 2 diabetes risk factors."""

    result = get_condition_knowledge("Type 2 Diabetes")

    if not result["success"]:
        return result

    return {
        "success": True,
        "risk_factors": result["knowledge"]["risk_factors"]
    }


def get_diabetes_screening_tests():
    """Retrieve diabetes screening tests."""

    result = get_condition_knowledge("Diabetes")

    if not result["success"]:
        return result

    return {
        "success": True,
        "screening_tests": result["knowledge"]["screening_tests"]
    }


def get_diabetes_complications():
    """Retrieve possible diabetes complications."""

    result = get_condition_knowledge("Diabetes")

    if not result["success"]:
        return result

    return {
        "success": True,
        "complications": result["knowledge"]["complications"]
    }


def close_graph_connection():
    """Close the Neo4j driver."""

    driver.close()


if __name__ == "__main__":

    print("Connection test:")
    print(test_graph_connection())

    print("\nGraph overview:")
    print(get_graph_overview())

    print("\nDiabetes symptoms:")
    print(get_diabetes_symptoms())

    print("\nType 2 risk factors:")
    print(get_type2_risk_factors())

    print("\nDiabetes screening tests:")
    print(get_diabetes_screening_tests())

    print("\nDiabetes complications:")
    print(get_diabetes_complications())

    print("\nType 2 Diabetes complete knowledge:")
    print(get_condition_knowledge("Type 2 Diabetes"))

    close_graph_connection()
