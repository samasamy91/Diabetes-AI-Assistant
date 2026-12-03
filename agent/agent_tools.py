
import json

from langchain_core.tools import tool
from typing import Optional

from tools.ml_tool import predict_diabetes_risk
from tools.vector_tool import search_diabetes_knowledge
from tools.graph_tool import get_condition_knowledge


def to_json(data):
    """Convert tool output into a clear JSON string."""
    return json.dumps(data, ensure_ascii=False, default=str)


@tool
def diabetes_risk_prediction(
    pregnancies: Optional[float] = None,
    glucose: Optional[float] = None,
    blood_pressure: Optional[float] = None,
    skin_thickness: Optional[float] = None,
    insulin: Optional[float] = None,
    bmi: Optional[float] = None,
    diabetes_pedigree_function: Optional[float] = None,
    age: Optional[float] = None,
) -> str:
    """
    Predict diabetes risk for a patient using the trained Random Forest model.

    Use this tool only when the user provides the required patient features
    and asks for a diabetes risk prediction.

    Required values:
    pregnancies, glucose, blood pressure, skin thickness, insulin,
    BMI, diabetes pedigree function, and age.

    Predict diabetes risk only when all eight patient features are provided.
    If any feature is missing, return the missing feature names without
    running the prediction model.

    This is an educational model prediction, not a medical diagnosis.
    """

    features = {
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": diabetes_pedigree_function,
        "Age": age
    }

    missing = [
        name for name, value in features.items()
        if value is None
    ]

    if missing:
        return to_json({
            "success": False,
            "error": "Missing patient features",
            "missing_features": missing,
            "message": (
                "Ask the user for these values before running "
                "the prediction."
            ),
        })

    result = predict_diabetes_risk(features)

    return to_json(result)


@tool
def search_diabetes_documents(query: str, top_k: int = 3) -> str:
    """
    Search the diabetes educational documents using semantic similarity.

    Use this tool for questions about diabetes definitions, symptoms,
    prevention, risk factors, screening, Type 1 diabetes, and Type 2 diabetes.

    query: The user's information question.
    top_k: Number of relevant document passages to retrieve.
    """

    result = search_diabetes_knowledge(query, top_k)

    return to_json(result)

@tool
def query_diabetes_knowledge_graph(condition_name: str) -> str:
    """
    Query the Neo4j diabetes knowledge graph.

    Use this tool to retrieve structured relationships for a condition,
    including related conditions, symptoms, risk factors, screening tests,
    and possible complications.

    Examples of condition names:
    Diabetes, Type 1 Diabetes, Type 2 Diabetes, Prediabetes.
    """

    result = get_condition_knowledge(condition_name)

    return to_json(result)


tools = [
    diabetes_risk_prediction,
    search_diabetes_documents,
    query_diabetes_knowledge_graph
]

tool_map = {
    item.name: item
    for item in tools
}
