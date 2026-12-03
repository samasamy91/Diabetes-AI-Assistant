
// ==========================================
// Diabetes Knowledge Graph Setup
// ==========================================


// ==========================================
// 1. Create Conditions
// ==========================================

MERGE (diabetes:Condition {
    name: "Diabetes"
})

MERGE (type1:Condition {
    name: "Type 1 Diabetes"
})

MERGE (type2:Condition {
    name: "Type 2 Diabetes"
})

MERGE (prediabetes:Condition {
    name: "Prediabetes"
})


// ==========================================
// 2. Create Condition Relationships
// ==========================================

MATCH (type1:Condition {name: "Type 1 Diabetes"})
MATCH (diabetes:Condition {name: "Diabetes"})
MERGE (type1)-[:IS_TYPE_OF]->(diabetes)

MATCH (type2:Condition {name: "Type 2 Diabetes"})
MATCH (diabetes:Condition {name: "Diabetes"})
MERGE (type2)-[:IS_TYPE_OF]->(diabetes)


// ==========================================
// 3. Create Symptoms
// ==========================================

MERGE (:Symptom {
    name: "Frequent Urination"
})

MERGE (:Symptom {
    name: "Excessive Thirst"
})

MERGE (:Symptom {
    name: "Increased Hunger"
})

MERGE (:Symptom {
    name: "Unexplained Weight Loss"
})

MERGE (:Symptom {
    name: "Fatigue"
})

MERGE (:Symptom {
    name: "Blurred Vision"
})


// ==========================================
// 4. Link Diabetes to Symptoms
// ==========================================

MATCH (diabetes:Condition {name: "Diabetes"})
MATCH (symptom:Symptom)

MERGE (diabetes)-[:HAS_SYMPTOM]->(symptom)


// ==========================================
// 5. Create Risk Factors
// ==========================================

MERGE (:RiskFactor {
    name: "Overweight or Obesity"
})

MERGE (:RiskFactor {
    name: "Family History of Diabetes"
})

MERGE (:RiskFactor {
    name: "Physical Inactivity"
})

MERGE (:RiskFactor {
    name: "Increasing Age"
})

MERGE (:RiskFactor {
    name: "History of Gestational Diabetes"
})


// ==========================================
// 6. Link Type 2 Diabetes to Risk Factors
// ==========================================

MATCH (type2:Condition {name: "Type 2 Diabetes"})
MATCH (risk:RiskFactor)

MERGE (type2)-[:ASSOCIATED_WITH_RISK_FACTOR]->(risk)


// ==========================================
// 7. Create Screening Tests
// ==========================================

MERGE (:ScreeningTest {
    name: "A1C Test"
})

MERGE (:ScreeningTest {
    name: "Fasting Plasma Glucose Test"
})

MERGE (:ScreeningTest {
    name: "Oral Glucose Tolerance Test"
})

MERGE (:ScreeningTest {
    name: "Random Plasma Glucose Test"
})


// ==========================================
// 8. Link Diabetes to Screening Tests
// ==========================================

MATCH (diabetes:Condition {name: "Diabetes"})
MATCH (test:ScreeningTest)

MERGE (diabetes)-[:SCREENED_BY]->(test)


// ==========================================
// 9. Link Prediabetes to Screening Tests
// ==========================================

MATCH (prediabetes:Condition {name: "Prediabetes"})

MATCH (a1c:ScreeningTest {
    name: "A1C Test"
})

MATCH (fasting:ScreeningTest {
    name: "Fasting Plasma Glucose Test"
})

MATCH (ogtt:ScreeningTest {
    name: "Oral Glucose Tolerance Test"
})

MERGE (prediabetes)-[:SCREENED_BY]->(a1c)

MERGE (prediabetes)-[:SCREENED_BY]->(fasting)

MERGE (prediabetes)-[:SCREENED_BY]->(ogtt)


// ==========================================
// 10. Create Complications
// ==========================================

MERGE (:Complication {
    name: "Heart Disease"
})

MERGE (:Complication {
    name: "Kidney Disease"
})

MERGE (:Complication {
    name: "Diabetic Neuropathy"
})

MERGE (:Complication {
    name: "Diabetic Retinopathy"
})


// ==========================================
// 11. Link Diabetes to Complications
// ==========================================

MATCH (diabetes:Condition {name: "Diabetes"})
MATCH (complication:Complication)

MERGE (diabetes)-[:MAY_INCREASE_RISK_OF]->(complication)


// ==========================================
// 12. Verify Node Statistics
// ==========================================

MATCH (n)

RETURN
    labels(n) AS node_type,
    count(n) AS total

ORDER BY node_type;


// ==========================================
// 13. Verify Relationship Statistics
// ==========================================

MATCH ()-[r]->()

RETURN
    type(r) AS relationship_type,
    count(r) AS total

ORDER BY relationship_type;


// ==========================================
// 14. Verify Total Graph Size
// ==========================================

MATCH (n)

WITH count(n) AS total_nodes

MATCH ()-[r]->()

RETURN
    total_nodes,
    count(r) AS total_relationships;
