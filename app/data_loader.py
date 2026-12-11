import httpx

SAMPLE_DRUGS = ["metformin", "atorvastatin", "lisinopril", "amoxicillin", "apixaban"]

FALLBACK_FDA_DOCS = [
    {
        "id": "fda_metformin_01",
        "drug": "Metformin Hydrochloride",
        "section": "Contraindications & Boxed Warning",
        "text": (
            "Metformin is contraindicated in patients with severe renal impairment (eGFR below 30 mL/min/1.73 m2) "
            "and acute or chronic metabolic acidosis, including diabetic ketoacidosis. Boxed Warning: Lactic acidosis "
            "is a rare, but serious, metabolic complication that can occur due to metformin accumulation during treatment. "
            "Standard adult starting dose is 500 mg orally twice daily or 850 mg once daily with meals, up to a maximum of 2550 mg/day."
        ),
    },
    {
        "id": "fda_atorvastatin_01",
        "drug": "Atorvastatin Calcium",
        "section": "Dosage, Administration & Drug Interactions",
        "text": (
            "Atorvastatin starting dosage is 10 mg or 20 mg once daily; dosage range is 10 mg to 80 mg once daily. "
            "Contraindicated in acute liver failure or decompensated cirrhosis. Strong CYP3A4 inhibitors (e.g., clarithromycin, "
            "itraconazole) and cyclosporine significantly increase plasma concentrations and risk of myopathy and rhabdomyolysis."
        ),
    },
    {
        "id": "fda_apixaban_01",
        "drug": "Apixaban (Eliquis)",
        "section": "Indications, Renal Dosing & Bleeding Risk",
        "text": (
            "Apixaban is indicated to reduce the risk of stroke and systemic embolism in patients with nonvalvular atrial fibrillation. "
            "Recommended dose is 5 mg orally twice daily. Reduce dose to 2.5 mg twice daily in patients with at least two of the following: "
            "age >= 80 years, body weight <= 60 kg, or serum creatinine >= 1.5 mg/dL. Premature discontinuation increases thrombotic risk."
        ),
    },
    {
        "id": "fda_lisinopril_01",
        "drug": "Lisinopril",
        "section": "Warnings & Pregnancy Contraindication",
        "text": (
            "Boxed Warning: When pregnancy is detected, discontinue lisinopril as soon as possible. Drugs that act directly on the "
            "renin-angiotensin system can cause injury and death to the developing fetus. Do not co-administer aliskiren with lisinopril "
            "in patients with diabetes. Typical hypertension starting dose is 10 mg once daily."
        ),
    },
]

def load_fda_documents() -> list[dict]:
    docs = []
    try:
        with httpx.Client(timeout=5.0) as client:
            for drug in SAMPLE_DRUGS:
                url = f"https://api.fda.gov/drug/label.json?search=openfda.generic_name:{drug}&limit=1"
                resp = client.get(url)
                if resp.status_code == 200:
                    result = resp.json()["results"][0]
                    for field in ["indications_and_usage", "dosage_and_administration", "contraindications", "warnings"]:
                        if field in result and result[field]:
                            text = " ".join(result[field])[:1200]
                            docs.append({
                                "id": f"openfda_{drug}_{field}",
                                "drug": drug.capitalize(),
                                "section": field.replace("_", " ").title(),
                                "text": f"[{drug.upper()} - {field.upper()}] {text}",
                            })
    except Exception:
        pass

    return docs if len(docs) >= 5 else FALLBACK_FDA_DOCS
