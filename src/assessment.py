ASSESSMENT_QUESTIONS = {
    "q1": "Does the business process impact the safety, quality, identity, strength or purity of the product or its components for the end user?",
    "q2": "Does the business process support manufacturing, distribution or the training of personnel in these activities?",
    "q3": "Does the business process control, record, change, monitor, transmit or make decisions about data related to products or components for the products?",
    "q4": "Does the business process define what materials (raw materials, components, formula, batch cards, etc.) are to be used for the product?",
    "q5": "Does the business process impact the status of raw materials, batches, packaging, component,work-in-process materials, or finished products in the factory, warehouse, or distribution center?",
}

def get_questions():
    return ASSESSMENT_QUESTIONS.copy()

def get_questions_ids():
    return list(ASSESSMENT_QUESTIONS.keys())

def classify_requirements(predictions):

    if not isinstance(predictions, dict):
        return "Needs Review"

    if set(predictions.keys()) != set(ASSESSMENT_QUESTIONS.keys()):
        return "Needs Review"

    answers = [
        predictions[question_id].get("answer")
        if isinstance(predictions[question_id], dict)
        else None
        for question_id in ASSESSMENT_QUESTIONS
    ]

    answers = [
        answer.strip().lower() if isinstance(answer, str) else answer
        for answer in answers
    ]

    if any(answer not in ("yes", "no") for answer in answers):
        return "Needs Review"

    if "yes" in answers:
        return "GxP"

    return "Non-GxP"
