
import gradio as gr
import pandas as pd

from config import MODEL_SAVE_DIR

from src.model_pipeline import (
    load_trained_model,
    predict_requirement
)

from src.assessment import (
    get_questions,
    classify_requirements
)


# Load trained model and tokenizer
model, tokenizer = load_trained_model(MODEL_SAVE_DIR)


def classify_single_requirement(requirement):

    if not requirement or not requirement.strip():
        return None, "Please enter a requirement description."

    # Get model predictions
    predictions = predict_requirement(
        requirement,
        model,
        tokenizer
    )

    # Apply GxP classification rule
    classification = classify_requirements(predictions)

    # Prepare assessment results
    questions = get_questions()

    results = []

    for question_id, question in questions.items():

        prediction = predictions[question_id]

        results.append({
            "Question ID": question_id.upper(),
            "Assessment Question": question,
            "Predicted Answer": prediction["answer"],
            "Confidence Score": prediction["score"]
        })

    results_df = pd.DataFrame(results)

    return results_df, classification


def classify_excel(file):

    if file is None:
        return None, "Please upload an Excel file."

    # Load Excel file
    df = pd.read_excel(file)

    # Check requirement description column
    if "requirement_description" not in df.columns:
        return None, (
            "Excel file must contain a "
            "'requirement_description' column."
        )

    results = []

    # Process each requirement
    for requirement in df["requirement_description"]:

        # Handle blank requirements
        if pd.isna(requirement) or not str(requirement).strip():

            row = {}

            for question_id in ["q1", "q2", "q3", "q4", "q5"]:
                row[f"{question_id}_answer"] = None
                row[f"{question_id}_score"] = None

            row["classification"] = "Needs Review"

            results.append(row)
            continue

        # Get model predictions
        predictions = predict_requirement(
            str(requirement),
            model,
            tokenizer
        )

        # Apply GxP classification rule
        classification = classify_requirements(predictions)

        # Prepare prediction results
        row = {}

        for question_id, prediction in predictions.items():

            row[f"{question_id}_answer"] = prediction["answer"]
            row[f"{question_id}_score"] = prediction["score"]

        row["classification"] = classification

        results.append(row)

    # Combine original data with prediction results
    results_df = pd.concat(
        [
            df.reset_index(drop=True),
            pd.DataFrame(results)
        ],
        axis=1
    )

    return results_df, "Excel classification completed successfully."



import gradio as gr

theme = gr.themes.Base(
    primary_hue="orange",
    secondary_hue="teal",
    neutral_hue="stone",
    radius_size="md",
    font=[gr.themes.GoogleFont("Space Grotesk"), "ui-sans-serif", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill="#f7f5f0",
    body_background_fill_dark="#141312",
    block_background_fill="#ffffff",
    block_background_fill_dark="#1e1c1a",
    block_border_color="#1c1917",
    block_border_color_dark="#44403c",
    block_border_width="1.5px",
    block_shadow="4px 4px 0px #1c1917",
    block_shadow_dark="4px 4px 0px #000000",
    button_primary_background_fill="#ea580c",
    button_primary_background_fill_hover="#c2410c",
    button_primary_text_color="#ffffff",
    input_background_fill="#fafaf9",
    input_background_fill_dark="#262320",
)

css = """
/* Subtle paper grain & tactile feel */
.gradio-container {
    background-image: radial-gradient(rgba(28, 25, 23, 0.08) 1px, transparent 0) !important;
    background-size: 16px 16px !important;
}

.dark .gradio-container {
    background-image: radial-gradient(rgba(255, 255, 255, 0.06) 1px, transparent 0) !important;
    background-size: 16px 16px !important;
}

/* Tactile press effect on primary buttons */
button.primary {
    border: 1.5px solid #1c1917 !important;
    box-shadow: 3px 3px 0px #1c1917 !important;
    transition: transform 0.1s ease, box-shadow 0.1s ease !important;
}

button.primary:hover {
    transform: translate(-1px, -1px) !important;
    box-shadow: 4px 4px 0px #1c1917 !important;
}

button.primary:active {
    transform: translate(2px, 2px) !important;
    box-shadow: 1px 1px 0px #1c1917 !important;
}
"""


with gr.Blocks(title="GxP Requirement Classifier", theme=theme,css=css) as demo:

    gr.Markdown(
        """
        # GxP Requirement Classification

        AI-powered classification of business requirements
        using DistilBERT.
        """
    )

    # Individual Classification Tab
    with gr.Tab("Individual Classification"):

        requirement_input = gr.Textbox(
            label="Requirement Description",
            placeholder="Enter your requirement description here...",
            lines=5
        )

        classify_button = gr.Button(
            "Classify Requirement",
            variant="primary"
        )

        individual_results = gr.Dataframe(
            headers=[
                "Question ID",
                "Assessment Question",
                "Predicted Answer",
                "Confidence Score"
            ],
            label="Assessment Predictions",
            interactive=False
        )

        individual_classification = gr.Textbox(
            label="Final Classification",
            interactive=False
        )

        classify_button.click(
            fn=classify_single_requirement,
            inputs=requirement_input,
            outputs=[
                individual_results,
                individual_classification
            ]
        )

    # Excel Bulk Classification Tab
    with gr.Tab("Excel Bulk Classification"):

        excel_input = gr.File(
            label="Upload Excel File",
            file_types=[".xlsx", ".xls"],
            type="filepath"
        )

        excel_button = gr.Button(
            "Classify Excel",
            variant="primary"
        )

        excel_results = gr.Dataframe(
            headers=[
                "requirement_description",
                "q1_answer",
                "q1_score",
                "q2_answer",
                "q2_score",
                "q3_answer",
                "q3_score",
                "q4_answer",
                "q4_score",
                "q5_answer",
                "q5_score",
                "classification"
            ],
            label="Classification Results",
            interactive=False
        )

        excel_status = gr.Textbox(
            label="Status",
            interactive=False
        )

        excel_button.click(
            fn=classify_excel,
            inputs=excel_input,
            outputs=[
                excel_results,
                excel_status
            ]
        )


# --------------------------------------------------
# Launch Application
# --------------------------------------------------

if __name__ == "__main__":
    demo.launch(share=True)
