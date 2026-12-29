# GxP Requirement Classifier

AI-powered classifier for determining whether a business requirement is GxP-related. The application uses a fine-tuned DistilBERT multi-label classification model to evaluate requirements against five GxP assessment questions.

The project includes:

- Single-requirement classification through a Gradio interface
- Bulk classification of Excel files
- Model training and evaluation utilities
- Confidence scores for each assessment question
- Automatic GxP/Non-GxP classification

## Classification Logic

The classifier answers five assessment questions. If any answer is **Yes**, the requirement is classified as **GxP**. Otherwise, it is classified as **Non-GxP**.

| ID | Question |
|---|---|
| Q1 | Does the process impact product safety, quality, identity, strength, or purity? |
| Q2 | Does the process support manufacturing, distribution, or personnel training? |
| Q3 | Does the process control, record, change, monitor, transmit, or decide on product-related data? |
| Q4 | Does the process define the materials used for the product? |
| Q5 | Does the process impact material, batch, component, work-in-progress, or finished-product status? |

- **GxP**: At least one assessment answer is Yes
- **Non-GxP**: All assessment answers are No
- **Needs Review**: The requirement is empty or the classification cannot be completed

## Features

- Individual requirement assessment
- Excel bulk processing
- Five independent Yes/No predictions
- Confidence scores for every prediction
- Downloadable classification results from the Gradio interface
- DistilBERT-based multi-label text classification

## Project Structure

```text
.
├── app.py                  # Gradio application and prediction interface
├── requirements.txt        # Python dependencies
├── src/
│   ├── assessment.py       # GxP questions and classification rules
│   ├── data_handler.py     # Dataset loading and preparation
│   └── model_pipeline.py   # Training, evaluation, and prediction
├── config.py               # Model and training configuration
├── .gitignore
└── README.md
```
## Requirements

- Python 3.9 or newer
- PyTorch-compatible environment
- Internet access when downloading the base model and tokenizer

## Installation

Clone the repository:

```bash
git clone https://github.com/ashuyad/gxp-requirement-classifier.git
cd gxp-requirement-classifier
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```
On Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

Start the Gradio interface:

```bash
python app.py
```

A local URL will be printed in the terminal. The application also attempts to create a public Gradio share link.

## Using the Interface

### Individual Classification

1. Open the **Individual Classification** tab.
2. Enter a requirement description.
3. Select **Classify Requirement**.
4. Review the predicted answer and confidence score for each question.

### Excel Bulk Classification

1. Open the **Excel Bulk Classification** tab.
2. Upload an `.xlsx` or `.xls` file.
3. Ensure the file contains a `requirement_description` column.
4. Select **Classify Excel**.

The resulting data includes:

- `q1_answer` through `q5_answer`
- `q1_score` through `q5_score`
- `classification`

Blank requirement descriptions receive a **Needs Review** classification.

### Example Excel Input

| requirement_description |
|---|
| The system records finished-product batch results. |
| The system generates an internal presentation report. |

## Model Training

Training data must be an Excel file containing:

- `requirement description`
- `Impact Risk`
- `Support Risk`
- `Data Risk`
- `Material Risk`
- `Status Risk`

The five risk columns must contain `Yes` or `No`.

```text
MODEL_SAVE_DIR/
├── config.json
├── model.safetensors
├── tokenizer.json
└── tokenizer_config.json
```
Train the model using `run_training`:

```python
from src.model_pipeline import run_training
run_training("path/to/training_data.xlsx")
```

The training pipeline:

1. Loads and validates the Excel dataset
2. Converts Yes/No labels into five binary labels