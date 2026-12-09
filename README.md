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