import numpy as np
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)

from datasets import Sequence, Value

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)

from src.data_handler import load_and_prepare_dataset

from config import (
    MODEL_NAME,
    NUM_LABELS,
    MAX_LENGTH,
    MODEL_SAVE_DIR,
    CHECKPOINT_DIR,
    LOG_DIR,
    EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    TEST_SIZE,
    VALIDATION_SIZE,
    RANDOM_SEED,
    PREDICTION_THRESHOLD
)


LABEL_NAMES = ["q1", "q2", "q3", "q4", "q5"]

def load_tokenizer(model_name = MODEL_NAME):
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    return tokenizer

def load_model(model_name= MODEL_NAME):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels = NUM_LABELS,
        problem_type = "multi_label_classification",
        id2label = {i: label for i, label in enumerate(LABEL_NAMES)},
        label2id = {label: i for i, label in enumerate(LABEL_NAMES)}
    )

    return model

def tokenize_dataset(dataset, tokenizer):

    def tokenize_function(example):
        return tokenizer(
            example["text"],
            max_length = MAX_LENGTH,
            padding = "max_length",
            truncation = True
        )

    tokenized_dataset = dataset.map(tokenize_function, batched=True)
    if "token_type_ids" in tokenized_dataset.column_names:
        tokenized_dataset = tokenized_dataset.remove_columns(
            ["token_type_ids"]
        )

    tokenized_dataset = tokenized_dataset.cast_column(
        "labels",
        Sequence(Value("float32"))
    )

    return tokenized_dataset

def split_dataset(dataset):

    splits = dataset.train_test_split(
        test_size=TEST_SIZE + VALIDATION_SIZE,
        seed=RANDOM_SEED
    )

    train_dataset = splits["train"]
    remaining_dataset = splits["test"]

    test_fraction = TEST_SIZE / (TEST_SIZE + VALIDATION_SIZE)

    remaining_splits = remaining_dataset.train_test_split(
        test_size=test_fraction,
        seed=RANDOM_SEED
    )
    validation_dataset = remaining_splits["train"]
    test_dataset = remaining_splits["test"]

    columns = ["input_ids", "attention_mask", "labels"]

    train_dataset.set_format(type="torch", columns=columns)
    validation_dataset.set_format(type="torch", columns=columns)
    test_dataset.set_format(type="torch", columns=columns)

    return train_dataset, validation_dataset, test_dataset

def train_model(model, train_dataset, validation_dataset):

    args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_steps=5,
        report_to="none",
        seed=RANDOM_SEED,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        compute_metrics=compute_metrics
    )

    trainer.train()

    return trainer

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    logits = np.clip(logits, -50, 50)
    probabilities = 1 / (1 + np.exp(-logits))

    predictions = (probabilities >= PREDICTION_THRESHOLD).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average=None,
        zero_division=0
    )

    accuracy = accuracy_score(
        labels.reshape(-1),
        predictions.reshape(-1)
    )

    metrics = {"accuracy": accuracy}

    for i in range(NUM_LABELS):
        metrics[f"q{i+1}_precision"] = precision[i]
        metrics[f"q{i+1}_recall"] = recall[i]
        metrics[f"q{i+1}_f1"] = f1[i]

    return metrics

def save_model(trainer, tokenizer, save_path=MODEL_SAVE_DIR):

    trainer.save_model(str(save_path))
    tokenizer.save_pretrained(str(save_path))

    print(f"Model and tokenizer saved to: {save_path}")

def load_trained_model(model_path=MODEL_SAVE_DIR):

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))

    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path)
    )

    return model, tokenizer


def run_training(data_path):

    dataset = load_and_prepare_dataset(data_path)

    tokenizer = load_tokenizer()

    tokenized_dataset = tokenize_dataset(dataset, tokenizer)

    train_dataset, validation_dataset, test_dataset = split_dataset(
        tokenized_dataset
    )

    model = load_model()

    trainer = train_model(
        model,
        train_dataset,
        validation_dataset
    )

    test_results = trainer.evaluate(
        eval_dataset=test_dataset,
        metric_key_prefix="test"
    )

    print("\nTest Results:")
    print(test_results)

    save_model(trainer, tokenizer)

    return trainer, tokenizer, test_results


def predict_requirement(requirement, model, tokenizer):

    model.eval()

    inputs = tokenizer(
        requirement,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH
    )

    device = next(model.parameters()).device

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.sigmoid(outputs.logits).squeeze(0)

    predictions = (
        probabilities >= PREDICTION_THRESHOLD
    ).int()

    results = {}

    for i in range(NUM_LABELS):

        results[LABEL_NAMES[i]] = {
            "answer": "Yes" if predictions[i].item() == 1 else "No",
            "score": round(probabilities[i].item(), 4)
        }

    return results


