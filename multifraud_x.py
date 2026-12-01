"""
MultiFraud-X: Combined Financial Fraud Detection Starter
=======================================================

One-file starter script for an academic project. No dataset is bundled.

Install:
    pip install pandas numpy scikit-learn networkx matplotlib

Run:
    python multifraud_x.py --data path/to/your_transactions.csv

Optional column arguments:
    --label is_fraud
    --source source_account
    --destination destination_account

The CSV must contain a binary target column (0 = legitimate, 1 = fraud).
The source/destination columns are optional; if supplied and present, the
script builds an illustrative account transaction graph.

This starter trains tabular ML baselines. It does NOT yet train a GCN/GAT/
FraudGT model. A GCN architecture template is included at the bottom and
requires PyTorch Geometric. Add a leakage-safe graph training pipeline before
reporting graph-model results.

Important:
- Do not include private/customer data in a public GitHub repository.
- Remove identifiers and post-event fields from predictive features unless
  their use is justified.
- For time-dependent data, use chronological train/test splitting.
- A graph connection or shared identifier is not proof of fraud.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import networkx as nx

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)


def load_data(csv_path: str) -> pd.DataFrame:
    """Load a user-provided CSV file. No dataset is included in this project."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("The supplied CSV contains no rows.")
    return df


def build_account_graph(
    df: pd.DataFrame,
    source_col: Optional[str],
    destination_col: Optional[str],
) -> Optional[nx.DiGraph]:
    """Build a directed graph from sender-to-receiver transaction columns."""
    if not source_col or not destination_col:
        print("Graph step skipped: source/destination columns were not supplied.")
        return None

    missing = [c for c in (source_col, destination_col) if c not in df.columns]
    if missing:
        print(f"Graph step skipped: columns not found: {missing}")
        return None

    graph = nx.DiGraph()
    for row in df[[source_col, destination_col]].dropna().itertuples(index=False):
        source, destination = str(row[0]), str(row[1])
        graph.add_node(source, node_type="account")
        graph.add_node(destination, node_type="account")
        if graph.has_edge(source, destination):
            graph[source][destination]["transaction_count"] += 1
        else:
            graph.add_edge(source, destination, transaction_count=1)

    print("\nACCOUNT GRAPH SUMMARY")
    print(f"Nodes (accounts): {graph.number_of_nodes():,}")
    print(f"Edges (directed relationships): {graph.number_of_edges():,}")
    return graph


def prepare_features(
    df: pd.DataFrame,
    label_col: str,
    excluded_cols: list[str],
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate target from predictors and exclude identifier columns."""
    if label_col not in df.columns:
        raise ValueError(
            f"Target column '{label_col}' was not found. "
            f"Available columns: {list(df.columns)}"
        )

    y = pd.to_numeric(df[label_col], errors="coerce")
    valid = y.notna()
    df = df.loc[valid].copy()
    y = y.loc[valid].astype(int)

    labels = set(y.unique())
    if not labels.issubset({0, 1}):
        raise ValueError(
            f"Target '{label_col}' must contain only 0 and 1; found {sorted(labels)}"
        )
    if y.nunique() < 2:
        raise ValueError("The target column must contain both classes: 0 and 1.")

    drop_cols = [label_col] + [c for c in excluded_cols if c in df.columns]
    X = df.drop(columns=drop_cols)

    # Drop columns that are entirely empty.
    X = X.dropna(axis=1, how="all")
    if X.shape[1] == 0:
        raise ValueError("No feature columns remain after excluding target/IDs.")

    # Convert datetime columns to numeric timestamps.
    for col in X.columns:
        if pd.api.types.is_datetime64_any_dtype(X[col]):
            X[col] = X[col].astype("int64") / 1e9

    return X, y


def train_and_evaluate(X: pd.DataFrame, y: pd.Series, output_dir: Path) -> dict:
    """Train Logistic Regression and Random Forest baseline models."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    numeric_cols = X_train.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]

    transformers = []
    if numeric_cols:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("numeric", numeric_pipeline, numeric_cols))

    if categorical_cols:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", categorical_pipeline, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    for model_name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("model", estimator),
        ])
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
            "pr_auc_average_precision": float(
                average_precision_score(y_test, probabilities)
            ),
            "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
            "classification_report": classification_report(
                y_test, predictions, zero_division=0, output_dict=True
            ),
        }
        results[model_name] = metrics

        print(f"\n{'=' * 55}\n{model_name}\n{'=' * 55}")
        print(f"Precision : {metrics['precision']:.4f}")
        print(f"Recall    : {metrics['recall']:.4f}")
        print(f"F1-score  : {metrics['f1_score']:.4f}")
        print(f"PR-AUC    : {metrics['pr_auc_average_precision']:.4f}")
        print("Confusion matrix:")
        print(np.array(metrics["confusion_matrix"]))

    result_file = output_dir / "evaluation_results.json"
    result_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nEvaluation results saved to: {result_file.resolve()}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MultiFraud-X combined fraud detection starter script"
    )
    parser.add_argument("--data", required=True, help="Path to your own CSV dataset")
    parser.add_argument("--label", default="is_fraud", help="Binary target column")
    parser.add_argument("--source", default=None, help="Optional sender/account column")
    parser.add_argument(
        "--destination", default=None, help="Optional receiver/account column"
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        help="Optional columns to exclude from model features, e.g. transaction_id",
    )
    parser.add_argument("--output", default="outputs", help="Output folder")
    args = parser.parse_args()

    df = load_data(args.data)
    print(f"Loaded {len(df):,} rows and {len(df.columns):,} columns.")
    print("Dataset is supplied by the user; no dataset is bundled with this script.")

    # Build the graph for relational inspection. The graph is not yet fed into
    # the tabular baseline classifiers.
    build_account_graph(df, args.source, args.destination)

    excluded = list(args.exclude)
    if args.source:
        excluded.append(args.source)
    if args.destination:
        excluded.append(args.destination)

    X, y = prepare_features(df, args.label, excluded)
    print(f"\nFeatures used for baseline models: {X.shape[1]}")
    print(f"Legitimate transactions (0): {(y == 0).sum():,}")
    print(f"Fraudulent transactions (1): {(y == 1).sum():,}")

    train_and_evaluate(X, y, Path(args.output))


if __name__ == "__main__":
    main()


# OPTIONAL GCN ARCHITECTURE TEMPLATE
# ---------------------------------
# Install a compatible PyTorch + PyTorch Geometric version before uncommenting
# and using this section. This is only a model architecture, not a full GCN
# training pipeline; it needs node features, edge_index, labels, data splits,
# optimizer, loss function and evaluation.
#
# import torch
# import torch.nn.functional as F
# from torch import nn
# from torch_geometric.nn import GCNConv
#
# class TransactionGCN(nn.Module):
#     def __init__(self, input_dim: int, hidden_dim: int = 32, classes: int = 2):
#         super().__init__()
#         self.conv1 = GCNConv(input_dim, hidden_dim)
#         self.conv2 = GCNConv(hidden_dim, hidden_dim)
#         self.output = nn.Linear(hidden_dim, classes)
#
#     def forward(self, x, edge_index):
#         x = F.relu(self.conv1(x, edge_index))
#         x = F.dropout(x, p=0.3, training=self.training)
#         x = F.relu(self.conv2(x, edge_index))
#         return self.output(x)
