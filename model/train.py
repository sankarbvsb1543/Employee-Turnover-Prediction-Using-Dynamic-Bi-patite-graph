# -*- coding:utf-8 -*-
__author__ = 'batch_5'

import os
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from embedding import Embedding
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.decomposition import PCA
from tqdm import trange


def plot_metrics(y_test, y_pred, output_dir):
    """Plot evaluation metrics: AUC ROC and Confusion Matrix."""
    fpr, tpr, _ = metrics.roc_curve(y_test, y_pred)
    auc_score = metrics.auc(fpr, tpr)
    confusion = metrics.confusion_matrix(y_test, y_pred)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Plot AUC ROC
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"AUC ROC = {auc_score:.4f}")
    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "auc_roc_curve.png"))
    plt.close()

    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(confusion, annot=True, fmt="d", cmap="Blues", xticklabels=["Stayed", "Left"], yticklabels=["Stayed", "Left"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
    plt.close()

    print(f"Evaluation plots saved in {output_dir}")


def plot_embeddings(embeddings, output_dir, method="pca"):
    """Visualize embeddings using PCA."""
    embedding_values = list(embeddings.values())
    labels = list(embeddings.keys())

    # Reduce dimensions using PCA
    pca = PCA(n_components=2)
    reduced_embeddings = pca.fit_transform(embedding_values)

    # Plot reduced embeddings
    plt.figure(figsize=(8, 6))
    plt.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], s=5)
    for i, label in enumerate(labels):
        plt.annotate(label, (reduced_embeddings[i, 0], reduced_embeddings[i, 1]), fontsize=6, alpha=0.6)
    plt.title(f"PCA Visualization of Embeddings")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"pca_embeddings.png"))
    plt.close()

    print(f"Embedding visualization saved in {output_dir}")


def link_prediction(user_embeddings, item_embeddings, train_file, test_file, output_dir):
    """Performs link prediction using embeddings and advanced classifiers."""
    print("\nStarting link prediction...")

    # Convert embeddings to DataFrames
    user_embeddings = pd.DataFrame.from_dict(user_embeddings, orient="index")
    user_embeddings.columns = [f"Dim{i+1}" for i in range(user_embeddings.shape[1])]
    user_embeddings.index.name = "User ID"

    item_embeddings = pd.DataFrame.from_dict(item_embeddings, orient="index")
    item_embeddings.columns = [f"Dim{i+1}" for i in range(item_embeddings.shape[1])]
    item_embeddings.index.name = "Item ID"

    # Load training and testing data
    if not os.path.exists(train_file) or not os.path.exists(test_file):
        raise FileNotFoundError(f"Training or testing file missing: {train_file}, {test_file}")
    
    train = pd.read_csv(train_file, header=None)
    test = pd.read_csv(test_file, header=None)

    # Combine user and item embeddings
    user_vec_dict = user_embeddings.to_dict(orient='index')
    item_vec_dict = item_embeddings.to_dict(orient='index')

    print("\nGenerating features...")
    for i in trange(len(user_embeddings.columns), desc="Creating features"):
        train[f'user_vec_{i}'] = train[0].map(lambda x: user_vec_dict.get(x, {}).get(f'Dim{i+1}', 0))
        train[f'item_vec_{i}'] = train[1].map(lambda x: item_vec_dict.get(x, {}).get(f'Dim{i+1}', 0))
        test[f'user_vec_{i}'] = test[0].map(lambda x: user_vec_dict.get(x, {}).get(f'Dim{i+1}', 0))
        test[f'item_vec_{i}'] = test[1].map(lambda x: item_vec_dict.get(x, {}).get(f'Dim{i+1}', 0))

    y_train = train.pop(2)
    y_test = test.pop(2)
    train.drop([0, 1], axis=1, inplace=True)
    test.drop([0, 1], axis=1, inplace=True)

    # Fill missing values
    X_train = train.fillna(0.0)
    X_test = test.fillna(0.0)

    # Split into training and validation sets for better model evaluation
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

    print("\nTraining Random Forest Model...")
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_val)

    # Evaluate the model
    fpr, tpr, _ = metrics.roc_curve(y_val, y_pred)
    average_precision = metrics.average_precision_score(y_val, y_pred)
    classification_report = metrics.classification_report(y_val, y_pred)

    print("\n=== Evaluation Metrics ===")
    print(f"AUC ROC: {metrics.auc(fpr, tpr):.4f}")
    print(f"Average Precision: {average_precision:.4f}")
    print("\nClassification Report:")
    print(classification_report)

    # Save predictions
    predictions = pd.DataFrame({'True Label': y_val, 'Predicted Label': y_pred})
    os.makedirs(output_dir, exist_ok=True)
    predictions.to_csv(os.path.join(output_dir, "link_predictions.csv"), index=False)
    print(f"\nPredictions saved to {os.path.join(output_dir, 'link_predictions.csv')}")

    # Plot metrics
    plot_metrics(y_val, y_pred, output_dir)


if __name__ == "__main__":
    # File paths for input data
    graph_file = r'../data/Amazon/amazon_bg.txt'
    user_file = r'../data/Amazon/amazon_user.txt'
    item_file = r'../data/Amazon/amazon_item.txt'
    train_file = r'../data/Amazon/amazon_train.csv'
    test_file = r'../data/Amazon/amazon_test.csv'
    output_dir = r'../output'

    # Validate graph file
    if not os.path.exists(graph_file):
        raise FileNotFoundError(f"Graph file not found: {graph_file}")

    print("\nLoading graph data...")
    G = nx.read_weighted_edgelist(graph_file, create_using=nx.Graph(), nodetype=str)

    # Initialize and train embeddings
    embedding_model = Embedding(
        G, 
        user_file=user_file, 
        item_file=item_file, 
        walk_length=15, 
        num_walks=80, 
        workers=4
    )

    print("\nTraining embeddings...")
    embedding_model.train(embed_size=64, window_size=5, epochs=5, workers=4)

    # Get and save embeddings
    print("\nExtracting embeddings...")
    user_embeddings, item_embeddings = embedding_model.get_embeddings(output_dir=output_dir)

    # Perform link prediction
    link_prediction(user_embeddings, item_embeddings, train_file, test_file, output_dir)

    # Visualize embeddings
    plot_embeddings(user_embeddings, output_dir, method="pca")
