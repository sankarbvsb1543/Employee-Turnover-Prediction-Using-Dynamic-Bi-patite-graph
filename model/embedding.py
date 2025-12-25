import os
import pandas as pd
from node2vec import Node2Vec
from gensim.models import Word2Vec

class Embedding:
    def __init__(self, G, user_file, item_file, walk_length, num_walks, workers=4):
        self.G = G
        self.user_embeddings = {}
        self.item_embeddings = {}
        self.user_nodes, self.item_nodes = self.read_nodes(user_file, item_file)
        
        # Initialize Node2Vec with parameters
        self.node2vec = Node2Vec(G, dimensions=64, walk_length=walk_length, num_walks=num_walks, workers=workers, p=1, q=1)

        # Generate walks
        self.walks = self.node2vec.walks

    def read_nodes(self, user_file, item_file):
        """Reads user and item nodes from specified files."""
        if not os.path.exists(user_file) or not os.path.exists(item_file):
            raise FileNotFoundError("User or item node file not found.")
        
        # Read user nodes
        with open(user_file, 'r') as f:
            user_nodes = [line.strip() for line in f.readlines()]

        # Read item nodes
        with open(item_file, 'r') as f:
            item_nodes = [line.strip() for line in f.readlines()]

        return user_nodes, item_nodes

    def train(self, embed_size=128, window_size=5, epochs=5, workers=4, **kwargs):
        """Trains the Word2Vec model to generate node embeddings."""
        # Train the model using the Node2Vec walks
        model = Word2Vec(self.walks, vector_size=embed_size, window=window_size, min_count=1, sg=1, workers=workers, epochs=epochs)

        # Extract user and item embeddings from the trained model
        self.user_embeddings = {node: model.wv[node].tolist() for node in self.user_nodes if node in model.wv}
        self.item_embeddings = {node: model.wv[node].tolist() for node in self.item_nodes if node in model.wv}

        print("Training complete.")
        return model

    def get_embeddings(self, output_dir):
        """Returns user and item embeddings, saving them to CSV."""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Save embeddings to CSV
        user_df = pd.DataFrame(self.user_embeddings).transpose()
        user_df.columns = [f"Dim{i+1}" for i in range(user_df.shape[1])]
        user_df.index.name = "User ID"
        user_df.to_csv(os.path.join(output_dir, "user_embeddings.csv"))

        item_df = pd.DataFrame(self.item_embeddings).transpose()
        item_df.columns = [f"Dim{i+1}" for i in range(item_df.shape[1])]
        item_df.index.name = "Item ID"
        item_df.to_csv(os.path.join(output_dir, "item_embeddings.csv"))

        return self.user_embeddings, self.item_embeddings
