import pandas as pd
import os
import random
def preprocess_data():
# Define file paths
input_file = r'D:/Major Project/DBGE-master - Improved/data/Amazon/turnover.csv'
output_file = r'../data/bipartite_graph.txt'

# Step 1: Load the dataset with encoding handling
try:
    data = pd.read_csv(input_file, encoding='utf-8')  # Default encoding
except UnicodeDecodeError:
    print("UTF-8 decoding failed, trying 'ISO-8859-1' encoding.")
    data = pd.read_csv(input_file, encoding='ISO-8859-1')  # Fallback encoding

# Step 2: Inspect and clean columns
print("\nInspecting dataset...")
print(f"Columns available: {data.columns.tolist()}")

# Verify required columns exist
required_columns = ['stag', 'industry', 'profession', 'age']
if not all(col in data.columns for col in required_columns):
    raise ValueError(f"Dataset must contain the following columns: {required_columns}")

# Step 3: Map user and item
# Generate random unique IDs for users prefixed with 'u'
data['user'] = ['u' + str(random.randint(1000, 9999)) for _ in range(len(data))]

# Item: Combine 'industry' and 'profession' for unique item representation
data['item'] = data['industry'] + "_" + data['profession']

# Step 4: Generate label
# Use 'age' to create a synthetic label (e.g., younger vs. older employees)
threshold_age = data['age'].mean()  # Calculate mean age as threshold
data['label'] = (data['age'] > threshold_age).astype(int)

# Step 5: Prepare bipartite graph data
bipartite_data = data[['user', 'item', 'label']]
bipartite_data.columns = ['user', 'item', 'weight']  # Rename for graph format

# Check if the graph data is empty
if bipartite_data.empty:
    print("Bipartite graph data is empty. No edges to save.")
    exit()

# Step 6: Save the bipartite graph
os.makedirs(os.path.dirname(output_file), exist_ok=True)  # Ensure output directory exists
bipartite_data.to_csv(output_file, sep=' ', index=False, header=False)

# Confirmation message
print(f"Bipartite graph saved to {output_file} with {len(bipartite_data)} rows.")
