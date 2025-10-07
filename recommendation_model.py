import pandas as pd
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
import pickle
import os

# Define where we want to save our trained model artifact
MODEL_ARTIFACT_NAME = 'product_similarity_matrix.pkl'

def build_and_save_similarity_model():
    """
    Trains a simple content-based similarity model using TF-IDF and
    Cosine Similarity. This model determines which products are most alike.
    
    We save the necessary components (matrix, index map) for quick loading in the Flask API.
    """
    print("\n--- Starting E-commerce Recommendation Model Training ---")

    # 1. Data Ingestion - gotta grab our mock product catalog
    try:
        # Since product_data.json is in the root, we can load it directly.
        with open('product_data.json', 'r') as f:
            product_list = json.load(f)
    except FileNotFoundError:
        print("ERROR: Missing 'product_data.json'. Please create the mock data file first.")
        # If the data file is missing, we stop here.
        return

    # Convert the list of dictionaries into a Pandas DataFrame - much easier to work with!
    df = pd.DataFrame(product_list)
    
    # 2. Feature Engineering - defining the 'content' that makes items similar
    # We combine descriptive text fields to create a rich vector for comparison.
    df['content_for_ai'] = df['description'] + ' ' + df['category']

    # 3. Vectorization - turning text into numbers the AI can use (TF-IDF)
    # TF-IDF measures the importance of a word in a document relative to the corpus.
    tfidf_converter = TfidfVectorizer(stop_words='english')
    content_matrix = tfidf_converter.fit_transform(df['content_for_ai'])

    # 4. Compute Similarity - the core AI magic
    # Cosine Similarity measures how similar two documents are by the angle between their vectors. 
    cosine_similarity_matrix = linear_kernel(content_matrix, content_matrix)

    # 5. Prepare and Save the Artifacts
    # We store all components needed for the live application:
    model_components = {
        'similarity_matrix': cosine_similarity_matrix,
        # Create a Series to map product 'id' (1, 2, 3...) to the matrix row index (0, 1, 2...)
        'product_to_index_map': pd.Series(df.index, index=df['id']).drop_duplicates(),
        'product_data_frame': df # Storing the DF helps look up names and prices quickly later
    }
    
    # Use pickle to serialize the Python objects into a binary file for fast loading.
    with open(MODEL_ARTIFACT_NAME, 'wb') as file:
        pickle.dump(model_components, file)
    
    print(f"\nModel training complete!")
    print(f"Artifact saved to: {MODEL_ARTIFACT_NAME}. The Flask app will use this.")

if __name__ == '__main__':
    # Standard Python entry point
    build_and_save_similarity_model()
