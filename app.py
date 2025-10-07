import json
import os
import pandas as pd
import pickle
import numpy as np
import nltk

from flask import Flask, jsonify, request, render_template, url_for
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# --- NLTK Setup ---
def download_nltk_resource(resource_name, resource_path):
    """Checks for an NLTK resource and downloads it if missing."""
    try:
        nltk.data.find(resource_path)
    except LookupError:
        print(f"NLTK resource '{resource_name}' not found. Downloading...")
        try:
            # The download command uses the short name, e.g., 'vader_lexicon'
            nltk.download(resource_name)
            print(f"Successfully downloaded '{resource_name}'.")
        except Exception as e:
            print(f"Error downloading '{resource_name}': {e}")
            
# 1. Ensure vader_lexicon is present (used by SentimentIntensityAnalyzer)
download_nltk_resource('vader_lexicon', 'sentiment/vader_lexicon.zip')
# 2. Ensure stopwords is present (Fixes the user's LookupError)
download_nltk_resource('stopwords', 'corpora/stopwords')

# --- Flask App Initialization ---
app = Flask(__name__)

# --- Global Data Storage ---
PRODUCTS_FILE = 'product_data.json'
MODEL_FILE = 'product_similarity_matrix.pkl'
products = []
similarity_matrix = None
vectorizer = None # Store vectorizer globally if needed for feature inspection

# --- Sentiment Analysis Setup ---
# Initialize VADER (Valence Aware Dictionary and sEntiment Reasoner)
analyzer = SentimentIntensityAnalyzer()
# Get a set of English stop words (This line now runs successfully after the check above)
stop_words = set(stopwords.words('english'))

def load_data():
    """Loads product data and similarity matrix."""
    global products, similarity_matrix, vectorizer
    
    # Load Products
    if not os.path.exists(PRODUCTS_FILE):
        print(f"Error: {PRODUCTS_FILE} not found.")
        return False

    with open(PRODUCTS_FILE, 'r') as f:
        products = json.load(f)

    # Load Similarity Matrix
    if not os.path.exists(MODEL_FILE):
        print(f"Warning: {MODEL_FILE} not found. Run recommendation_model.py first.")
        similarity_matrix = None
        return True # Can still run, just without recommendations

    try:
        with open(MODEL_FILE, 'rb') as f:
            data = pickle.load(f)
            similarity_matrix = data['similarity_matrix']
            vectorizer = data['vectorizer']
            # Re-index similarity matrix by product ID for easy lookup
            if 'product_ids' in data:
                # Create a mapping from product ID to its index in the matrix
                app.config['ID_TO_INDEX'] = {pid: i for i, pid in enumerate(data['product_ids'])}
            else:
                 app.config['ID_TO_INDEX'] = {}
            
    except Exception as e:
        print(f"Error loading model file: {e}")
        similarity_matrix = None
    
    return True

def analyze_sentiment(reviews):
    """Analyzes a list of reviews and returns overall sentiment ('Positive', 'Negative', 'Neutral')."""
    if not reviews:
        return "Neutral"
    
    compound_scores = []
    for review in reviews:
        vs = analyzer.polarity_scores(review)
        compound_scores.append(vs['compound'])
        
    # Calculate the average compound score
    avg_compound_score = sum(compound_scores) / len(compound_scores)
    
    # Classify sentiment based on average compound score
    if avg_compound_score >= 0.05:
        return "Positive"
    elif avg_compound_score <= -0.05:
        return "Negative"
    else:
        return "Neutral"

def format_product_data(product_list):
    """
    Formats the product catalog into a concise string for the LLM or chat logic.
    Used to provide context for conversational queries.
    """
    data_lines = []
    for p in product_list:
        data_lines.append(f"ID:{p['id']}, Name:'{p['name']}', Price:{p['price']}, Category:'{p['category']}', Description:'{p['description']}', Sentiment:'{analyze_sentiment(p.get('reviews', []))}'")
    return "\n".join(data_lines)

# --- API Routes ---

@app.route('/')
def index():
    """Renders the main HTML page."""
    return render_template('index.html')

@app.route('/api/products', methods=['GET'])
def get_products():
    """
    Returns all products with attached sentiment insights and static image URLs.
    """
    products_with_insights = []
    for product in products:
        # 1. Attach sentiment analysis
        sentiment = analyze_sentiment(product.get('reviews', []))
        product['sentiment_insight'] = sentiment

        # 2. Attach robust image URL using Flask's url_for
        filename = product.get('image_file')
        if filename:
            # Use url_for to let Flask generate the correct path to the static file
            product['image_url'] = url_for('static', filename=f'images/{filename}')
        else:
            # Fallback for products without an image file defined
            product['image_url'] = url_for('static', filename='images/default.jpg') 
            
        products_with_insights.append(product)
        
    return jsonify(products_with_insights)

@app.route('/api/recommendations/<int:product_id>', methods=['GET'])
def get_recommendations(product_id):
    """
    Returns 4 product recommendations based on similarity to the given product_id.
    """
    if similarity_matrix is None or not app.config['ID_TO_INDEX']:
        # If the model didn't load, return a simple list of other products
        return jsonify([p for p in products if p['id'] != product_id][:4])

    # 1. Get the index of the current product
    product_index = app.config['ID_TO_INDEX'].get(product_id)
    if product_index is None:
        return jsonify([])

    # 2. Get the similarity scores for this product
    similarity_scores = list(enumerate(similarity_matrix[product_index]))
    
    # 3. Sort the products by similarity score in descending order
    # Skip the first element as it's the product itself (score of 1.0)
    sorted_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)[1:5] 
    
    recommended_product_ids = []
    for index, score in sorted_scores:
        # Find the product ID corresponding to the index
        for pid, i in app.config['ID_TO_INDEX'].items():
            if i == index:
                recommended_product_ids.append(pid)
                break

    # 4. Fetch the full product details for the recommendations
    recommendations = []
    for pid in recommended_product_ids:
        product = next((p for p in products if p['id'] == pid), None)
        if product:
            # Add the image URL to the recommended product
            filename = product.get('image_file')
            if filename:
                product['image_url'] = url_for('static', filename=f'images/{filename}')
            else:
                 product['image_url'] = url_for('static', filename='images/default.jpg') 
                 
            # Add sentiment insight for context
            sentiment = analyze_sentiment(product.get('reviews', []))
            product['sentiment_insight'] = sentiment
            
            recommendations.append(product)
            
    return jsonify(recommendations)

@app.route('/api/chat', methods=['POST'])
def chat_with_ai():
    """
    Handles user chat queries. Can filter products or provide conversational answers.
    
    NOTE: In a real application, the prompt would be sent to the Gemini API here 
    with the product context included in the system instruction or prompt.
    """
    data = request.get_json()
    user_query = data.get('query', '').lower()
    
    # Simple logic for demonstrating product filtering 
    if 'cheap' in user_query or 'under' in user_query:
        # Example filter: find items under $30
        filtered_products = [p for p in products if p['price'] < 30.0]
        
        product_names = [p['name'] for p in filtered_products]
        
        # Prepare response for frontend
        return jsonify({
            "response_type": "filter",
            "message": f"I found {len(filtered_products)} products under $30. Take a look!",
            "product_ids": [p['id'] for p in filtered_products] # Return IDs for filtering on the frontend
        })
        
    elif 'headphone' in user_query or 'electronics' in user_query:
        # Example filter: find items in Electronics category
        filtered_products = [p for p in products if p['category'].lower() == 'electronics']
        
        # Prepare response for frontend
        return jsonify({
            "response_type": "filter",
            "message": f"Here are the {len(filtered_products)} electronics products I found.",
            "product_ids": [p['id'] for p in filtered_products]
        })
        
    else:
        # Mock conversational response for complex queries
        response_message = f"I'm sorry, my current model is focused on filtering products by price or category. But I can tell you about our {len(products)} products! Try asking 'show me cheap items' or 'electronics'."
        
        # In a real setup, this would be the Gemini API call:
        # system_prompt = "You are a friendly e-commerce chatbot. The current product catalog is: " + format_product_data(products)
        # response = make_gemini_api_call(system_prompt, user_query)
        # return jsonify({"response_type": "text", "message": response.text})
        
        return jsonify({
            "response_type": "text",
            "message": response_message
        })


# --- App Setup and Run ---
if __name__ == '__main__':
    if load_data():
        print("Data loaded successfully.")
        # Running in a development context, host is 0.0.0.0 for external access
        app.run(host='0.0.0.0', port=5000, debug=False)
