from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import os
import json
from preprocess import TextPreprocessor

app = Flask(__name__)
CORS(app)

# Global variables for models
models = {}
preprocessor = TextPreprocessor()

def load_models():
    """Load trained models"""
    global models
    try:
        with open('models/svm_model.pkl', 'rb') as f:
            models['svm'] = pickle.load(f)
        
        with open('models/lda_model.pkl', 'rb') as f:
            models['lda'] = pickle.load(f)
            
        with open('models/vectorizer.pkl', 'rb') as f:
            models['vectorizer'] = pickle.load(f)
            
        with open('models/label_names.pkl', 'rb') as f:
            models['label_names'] = pickle.load(f)
            
        print("✅ Models loaded successfully!")
        return True
        
    except FileNotFoundError as e:
        print(f"❌ Models not found: {e}")
        print("💡 Please run train_models.py first")
        return False

@app.route('/api/predict', methods=['POST'])
def predict_topic():
    """API endpoint for topic prediction"""
    try:
        data = request.json
        text = data.get('text', '')
        method = data.get('method', 'svm')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        if not models:
            return jsonify({'error': 'Models not loaded. Please train models first.'}), 500
        
        # Preprocess text
        cleaned_text = preprocessor.clean_text(text)
        
        if method == 'svm':
            # SVM classification
            X = models['vectorizer'].transform([cleaned_text])
            prediction = models['svm'].predict(X)[0]
            probabilities = models['svm'].predict_proba(X)[0]
            
            topic_name = models['label_names'][prediction]
            confidence = float(probabilities[prediction])
            
            result = {
                'method': 'SVM Classification',
                'topic': topic_name,
                'confidence': confidence,
                'all_probabilities': {
                    name: float(prob) 
                    for name, prob in zip(models['label_names'], probabilities)
                }
            }
            
        elif method == 'lda':
            # LDA topic modeling
            X = models['vectorizer'].transform([cleaned_text])
            topic_distribution = models['lda'].transform(X)[0]
            dominant_topic = np.argmax(topic_distribution)
            confidence = float(topic_distribution[dominant_topic])
            
            # Get top words for the topic
            feature_names = models['vectorizer'].vectorizer.get_feature_names_out()
            topics = models['lda'].get_topics(feature_names, n_words=8)
            top_words = topics[dominant_topic][1]
            
            result = {
                'method': 'LDA Topic Modeling',
                'topic': f'Topic {dominant_topic + 1}',
                'confidence': confidence,
                'top_words': top_words,
                'topic_distribution': {
                    f'Topic {i+1}': float(prob) 
                    for i, prob in enumerate(topic_distribution)
                }
            }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/results', methods=['GET'])
def get_results():
    """API endpoint to get evaluation results"""
    try:
        results_path = 'experiments/results/evaluation_results.json'
        
        if os.path.exists(results_path):
            with open(results_path, 'r') as f:
                results_data = json.load(f)
            
            return jsonify(results_data)
        else:
            return jsonify({'error': 'Results not available. Train models first.'}), 404
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/sample_predictions', methods=['GET'])
def get_sample_predictions():
    """API endpoint to get sample predictions"""
    try:
        results_path = 'experiments/results/evaluation_results.json'
        
        if os.path.exists(results_path):
            with open(results_path, 'r') as f:
                results_data = json.load(f)
            
            sample_predictions = results_data.get('sample_predictions', [])
            return jsonify({'sample_predictions': sample_predictions})
        else:
            return jsonify({'error': 'Sample predictions not available.'}), 404
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/models', methods=['GET'])
def get_models():
    """Get available models"""
    return jsonify({
        'available_models': ['svm', 'lda'],
        'models_loaded': bool(models),
        'loaded_models': list(models.keys()) if models else []
    })

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'models_loaded': bool(models),
        'message': 'Topic Identification API is running'
    })

@app.route('/api/visualizations', methods=['GET'])
def get_visualizations():
    """Get available visualization files"""
    try:
        viz_files = []
        results_dir = 'experiments/results'
        
        if os.path.exists(results_dir):
            for file in os.listdir(results_dir):
                if file.endswith(('.png', '.jpg', '.jpeg')):
                    viz_files.append(file)
        
        return jsonify({
            'visualizations': viz_files,
            'base_url': '/static/results/'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("🚀 Starting Topic Identification Server...")
    
    # Load models on startup
    models_loaded = load_models()
    
    if models_loaded:
        print("✅ All systems ready! Server starting on http://127.0.0.1:5000")
    else:
        print("⚠️  Models not loaded. Please train models first using train_models.py")
    
    app.run(debug=True, port=5000)