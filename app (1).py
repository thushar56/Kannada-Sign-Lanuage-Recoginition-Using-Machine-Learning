import logging
logging.basicConfig(level=logging.DEBUG)
import os
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import torch
import joblib
import json
import io
import psutil
import traceback
import sys
from contextlib import redirect_stdout
from collections import Counter, deque
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from torchsummary import summary
import cv2
import mediapipe as mp
import pygame
import threading
from PIL import Image, ImageDraw, ImageFont
from gtts import gTTS

sign_recognizer = None  # global variable

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Initialize Flask app
app = Flask(__name__)
CORS(app, origins=["http://localhost:8000"])

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Initialize pygame for audio
pygame.mixer.init()

# Define paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Letter model paths
LETTER_MODEL_DIR = r'E:\Projects\kannada_sign_project\trained_model'
CLASSES_PATH = os.path.join(LETTER_MODEL_DIR, 'classes.npy')
SCALER_PATH = os.path.join(LETTER_MODEL_DIR, 'scaler.pkl')
LETTER_MODEL_PATH = os.path.join(LETTER_MODEL_DIR, 'final_model')

# Word model paths
WORD_MODEL_PATH = os.path.join(BASE_DIR, 'model', 'video_model', 'video_model.h5')
AUDIO_DIR = os.path.join(BASE_DIR, 'audio')
FONT_PATH = r"C:\Users\savem\OneDrive\Desktop\kannada_sign_project\scripts\NotoSansKannada-VariableFont_wdth,wght.ttf"
TEMP_DIR = os.path.join(BASE_DIR, 'temp')

# Create temp directory if it doesn't exist
if not os.path.exists(TEMP_DIR):
    os.makedirs(TEMP_DIR)

# Define the Kannada words (classes)
kannada_words = [
    "ಆಡು", "ಇದೀಯ", "ಇಲ್ಲ", "ಇಲ್ಲಿ", "ಇವತ್ತು", "ಎಲ್ಲಿ", "ಏಕೆ", "ಏನು", 
    "ಕುಳಿತುಕೊ", "ಕೇಳು", "ಗಲಾಟೆ", "ಜೊತೆ", "ತಿಂದೆ", "ತೆಗೆದುಕೋ", "ನಾನು", 
    "ನಿಧಾನವಾಗಿ", "ನಿನ್ನ", "ನೀನು", "ಪುಸ್ತಕ", "ಬಂದರು", "ಮಾಡಬೇಡಿ", "ಮಾತು", 
    "ಯಾರು", "ವಾಸವಾಗಿ", "ಸುಮ್ಮನೆ", "ಹೆಚ್ಚು", "ಹೋಗಿದ್ದೆ"
]

# Global variables
letter_model = None
word_model = None
scaler = None
classes = None
start_time = time.time()  # For uptime tracking
SOFTMAX_TEMPERATURE = 0.7

@app.route('/api/clear_sentence', methods=['POST'])
def clear_sentence():
    if sign_recognizer is not None:
        sign_recognizer.sentence = []
        sign_recognizer.sentence_confirmed = False
        sign_recognizer.sentence_confirmation_time = None
    return jsonify({"status": "cleared"})

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    try:
        # Check if models are loaded
        letter_loaded = letter_model is not None
        word_loaded = word_model is not None
        
        # Check GPU availability
        gpu_available = torch.cuda.is_available()
        gpu_info = {}
        if gpu_available:
            gpu_info = {
                "name": torch.cuda.get_device_name(0),
                "memory_allocated": f"{torch.cuda.memory_allocated(0) / 1024**2:.2f} MB",
                "memory_reserved": f"{torch.cuda.memory_reserved(0) / 1024**2:.2f} MB",
                "max_memory": f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
            }
        
        return jsonify({
            "status": "healthy",
            "models": {
                "letter_model": {
                    "loaded": letter_loaded,
                    "type": str(type(letter_model)) if letter_loaded else None
                },
                "word_model": {
                    "loaded": word_loaded,
                    "type": str(type(word_model)) if word_loaded else None
                }
            },
            "gpu": {
                "available": gpu_available,
                "info": gpu_info if gpu_available else None
            },
            "memory_usage": {
                "rss": f"{psutil.Process().memory_info().rss / 1024**2:.2f} MB"
            },
            "uptime": f"{time.time() - start_time:.2f} seconds"
        })
    except Exception as e:
        logging.error(f"Error in health check: {e}")
        return jsonify({"status": "unhealthy", "error": str(e)}), 500

@app.route('/api/test', methods=['GET', 'POST'])
def test_endpoint():
    """Simple test endpoint to verify server is working"""
    try:
        if request.method == 'POST':
            try:
                data = request.json
                print("Received test data:", data)
                return jsonify({
                    "status": "success",
                    "message": "POST request received",
                    "data_received": data
                })
            except Exception as json_error:
                print(f"Error parsing JSON: {json_error}")
                return jsonify({
                    "status": "error",
                    "message": f"Error parsing JSON: {str(json_error)}",
                    "raw_data": str(request.get_data())
                }), 400
        else:
            return jsonify({
                "status": "success",
                "message": "GET request received"
            })
    except Exception as e:
        print(f"Error in test endpoint: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/api/models/reload', methods=['POST'])
def reload_models():
    """Endpoint to reload models"""
    try:
        global letter_model, word_model, scaler, classes
        
        # Clear existing models
        if letter_model is not None:
            del letter_model
        if word_model is not None:
            del word_model
        
        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Reset variables
        letter_model = None
        word_model = None
        
        # Reload models
        success = load_models()
        
        if success:
            return jsonify({
                "status": "success",
                "message": "Models reloaded successfully"
            })
        else:
            return jsonify({
                "status": "error",
                "message": "Failed to reload models"
            }), 500
    except Exception as e:
        logging.error(f"Error reloading models: {e}")
        return jsonify({"status": "error", "error": str(e)}), 500

@app.route('/api/models/info', methods=['GET'])
def model_info():
    """Get information about loaded models"""
    try:
        letter_info = {}
        if letter_model is not None:
            letter_info = {
                "type": str(type(letter_model)),
                "loaded": True,
                "classes": classes.tolist() if isinstance(classes, np.ndarray) else classes,
                "num_classes": len(classes)
            }
            
        word_info = {}
        if word_model is not None:
            word_info = {
                "type": str(type(word_model)),
                "loaded": True,
                "classes": kannada_words,
                "num_classes": len(kannada_words)
            }
            
        return jsonify({
            "letter_model": letter_info,
            "word_model": word_info,
            "scaler": {
                "loaded": scaler is not None,
                "type": str(type(scaler)) if scaler is not None else None
            }
        })
    except Exception as e:
        logging.error(f"Error getting model info: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/clear', methods=['POST'])
def clear_prediction():
    """Clear the last stable prediction"""
    global current_stable_prediction
    current_stable_prediction = None
    return jsonify({"status": "cleared"})

@app.route('/api/webcam_word_recognition', methods=['GET'])
def webcam_word_recognition():
    """Serve the webcam word recognition page"""
    return render_template('webcam_word.html')

@app.route('/')
def index():
    """Serve the main application page"""
    return render_template('index.html')

@app.route('/demo')
def demo():
    """Serve the demo page"""
    return render_template('demo.html')

@app.route('/about')
def about():
    """Serve the about page"""
    return render_template('about.html')

@app.route('/api/docs')
def api_docs():
    """Serve API documentation"""
    return render_template('api_docs.html')

@app.errorhandler(404)
def page_not_found(e):
    """Handle 404 errors"""
    return render_template('404.html'), 404

@app.errorhandler(500)
def server_error(e):
    """Handle 500 errors"""
    logging.error(f"Server error: {e}")
    return render_template('500.html'), 500

@app.route('/api/run_webcam_word_recognition', methods=['POST'])
def run_webcam_word_recognition():
    """Run webcam word recognition in a separate thread"""
    try:
        # Start webcam word recognition in a separate thread
        def webcam_thread():
            try:
                # Open webcam
                cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    logging.error("Error: Could not open webcam.")
                    print("Error: Could not open webcam.")
                    return
                            
                logging.info("Starting webcam word recognition. Press 'q' to quit.")
                print("Starting webcam word recognition. Press 'q' to quit.")
                            
                while cap.isOpened():
                    # Read frame from webcam
                    ret, frame = cap.read()
                    if not ret:
                        logging.error("Error: Could not read frame from webcam.")
                        print("Error: Could not read frame from webcam.")
                        break
                                    
                    # Extract hand keypoints
                    frame, keypoints = extract_hand_keypoints(frame)
                    
                    # Debug keypoints
                    if np.sum(np.abs(keypoints)) > 0:
                        print(f"Detected hand keypoints with shape {keypoints.shape}")
                                    
                    # Update keypoints buffer
                    update_keypoints_buffer(keypoints)
                                    
                    # Make prediction every few frames
                    if len(keypoints_buffer) == 30:  # Buffer is full
                        try:
                            predicted_class_idx, confidence = predict_word()
                            
                            # Update sentence based on prediction
                            if predicted_class_idx is not None:
                                update_sentence(predicted_class_idx, confidence)
                        except Exception as pred_error:
                            logging.error(f"Error in prediction: {pred_error}")
                            print(f"Error in prediction: {pred_error}")
                            traceback.print_exc()
                                    
                    # Display current word and sentence on frame
                    confidence_val = confidence if 'confidence' in locals() else 0.0
                    frame = display_info_on_frame(frame, confidence_val)
                                    
                    # Display the frame
                    cv2.imshow('Kannada Sign Language Recognition', frame)
                                    
                    # Exit on 'q' key press
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                                
                # Release resources
                cap.release()
                cv2.destroyAllWindows()
            except Exception as thread_error:
                logging.error(f"Error in webcam thread: {thread_error}")
                print(f"Error in webcam thread: {thread_error}")
                traceback.print_exc()

        # Start the thread
        threading.Thread(target=webcam_thread).start()
                
        return jsonify({
            "status": "success",
            "message": "Webcam word recognition started"
        })
    except Exception as e:
        logging.error(f"Error starting webcam word recognition: {e}")
        print(f"Error starting webcam word recognition: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print("Entered main block")
    
    try:
        # Load models first
        print("Loading models...")
        success = load_models()
        if not success:
            print("❌ Failed to load models, exiting.")
            sys.exit(1)
            
        # Initialize the sign recognizer
        print("Initializing sign recognizer...")
        try:
            sign_recognizer = ContinuousSignRecognizer()
            print("✅ Sign recognizer initialized successfully")
        except Exception as init_error:
            print(f"❌ Error initializing sign recognizer: {str(init_error)}")
            traceback.print_exc()
            sys.exit(1)
            
        # Start Flask server
        print("🔥 Starting Flask server...")
        port = int(os.environ.get('PORT', 5000))
        app.run(host='0.0.0.0', port=port, debug=True, threaded=True)
        
    except Exception as e:
        print(f"🔥 Critical error: {str(e)}")
        traceback.print_exc()
        sys.exit(1)
