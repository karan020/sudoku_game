from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from PIL import Image
import io
import tensorflow as tf
from tensorflow import keras
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# Enable CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained model
try:
    model = keras.models.load_model('mnist_cnn_model.h5')
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Error loading model: {e}")
    raise

def preprocess_image(image):
    """Preprocess the image for the model"""
    # Convert to grayscale if RGB
    if image.mode != 'L':
        image = image.convert('L')
    
    # Resize to 28x28 (MNIST size)
    image = image.resize((28, 28))
    
    # Convert to numpy array and normalize
    img_array = np.array(image) / 255.0
    
    # Invert colors (MNIST has white digit on black background)
    img_array = 1.0 - img_array
    
    # Reshape for model input
    img_array = img_array.reshape(1, 28, 28, 1)
    
    return img_array

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Endpoint to predict digit from uploaded image
    """
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read and process image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Preprocess
        processed_image = preprocess_image(image)
        
        # Make prediction
        predictions = model.predict(processed_image)
        predicted_class = np.argmax(predictions[0])
        confidence = float(np.max(predictions[0]))
        
        logger.info(f"Prediction: {predicted_class}, Confidence: {confidence:.4f}")
        
        return {
            "prediction": int(predicted_class),
            "confidence": round(confidence, 4)
        }
        
    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        raise HTTPException(status_code=500, detail=str(e))

