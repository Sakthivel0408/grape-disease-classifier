#!/usr/bin/env python3
"""
🍇 Grape Disease Classifier - Core Module
=========================================

Core classification logic for grape leaf disease detection.
Provides both programmatic API and command-line interface.

Author: Sakthivel A
Date: October 2025
"""

import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from typing import Dict, List, Tuple, Union
from pathlib import Path

class GrapeClassifier:
    """
    Core grape leaf disease classifier.
    
    This class provides the main functionality for detecting grape leaf diseases
    using the trained CNN model. Supports both single image classification and
    batch processing.
    """
    
    def __init__(self, model_path: str = None):
        """
        Initialize the grape disease classifier.
        
        Args:
            model_path (str): Path to the trained model file (.h5)
        """
        self.model_path = model_path or self._find_model_path()
        self.model = None
        self.class_names = [
            'Grape___Black_rot', 
            'Grape___Esca_(Black_Measles)', 
            'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 
            'Grape___healthy'
        ]
        
        # Disease information database
        self.disease_info = {
            'Grape___Black_rot': {
                'name': 'Black Rot',
                'severity': 'High',
                'description': 'A serious fungal disease causing dark spots and fruit rot.',
                'treatment': 'Apply fungicide, remove infected parts, improve air circulation.',
                'scientific_name': 'Guignardia bidwellii'
            },
            'Grape___Esca_(Black_Measles)': {
                'name': 'Esca (Black Measles)',
                'severity': 'High', 
                'description': 'Complex fungal disease with tiger-stripe leaf patterns.',
                'treatment': 'Prune infected wood, apply protective fungicides.',
                'scientific_name': 'Phaeomoniella chlamydospora'
            },
            'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': {
                'name': 'Leaf Blight',
                'severity': 'Medium',
                'description': 'Brown spots on leaves reducing photosynthesis.',
                'treatment': 'Remove affected leaves, apply fungicide.',
                'scientific_name': 'Isariopsis clavispora'
            },
            'Grape___healthy': {
                'name': 'Healthy',
                'severity': 'None',
                'description': 'Healthy grape leaf with no disease symptoms.',
                'treatment': 'Continue regular monitoring and care.',
                'scientific_name': 'N/A'
            }
        }
        
        self.load_model()
    
    def _find_model_path(self) -> str:
        """Find the model file in common locations."""
        possible_paths = [
            'models/best_grape_model.h5',
            'best_grape_model.h5',
            '../models/best_grape_model.h5',
            './models/best_grape_model.h5'
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                return path
        
        raise FileNotFoundError(
            "Could not find model file. Please ensure 'best_grape_model.h5' "
            "is in the models/ directory or current directory."
        )
    
    def load_model(self) -> bool:
        """
        Load the trained model from file.
        
        Returns:
            bool: True if model loaded successfully, False otherwise
        """
        try:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model file not found: {self.model_path}")
            
            # Load model
            self.model = keras.models.load_model(self.model_path, compile=False)
            
            # Recompile for inference
            self.model.compile(
                optimizer='adam',
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            
            print(f"✅ Model loaded successfully: {self.model_path}")
            return True
            
        except Exception as e:
            print(f"❌ Failed to load model: {str(e)}")
            self.model = None
            return False
    
    def preprocess_image(self, image_path: Union[str, Path, Image.Image]) -> np.ndarray:
        """
        Preprocess image for model inference.
        
        Args:
            image_path: Path to image file or PIL Image object
            
        Returns:
            np.ndarray: Preprocessed image array ready for model input
        """
        try:
            # Load image
            if isinstance(image_path, (str, Path)):
                image = Image.open(image_path)
            elif isinstance(image_path, Image.Image):
                image = image_path
            else:
                raise ValueError("Input must be file path or PIL Image")
            
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Resize to model input size
            image = image.resize((224, 224), Image.Resampling.LANCZOS)
            
            # Convert to numpy array and normalize
            image_array = np.array(image, dtype=np.float32) / 255.0
            
            # Add batch dimension
            image_array = np.expand_dims(image_array, axis=0)
            
            return image_array
            
        except Exception as e:
            raise Exception(f"Image preprocessing failed: {str(e)}")
    
    def predict(self, image_input: Union[str, Path, Image.Image], 
                return_probabilities: bool = False) -> Dict:
        """
        Classify a grape leaf image for disease detection.
        
        Args:
            image_input: Path to image file or PIL Image object
            return_probabilities: Whether to return all class probabilities
            
        Returns:
            Dict: Classification results with disease info and confidence
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Please check model path.")
        
        try:
            # Preprocess image
            processed_image = self.preprocess_image(image_input)
            
            # Make prediction
            predictions = self.model.predict(processed_image, verbose=0)
            predicted_class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class_idx])
            
            # Get predicted class and disease info
            predicted_class = self.class_names[predicted_class_idx]
            disease_info = self.disease_info[predicted_class].copy()
            
            # Prepare results
            results = {
                'predicted_class': predicted_class,
                'disease_name': disease_info['name'],
                'confidence': confidence,
                'severity': disease_info['severity'],
                'description': disease_info['description'],
                'treatment': disease_info['treatment'],
                'scientific_name': disease_info['scientific_name']
            }
            
            # Add all probabilities if requested
            if return_probabilities:
                probabilities = {}
                for i, class_name in enumerate(self.class_names):
                    display_name = self.disease_info[class_name]['name']
                    probabilities[display_name] = float(predictions[0][i])
                results['all_probabilities'] = probabilities
            
            return results
            
        except Exception as e:
            raise Exception(f"Prediction failed: {str(e)}")
    
    def predict_batch(self, image_paths: List[Union[str, Path]]) -> List[Dict]:
        """
        Classify multiple images in batch.
        
        Args:
            image_paths: List of paths to image files
            
        Returns:
            List[Dict]: List of classification results
        """
        results = []
        
        for image_path in image_paths:
            try:
                result = self.predict(image_path)
                result['image_path'] = str(image_path)
                results.append(result)
            except Exception as e:
                results.append({
                    'image_path': str(image_path),
                    'error': str(e),
                    'predicted_class': None,
                    'confidence': 0.0
                })
        
        return results
    
    def get_model_info(self) -> Dict:
        """
        Get information about the loaded model.
        
        Returns:
            Dict: Model information including architecture details
        """
        if self.model is None:
            return {'status': 'Model not loaded'}
        
        return {
            'status': 'Loaded',
            'model_path': self.model_path,
            'input_shape': self.model.input_shape,
            'output_shape': self.model.output_shape,
            'num_parameters': self.model.count_params(),
            'num_classes': len(self.class_names),
            'class_names': [self.disease_info[cls]['name'] for cls in self.class_names],
            'architecture': 'Ultra-Simple 3-Block CNN',
            'accuracy': '96.3%'
        }
    
    def validate_image(self, image_path: Union[str, Path]) -> Tuple[bool, str]:
        """
        Validate if an image file is suitable for classification.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Tuple[bool, str]: (is_valid, message)
        """
        try:
            # Check if file exists
            if not os.path.exists(image_path):
                return False, "File does not exist"
            
            # Try to open image
            with Image.open(image_path) as img:
                # Check format
                if img.format not in ['JPEG', 'PNG', 'BMP', 'TIFF', 'GIF']:
                    return False, f"Unsupported format: {img.format}"
                
                # Check size
                if img.size[0] < 32 or img.size[1] < 32:
                    return False, "Image too small (minimum 32x32 pixels)"
                
                # Check if image can be converted to RGB
                img.convert('RGB')
                
            return True, "Valid image"
            
        except Exception as e:
            return False, f"Invalid image: {str(e)}"


def main():
    """Command-line interface for the grape classifier."""
    import argparse
    import sys
    
    parser = argparse.ArgumentParser(
        description="🍇 Grape Leaf Disease Classifier",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python grape_classifier.py image.jpg
  python grape_classifier.py --batch *.jpg
  python grape_classifier.py --info
        """
    )
    
    parser.add_argument('image', nargs='?', help='Path to grape leaf image')
    parser.add_argument('--model', '-m', help='Path to model file')
    parser.add_argument('--batch', '-b', action='store_true', 
                       help='Process multiple images')
    parser.add_argument('--probabilities', '-p', action='store_true',
                       help='Show all class probabilities')
    parser.add_argument('--info', '-i', action='store_true',
                       help='Show model information')
    parser.add_argument('--validate', '-v', action='store_true',
                       help='Only validate image (no prediction)')
    
    args = parser.parse_args()
    
    # Initialize classifier
    try:
        classifier = GrapeClassifier(args.model)
    except Exception as e:
        print(f"❌ Error initializing classifier: {e}")
        sys.exit(1)
    
    # Show model info
    if args.info:
        info = classifier.get_model_info()
        print("\n🤖 Model Information:")
        print("=" * 30)
        for key, value in info.items():
            print(f"{key:15}: {value}")
        return
    
    # Check if image provided
    if not args.image:
        print("❌ Please provide an image path")
        parser.print_help()
        sys.exit(1)
    
    # Validate image only
    if args.validate:
        is_valid, message = classifier.validate_image(args.image)
        print(f"{'✅' if is_valid else '❌'} {message}")
        sys.exit(0 if is_valid else 1)
    
    # Process image(s)
    try:
        if args.batch:
            # Batch processing (placeholder - would need glob expansion)
            results = classifier.predict_batch([args.image])
            
            print(f"\n📊 Batch Results ({len(results)} images):")
            print("=" * 50)
            for result in results:
                if 'error' in result:
                    print(f"❌ {result['image_path']}: {result['error']}")
                else:
                    print(f"✅ {result['image_path']}: {result['disease_name']} "
                          f"({result['confidence']:.1%})")
        else:
            # Single image processing
            result = classifier.predict(args.image, args.probabilities)
            
            print(f"\n🔬 Analysis Results:")
            print("=" * 30)
            print(f"🎯 Disease: {result['disease_name']}")
            print(f"📊 Confidence: {result['confidence']:.1%}")
            print(f"⚠️ Severity: {result['severity']}")
            print(f"📝 Description: {result['description']}")
            print(f"💊 Treatment: {result['treatment']}")
            
            if args.probabilities:
                print(f"\n📈 All Probabilities:")
                for disease, prob in result['all_probabilities'].items():
                    print(f"  {disease:15}: {prob:.1%}")
    
    except Exception as e:
        print(f"❌ Error processing image: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()