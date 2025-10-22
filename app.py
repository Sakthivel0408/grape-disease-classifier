#!/usr/bin/env python3
"""
🍇 Grape Leaf Disease Detector - Main Application
================================================

A user-friendly GUI application for detecting grape leaf diseases using deep learning.
Achieved 96.3% accuracy on validation data.

Features:
- Real-time disease detection
- User-friendly interface
- Detailed results with treatment recommendations
- Support for multiple image formats

Author: Sakthivel A
Date: October 2025
GitHub: https://github.com/Sakthivel0408/grape-disease-classifier
"""

import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import numpy as np
from datetime import datetime

# Try to import required libraries
try:
    import tensorflow as tf
    from tensorflow import keras
except ImportError:
    print("❌ Error: TensorFlow is not installed!")
    print("📥 Please install it by running: pip install tensorflow")
    sys.exit(1)

class GrapeDiseaseDetector:
    """Main application class for grape leaf disease detection."""
    
    def __init__(self):
        """Initialize the Grape Disease Detector application."""
        self.root = tk.Tk()
        self.root.title("🍇 Grape Leaf Disease Detector v1.0")
        self.root.geometry("900x700")
        self.root.configure(bg='#f0f8ff')
        
        # Disease information database
        self.disease_info = {
            'Grape___Black_rot': {
                'name': 'Black Rot',
                'severity': 'High',
                'description': 'A serious fungal disease causing dark spots and fruit rot. Spreads rapidly in warm, humid conditions.',
                'treatment': 'Apply fungicide (copper-based), remove infected parts, improve air circulation, avoid overhead watering.',
                'prevention': 'Regular pruning, proper spacing, fungicide sprays during growing season.',
                'color': '#ff4444'
            },
            'Grape___Esca_(Black_Measles)': {
                'name': 'Esca (Black Measles)',
                'severity': 'High',
                'description': 'A complex fungal disease affecting leaves with distinctive tiger-stripe patterns and leaf scorching.',
                'treatment': 'Prune infected wood during dormancy, apply protective fungicides, remove severely affected vines.',
                'prevention': 'Proper pruning techniques, wound protection, avoid water stress.',
                'color': '#ff8800'
            },
            'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': {
                'name': 'Leaf Blight (Isariopsis)',
                'severity': 'Medium',
                'description': 'Causes brown spots on leaves, reducing photosynthesis and weakening the plant over time.',
                'treatment': 'Remove affected leaves, apply appropriate fungicide, ensure good air circulation.',
                'prevention': 'Avoid overhead irrigation, maintain proper plant spacing, regular monitoring.',
                'color': '#ffaa00'
            },
            'Grape___healthy': {
                'name': 'Healthy Leaf',
                'severity': 'None',
                'description': 'Your grape leaf appears healthy! No disease symptoms detected.',
                'treatment': 'Continue regular care and monitoring. Maintain good cultural practices.',
                'prevention': 'Regular inspection, proper nutrition, adequate water management.',
                'color': '#44aa44'
            }
        }
        
        self.model = None
        self.selected_image_path = None
        
        # Setup UI and load model
        self.setup_ui()
        self.load_model()
    
    def setup_ui(self):
        """Set up the user interface."""
        # Title section
        title_frame = tk.Frame(self.root, bg='#f0f8ff')
        title_frame.pack(pady=20)
        
        title_label = tk.Label(
            title_frame, 
            text="🍇 Grape Leaf Disease Detector",
            font=("Arial", 26, "bold"),
            bg='#f0f8ff',
            fg='#2c5530'
        )
        title_label.pack()
        
        subtitle_label = tk.Label(
            title_frame,
            text="AI-Powered Disease Detection • 96.3% Accuracy • Upload Image to Analyze",
            font=("Arial", 12),
            bg='#f0f8ff',
            fg='#666666'
        )
        subtitle_label.pack(pady=(5, 0))
        
        # Main content area
        main_frame = tk.Frame(self.root, bg='#f0f8ff')
        main_frame.pack(expand=True, fill='both', padx=20, pady=20)
        
        # Left panel - Image display
        image_frame = tk.LabelFrame(
            main_frame, 
            text="📸 Selected Image", 
            font=("Arial", 14, "bold"),
            bg='#f0f8ff',
            fg='#2c5530',
            pady=10
        )
        image_frame.pack(side='left', fill='both', expand=True, padx=(0, 15))
        
        self.image_label = tk.Label(
            image_frame, 
            text="No image selected\n\n📁 Click 'Choose Image' to get started!\n\nSupported formats: JPG, PNG, BMP, TIFF, GIF",
            font=("Arial", 14),
            bg='white',
            fg='#888888',
            relief='sunken',
            bd=2,
            justify='center'
        )
        self.image_label.pack(expand=True, fill='both', padx=15, pady=15)
        
        # Right panel - Controls and results
        control_frame = tk.Frame(main_frame, bg='#f0f8ff', width=350)
        control_frame.pack(side='right', fill='y', padx=(15, 0))
        control_frame.pack_propagate(False)
        
        # Control buttons
        button_frame = tk.Frame(control_frame, bg='#f0f8ff')
        button_frame.pack(fill='x', pady=(0, 20))
        
        self.choose_button = tk.Button(
            button_frame,
            text="📁 Choose Image",
            font=("Arial", 14, "bold"),
            bg='#4CAF50',
            fg='white',
            relief='raised',
            bd=3,
            command=self.choose_image,
            cursor='hand2',
            height=2
        )
        self.choose_button.pack(fill='x', pady=(0, 10))
        
        self.analyze_button = tk.Button(
            button_frame,
            text="🔍 Analyze Disease",
            font=("Arial", 14, "bold"),
            bg='#2196F3',
            fg='white',
            relief='raised',
            bd=3,
            command=self.analyze_image,
            cursor='hand2',
            state='disabled',
            height=2
        )
        self.analyze_button.pack(fill='x')
        
        # Results display
        results_frame = tk.LabelFrame(
            control_frame,
            text="📊 Analysis Results",
            font=("Arial", 14, "bold"),
            bg='#f0f8ff',
            fg='#2c5530'
        )
        results_frame.pack(fill='both', expand=True, pady=(0, 20))
        
        # Add scrollbar to results
        text_frame = tk.Frame(results_frame)
        text_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        scrollbar = tk.Scrollbar(text_frame)
        scrollbar.pack(side='right', fill='y')
        
        self.results_text = tk.Text(
            text_frame,
            font=("Arial", 10),
            bg='white',
            fg='#333333',
            relief='sunken',
            bd=2,
            wrap='word',
            state='disabled',
            yscrollcommand=scrollbar.set
        )
        self.results_text.pack(side='left', fill='both', expand=True)
        scrollbar.config(command=self.results_text.yview)
        
        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("🟢 Ready - Please select an image to analyze")
        
        status_bar = tk.Label(
            self.root,
            textvariable=self.status_var,
            font=("Arial", 10),
            bg='#e0e0e0',
            fg='#333333',
            relief='sunken',
            anchor='w',
            padx=10
        )
        status_bar.pack(side='bottom', fill='x')
        
        # Add version info
        version_label = tk.Label(
            self.root,
            text="v1.0 • Deep Learning Model • GitHub: grape-disease-classifier",
            font=("Arial", 8),
            bg='#f0f8ff',
            fg='#999999'
        )
        version_label.pack(side='bottom', anchor='e', padx=10, pady=2)
    
    def load_model(self):
        """Load the trained AI model."""
        model_path = os.path.join('models', 'best_grape_model.h5')
        
        # Try alternate locations
        if not os.path.exists(model_path):
            model_path = 'best_grape_model.h5'
        
        self.status_var.set("🔄 Loading AI model...")
        self.root.update()
        
        try:
            if not os.path.exists(model_path):
                messagebox.showerror(
                    "Model Not Found",
                    f"❌ Could not find the AI model file!\n\n"
                    f"Expected locations:\n"
                    f"• models/best_grape_model.h5\n"
                    f"• best_grape_model.h5\n\n"
                    f"Please ensure the model file is in the correct location."
                )
                return False
            
            # Load model with custom settings
            self.model = keras.models.load_model(model_path, compile=False)
            
            # Compile model for inference
            self.model.compile(
                optimizer='adam',
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            
            self.status_var.set("✅ AI model loaded successfully - Ready for disease detection!")
            
            # Display model information
            self.update_results_text(
                "🤖 AI Model Loaded Successfully!\n" + "="*40 + "\n\n"
                "✅ Model Status: Ready for inference\n"
                "🎯 Validation Accuracy: 96.3%\n"
                "🏗️ Architecture: Ultra-Simple 3-Block CNN\n"
                "📊 Training Images: 3,248 samples\n"
                "🔬 Detectable Diseases:\n"
                "   • Black Rot (High severity)\n"
                "   • Esca/Black Measles (High severity)\n"
                "   • Leaf Blight (Medium severity)\n"
                "   • Healthy leaves\n\n"
                "📸 Ready to analyze grape leaf images!\n"
                "Please select an image to get started.\n\n"
                "💡 Tips for best results:\n"
                "• Use clear, well-lit images\n"
                "• Focus on single leaf\n"
                "• Avoid blurry photos"
            )
            
            return True
            
        except Exception as e:
            error_msg = str(e)
            messagebox.showerror(
                "Model Loading Error",
                f"❌ Failed to load AI model:\n\n{error_msg}\n\n"
                f"This might be due to:\n"
                f"• Incompatible TensorFlow version\n"
                f"• Corrupted model file\n"
                f"• Missing dependencies\n\n"
                f"Please check the requirements and try again."
            )
            self.status_var.set("❌ Failed to load AI model")
            return False
    
    def choose_image(self):
        """Open file dialog to select an image."""
        file_types = [
            ("All Image Files", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif *.gif"),
            ("JPEG Files", "*.jpg *.jpeg"),
            ("PNG Files", "*.png"),
            ("BMP Files", "*.bmp"),
            ("TIFF Files", "*.tiff *.tif"),
            ("All Files", "*.*")
        ]
        
        file_path = filedialog.askopenfilename(
            title="Select a grape leaf image for disease analysis",
            filetypes=file_types,
            initialdir=os.getcwd()
        )
        
        if file_path:
            self.selected_image_path = file_path
            self.display_image(file_path)
            self.analyze_button.config(state='normal')
            filename = os.path.basename(file_path)
            self.status_var.set(f"📸 Image selected: {filename}")
            
            # Clear previous results and show instructions
            self.update_results_text(
                f"📸 Image Loaded Successfully!\n" + "="*30 + "\n\n"
                f"📁 File: {filename}\n"
                f"📂 Path: {file_path}\n\n"
                f"🔍 Ready for analysis!\n"
                f"Click 'Analyze Disease' to detect any grape leaf diseases.\n\n"
                f"⏱️ Analysis typically takes 2-3 seconds."
            )
    
    def display_image(self, image_path):
        """Display the selected image in the UI."""
        try:
            # Load and process image
            pil_image = Image.open(image_path)
            
            # Get original size for display info
            orig_width, orig_height = pil_image.size
            
            # Calculate display size (maintain aspect ratio)
            max_width, max_height = 400, 400
            
            # Calculate scaling factor
            scale = min(max_width/orig_width, max_height/orig_height)
            new_width = int(orig_width * scale)
            new_height = int(orig_height * scale)
            
            # Resize image
            pil_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage for tkinter
            photo = ImageTk.PhotoImage(pil_image)
            
            # Update image label
            self.image_label.config(image=photo, text="")
            self.image_label.image = photo  # Keep a reference to prevent garbage collection
            
        except Exception as e:
            error_msg = str(e)
            messagebox.showerror(
                "Image Loading Error",
                f"❌ Failed to load image:\n\n{error_msg}\n\n"
                f"Please ensure the file is a valid image format:\n"
                f"• JPG/JPEG\n• PNG\n• BMP\n• TIFF\n• GIF"
            )
            self.status_var.set("❌ Failed to load image")
    
    def preprocess_image(self, image_path):
        """Preprocess image for the AI model."""
        try:
            # Load image
            image = Image.open(image_path)
            
            # Convert to RGB if needed (handles RGBA, grayscale, etc.)
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Resize to model input size (224x224)
            image = image.resize((224, 224), Image.Resampling.LANCZOS)
            
            # Convert to numpy array and normalize to [0,1]
            image_array = np.array(image, dtype=np.float32) / 255.0
            
            # Add batch dimension (model expects batch of images)
            image_array = np.expand_dims(image_array, axis=0)
            
            return image_array
            
        except Exception as e:
            raise Exception(f"Image preprocessing failed: {str(e)}")
    
    def analyze_image(self):
        """Analyze the selected image for diseases."""
        if not self.selected_image_path:
            messagebox.showwarning("No Image Selected", "Please select an image first!")
            return
        
        if not self.model:
            messagebox.showerror("Model Not Loaded", "AI model is not loaded! Please restart the application.")
            return
        
        try:
            self.status_var.set("🔍 Analyzing image with AI... Please wait")
            self.root.update()
            
            # Preprocess image
            processed_image = self.preprocess_image(self.selected_image_path)
            
            # Make prediction
            predictions = self.model.predict(processed_image, verbose=0)
            predicted_class_index = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class_index])
            
            # Map predictions to class names (alphabetical order as trained)
            class_names = [
                'Grape___Black_rot', 
                'Grape___Esca_(Black_Measles)', 
                'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 
                'Grape___healthy'
            ]
            predicted_class = class_names[predicted_class_index]
            
            # Get disease information
            disease_info = self.disease_info[predicted_class]
            
            # Format and display results
            results = self.format_results(disease_info, confidence, predictions[0], class_names)
            self.update_results_text(results)
            
            self.status_var.set("✅ Analysis complete! Check results panel for details.")
            
        except Exception as e:
            error_msg = str(e)
            messagebox.showerror(
                "Analysis Error",
                f"❌ Failed to analyze image:\n\n{error_msg}\n\n"
                f"This might be due to:\n"
                f"• Invalid image format\n"
                f"• Model compatibility issues\n"
                f"• Memory limitations"
            )
            self.status_var.set("❌ Analysis failed")
    
    def format_results(self, disease_info, confidence, all_predictions, class_names):
        """Format the analysis results for display."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        results = f"🔬 Disease Detection Results\n{'='*40}\n"
        results += f"📅 Analysis Time: {timestamp}\n\n"
        
        # Main prediction with confidence-based styling
        results += f"🎯 DETECTED: {disease_info['name']}\n"
        results += f"📊 Confidence: {confidence*100:.1f}%\n"
        results += f"⚠️ Severity Level: {disease_info['severity']}\n\n"
        
        # Confidence interpretation
        if confidence > 0.9:
            reliability = "🟢 Very High - Highly reliable result"
        elif confidence > 0.8:
            reliability = "🟢 High - Reliable result"
        elif confidence > 0.7:
            reliability = "🟡 Medium - Fairly reliable"
        elif confidence > 0.6:
            reliability = "🟡 Medium - Consider second opinion"
        else:
            reliability = "🟠 Low - Retake photo or consult expert"
        
        results += f"🎖️ Reliability: {reliability}\n\n"
        
        # Disease description
        results += f"📝 Description:\n{disease_info['description']}\n\n"
        
        # Treatment recommendations
        results += f"💊 Recommended Treatment:\n{disease_info['treatment']}\n\n"
        
        # Prevention advice
        if 'prevention' in disease_info:
            results += f"🛡️ Prevention Tips:\n{disease_info['prevention']}\n\n"
        
        # Detailed confidence scores for all classes
        results += f"📈 Detailed Confidence Scores:\n{'-'*30}\n"
        
        for i, class_name in enumerate(class_names):
            display_name = self.disease_info[class_name]['name']
            conf_percent = all_predictions[i] * 100
            
            # Create visual confidence bar
            bar_length = int(conf_percent / 5)  # Scale to 20 characters max
            bar_filled = "█" * bar_length
            bar_empty = "░" * (20 - bar_length)
            confidence_bar = bar_filled + bar_empty
            
            # Format with proper spacing
            results += f"{display_name:15} {conf_percent:5.1f}% │{confidence_bar}│\n"
        
        # Additional notes based on disease type
        results += f"\n💡 Additional Notes:\n{'-'*20}\n"
        
        if disease_info['name'] == 'Healthy Leaf':
            results += "✅ Great! Continue monitoring and maintain good practices.\n"
            results += "🔍 Regular inspection helps catch issues early.\n"
        else:
            results += "⚠️ Disease detected - take action promptly.\n"
            results += "📞 Consider consulting agricultural extension services.\n"
            results += "📸 Document affected areas for monitoring progress.\n"
        
        results += f"\n🔬 Model Info: Ultra-Simple CNN • 96.3% Accuracy"
        results += f"\n📊 Training: 3,248 images • 4 disease classes"
        
        return results
    
    def update_results_text(self, text):
        """Update the results text widget."""
        self.results_text.config(state='normal')
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(1.0, text)
        self.results_text.config(state='disabled')
        # Scroll to top
        self.results_text.see(1.0)
    
    def run(self):
        """Start the application."""
        # Center window on screen
        self.root.eval('tk::PlaceWindow . center')
        
        # Set minimum window size
        self.root.minsize(800, 600)
        
        # Start the GUI event loop
        self.root.mainloop()


def main():
    """Main function to run the application."""
    print("🍇 Grape Leaf Disease Detector v1.0")
    print("=====================================")
    print("🚀 Starting application...")
    print("📱 Opening user interface...")
    print()
    
    try:
        app = GrapeDiseaseDetector()
        app.run()
    except KeyboardInterrupt:
        print("\n👋 Application closed by user")
    except Exception as e:
        error_msg = str(e)
        print(f"❌ Application error: {error_msg}")
        try:
            messagebox.showerror("Application Error", f"❌ An unexpected error occurred:\n\n{error_msg}")
        except:
            pass  # GUI might not be available


if __name__ == "__main__":
    main()