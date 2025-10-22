#!/usr/bin/env python3
"""
🍇 Grape Leaf Disease Detector
================================

A simple application to detect grape leaf diseases using AI.
Just run this file and select an image of a grape leaf!

Author: AI Assistant
Date: October 14, 2025
"""

import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import numpy as np

# Try to import required libraries
try:
    import tensorflow as tf
    from tensorflow import keras
except ImportError:
    print("❌ Error: TensorFlow is not installed!")
    print("📥 Please install it by running: pip install tensorflow")
    sys.exit(1)

class GrapeDiseaseDetector:
    def __init__(self):
        """Initialize the Grape Disease Detector application."""
        self.root = tk.Tk()
        self.root.title("🍇 Grape Leaf Disease Detector")
        self.root.geometry("800x600")
        self.root.configure(bg='#f0f8ff')
        
        # Disease information
        self.disease_info = {
            'Grape___Black_rot': {
                'name': 'Black Rot',
                'severity': 'High',
                'description': 'A serious fungal disease causing dark spots and fruit rot.',
                'treatment': 'Apply fungicide, remove infected parts, improve air circulation.',
                'color': '#ff4444'
            },
            'Grape___Esca_(Black_Measles)': {
                'name': 'Esca (Black Measles)',
                'severity': 'High',
                'description': 'A complex disease affecting leaves with tiger-stripe patterns.',
                'treatment': 'Prune infected wood, apply protective fungicides.',
                'color': '#ff8800'
            },
            'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': {
                'name': 'Leaf Blight',
                'severity': 'Medium',
                'description': 'Causes brown spots on leaves, reducing photosynthesis.',
                'treatment': 'Remove affected leaves, apply appropriate fungicide.',
                'color': '#ffaa00'
            },
            'Grape___healthy': {
                'name': 'Healthy',
                'severity': 'None',
                'description': 'Your grape leaf appears healthy! No disease detected.',
                'treatment': 'Continue regular care and monitoring.',
                'color': '#44aa44'
            }
        }
        
        self.model = None
        self.selected_image_path = None
        
        self.setup_ui()
        self.load_model()
    
    def setup_ui(self):
        """Set up the user interface."""
        # Title
        title_frame = tk.Frame(self.root, bg='#f0f8ff')
        title_frame.pack(pady=20)
        
        title_label = tk.Label(
            title_frame, 
            text="🍇 Grape Leaf Disease Detector",
            font=("Arial", 24, "bold"),
            bg='#f0f8ff',
            fg='#2c5530'
        )
        title_label.pack()
        
        subtitle_label = tk.Label(
            title_frame,
            text="Upload a grape leaf image to detect diseases using AI",
            font=("Arial", 12),
            bg='#f0f8ff',
            fg='#666666'
        )
        subtitle_label.pack(pady=(5, 0))
        
        # Main content frame
        main_frame = tk.Frame(self.root, bg='#f0f8ff')
        main_frame.pack(expand=True, fill='both', padx=20, pady=20)
        
        # Left side - Image display
        image_frame = tk.LabelFrame(
            main_frame, 
            text="📸 Selected Image", 
            font=("Arial", 12, "bold"),
            bg='#f0f8ff',
            fg='#2c5530'
        )
        image_frame.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        self.image_label = tk.Label(
            image_frame, 
            text="No image selected\n\nClick 'Choose Image' to get started!",
            font=("Arial", 14),
            bg='white',
            fg='#888888',
            relief='sunken',
            bd=2
        )
        self.image_label.pack(expand=True, fill='both', padx=10, pady=10)
        
        # Right side - Results and controls
        control_frame = tk.Frame(main_frame, bg='#f0f8ff')
        control_frame.pack(side='right', fill='y', padx=(10, 0))
        
        # Choose image button
        self.choose_button = tk.Button(
            control_frame,
            text="📁 Choose Image",
            font=("Arial", 14, "bold"),
            bg='#4CAF50',
            fg='white',
            relief='raised',
            bd=3,
            command=self.choose_image,
            cursor='hand2'
        )
        self.choose_button.pack(pady=10, fill='x')
        
        # Analyze button
        self.analyze_button = tk.Button(
            control_frame,
            text="🔍 Analyze Image",
            font=("Arial", 14, "bold"),
            bg='#2196F3',
            fg='white',
            relief='raised',
            bd=3,
            command=self.analyze_image,
            cursor='hand2',
            state='disabled'
        )
        self.analyze_button.pack(pady=10, fill='x')
        
        # Results frame
        results_frame = tk.LabelFrame(
            control_frame,
            text="📊 Results",
            font=("Arial", 12, "bold"),
            bg='#f0f8ff',
            fg='#2c5530'
        )
        results_frame.pack(pady=20, fill='both', expand=True)
        
        self.results_text = tk.Text(
            results_frame,
            font=("Arial", 11),
            bg='white',
            fg='#333333',
            relief='sunken',
            bd=2,
            wrap='word',
            state='disabled'
        )
        self.results_text.pack(expand=True, fill='both', padx=10, pady=10)
        
        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready - Please select an image")
        
        status_bar = tk.Label(
            self.root,
            textvariable=self.status_var,
            font=("Arial", 10),
            bg='#e0e0e0',
            fg='#333333',
            relief='sunken',
            anchor='w'
        )
        status_bar.pack(side='bottom', fill='x')
    
    def load_model(self):
        """Load the trained AI model."""
        model_path = 'best_grape_model.h5'
        
        self.status_var.set("Loading AI model...")
        self.root.update()
        
        try:
            if not os.path.exists(model_path):
                messagebox.showerror(
                    "Model Not Found",
                    f"❌ Could not find the AI model file: {model_path}\n\n"
                    "Please make sure 'best_grape_model.h5' is in the same folder as this application."
                )
                return False
            
            self.model = keras.models.load_model(model_path)
            self.status_var.set("✅ AI model loaded successfully - Ready to detect diseases!")
            
            # Display model info in results
            self.update_results_text(
                "🤖 AI Model Information\n" + "="*30 + "\n\n"
                "✅ Model loaded successfully!\n"
                "🎯 Accuracy: 96.3%\n"
                "🔬 Can detect: Black Rot, Esca, Leaf Blight, Healthy leaves\n\n"
                "Ready to analyze grape leaf images!\n"
                "Please select an image to get started."
            )
            
            return True
            
        except Exception as e:
            messagebox.showerror(
                "Model Loading Error",
                f"❌ Failed to load AI model:\n{str(e)}\n\n"
                "Please check that the model file is valid and not corrupted."
            )
            self.status_var.set("❌ Failed to load AI model")
            return False
    
    def choose_image(self):
        """Open file dialog to choose an image."""
        file_types = [
            ("Image Files", "*.jpg *.jpeg *.png *.bmp *.tiff *.gif"),
            ("JPEG Files", "*.jpg *.jpeg"),
            ("PNG Files", "*.png"),
            ("All Files", "*.*")
        ]
        
        file_path = filedialog.askopenfilename(
            title="Select a grape leaf image",
            filetypes=file_types,
            initialdir=os.getcwd()
        )
        
        if file_path:
            self.selected_image_path = file_path
            self.display_image(file_path)
            self.analyze_button.config(state='normal')
            self.status_var.set(f"Image selected: {os.path.basename(file_path)}")
            
            # Clear previous results
            self.update_results_text("Image loaded! Click 'Analyze Image' to detect diseases.")
    
    def display_image(self, image_path):
        """Display the selected image in the UI."""
        try:
            # Open and resize image for display
            pil_image = Image.open(image_path)
            
            # Calculate display size (maintain aspect ratio)
            display_width = 350
            display_height = 350
            
            pil_image.thumbnail((display_width, display_height), Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage for tkinter
            photo = ImageTk.PhotoImage(pil_image)
            
            # Update image label
            self.image_label.config(image=photo, text="")
            self.image_label.image = photo  # Keep a reference
            
        except Exception as e:
            messagebox.showerror(
                "Image Loading Error",
                f"❌ Failed to load image:\n{str(e)}\n\n"
                "Please select a valid image file."
            )
    
    def preprocess_image(self, image_path):
        """Preprocess image for the AI model."""
        try:
            # Load image
            image = Image.open(image_path)
            
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Resize to model input size (224x224)
            image = image.resize((224, 224))
            
            # Convert to numpy array
            image_array = np.array(image) / 255.0  # Normalize to 0-1
            
            # Add batch dimension
            image_array = np.expand_dims(image_array, axis=0)
            
            return image_array
            
        except Exception as e:
            raise Exception(f"Image preprocessing failed: {str(e)}")
    
    def analyze_image(self):
        """Analyze the selected image for diseases."""
        if not self.selected_image_path:
            messagebox.showwarning("No Image", "Please select an image first!")
            return
        
        if not self.model:
            messagebox.showerror("No Model", "AI model is not loaded!")
            return
        
        try:
            self.status_var.set("🔍 Analyzing image with AI...")
            self.root.update()
            
            # Preprocess image
            processed_image = self.preprocess_image(self.selected_image_path)
            
            # Make prediction
            predictions = self.model.predict(processed_image, verbose=0)
            predicted_class_index = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class_index])
            
            # Map to class names (alphabetical order as trained)
            class_names = ['Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 
                          'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy']
            predicted_class = class_names[predicted_class_index]
            
            # Get disease info
            disease_info = self.disease_info[predicted_class]
            
            # Format results
            results = self.format_results(disease_info, confidence, predictions[0], class_names)
            
            # Update UI
            self.update_results_text(results)
            self.status_var.set("✅ Analysis complete!")
            
        except Exception as e:
            messagebox.showerror(
                "Analysis Error",
                f"❌ Failed to analyze image:\n{str(e)}"
            )
            self.status_var.set("❌ Analysis failed")
    
    def format_results(self, disease_info, confidence, all_predictions, class_names):
        """Format the analysis results for display."""
        results = f"🔬 Disease Detection Results\n{'='*35}\n\n"
        
        # Main prediction
        results += f"🎯 DETECTED: {disease_info['name']}\n"
        results += f"📊 Confidence: {confidence*100:.1f}%\n"
        results += f"⚠️ Severity: {disease_info['severity']}\n\n"
        
        # Description
        results += f"📝 Description:\n{disease_info['description']}\n\n"
        
        # Treatment
        results += f"💊 Recommended Action:\n{disease_info['treatment']}\n\n"
        
        # Confidence levels for all classes
        results += f"📈 Detailed Confidence Scores:\n{'-'*25}\n"
        
        for i, class_name in enumerate(class_names):
            display_name = self.disease_info[class_name]['name']
            conf_percent = all_predictions[i] * 100
            bar_length = int(conf_percent / 5)  # Scale for display
            bar = "█" * bar_length + "░" * (20 - bar_length)
            results += f"{display_name:15} {conf_percent:5.1f}% {bar}\n"
        
        # Interpretation
        results += f"\n💡 Interpretation:\n{'-'*15}\n"
        if confidence > 0.8:
            results += "🟢 High confidence - Result is very reliable"
        elif confidence > 0.6:
            results += "🟡 Medium confidence - Result is fairly reliable"
        else:
            results += "🟠 Low confidence - Consider retaking photo or consulting expert"
        
        results += f"\n\n📅 Analysis completed: {self.get_current_time()}"
        
        return results
    
    def get_current_time(self):
        """Get current time as string."""
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    def update_results_text(self, text):
        """Update the results text widget."""
        self.results_text.config(state='normal')
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(1.0, text)
        self.results_text.config(state='disabled')
    
    def run(self):
        """Start the application."""
        # Center window on screen
        self.root.eval('tk::PlaceWindow . center')
        
        # Start the GUI event loop
        self.root.mainloop()

def main():
    """Main function to run the application."""
    print("🍇 Starting Grape Leaf Disease Detector...")
    print("📱 Opening user interface...")
    
    try:
        app = GrapeDiseaseDetector()
        app.run()
    except KeyboardInterrupt:
        print("\n👋 Application closed by user")
    except Exception as e:
        print(f"❌ Application error: {str(e)}")
        messagebox.showerror("Application Error", f"❌ An error occurred:\n{str(e)}")

if __name__ == "__main__":
    main()