#!/usr/bin/env python3
"""
🍇 Model Download Script
========================

Downloads the pre-trained grape disease detection model.
Run this script before using the application.

Usage: python download_model.py
"""

import os
import requests
from pathlib import Path

# Model information
MODEL_URL = "https://github.com/Sakthivel0408/grape-disease-classifier/releases/download/v1.0/best_grape_model.h5"
MODEL_PATH = "models/best_grape_model.h5"
MODEL_SIZE = "600MB"
MODEL_MD5 = "your_model_md5_hash"  # Add actual hash for verification

def download_model():
    """Download the pre-trained model."""
    print("🍇 Grape Disease Detector - Model Download")
    print("=" * 45)
    print()
    
    # Create models directory
    os.makedirs("models", exist_ok=True)
    
    # Check if model already exists
    if os.path.exists(MODEL_PATH):
        print(f"✅ Model already exists: {MODEL_PATH}")
        return True
    
    print(f"📥 Downloading model ({MODEL_SIZE})...")
    print(f"📂 URL: {MODEL_URL}")
    print(f"💾 Destination: {MODEL_PATH}")
    print()
    print("⏳ This may take several minutes depending on your internet speed...")
    
    try:
        # Download with progress bar
        response = requests.get(MODEL_URL, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(MODEL_PATH, 'wb') as f:
            downloaded = 0
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        print(f"\r📊 Progress: {percent:.1f}% ({downloaded:,} / {total_size:,} bytes)", end="")
        
        print("\n✅ Model downloaded successfully!")
        print(f"📁 Saved to: {MODEL_PATH}")
        
        # Verify file size
        actual_size = os.path.getsize(MODEL_PATH)
        print(f"📊 File size: {actual_size:,} bytes ({actual_size/1024/1024:.1f} MB)")
        
        return True
        
    except requests.RequestException as e:
        print(f"\n❌ Download failed: {e}")
        return False
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return False

if __name__ == "__main__":
    success = download_model()
    if success:
        print("\n🎉 Ready to use the grape disease detector!")
        print("Run: python app.py")
    else:
        print("\n💡 Manual download:")
        print(f"1. Download from: {MODEL_URL}")
        print(f"2. Save as: {MODEL_PATH}")
        print("3. Then run: python app.py")