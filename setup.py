#!/usr/bin/env python3
"""
🛠️ Setup Script for Grape Disease Detector
===========================================

This script helps you install all the required packages
to run the Grape Disease Detector application.

Just run this file first, then run grape_disease_detector.py!
"""

import subprocess
import sys
import os

def install_package(package_name):
    """Install a Python package using pip."""
    try:
        print(f"📦 Installing {package_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
        print(f"✅ {package_name} installed successfully!")
        return True
    except subprocess.CalledProcessError:
        print(f"❌ Failed to install {package_name}")
        return False

def check_package(package_name):
    """Check if a package is already installed."""
    try:
        __import__(package_name)
        return True
    except ImportError:
        return False

def main():
    """Main setup function."""
    print("🍇 Grape Disease Detector - Setup")
    print("=" * 40)
    print()
    
    # Required packages
    packages = {
        'tensorflow': 'tensorflow',
        'PIL': 'Pillow',
        'numpy': 'numpy',
        'tkinter': None  # Usually comes with Python
    }
    
    print("🔍 Checking required packages...")
    print()
    
    need_to_install = []
    
    for package, pip_name in packages.items():
        if package == 'tkinter':
            # Special check for tkinter
            try:
                import tkinter
                print(f"✅ {package} is already installed")
            except ImportError:
                print(f"❌ {package} is not available")
                print("   Note: tkinter usually comes with Python. You may need to:")
                print("   - Install python3-tk on Linux: sudo apt-get install python3-tk")
                print("   - Reinstall Python with tkinter support")
        else:
            if check_package(package):
                print(f"✅ {package} is already installed")
            else:
                print(f"❌ {package} is not installed")
                if pip_name:
                    need_to_install.append(pip_name)
    
    print()
    
    if need_to_install:
        print(f"📥 Need to install: {', '.join(need_to_install)}")
        print()
        
        response = input("Do you want to install missing packages? (y/n): ").lower().strip()
        
        if response in ['y', 'yes']:
            print()
            print("🚀 Installing packages...")
            print()
            
            all_success = True
            for package in need_to_install:
                success = install_package(package)
                if not success:
                    all_success = False
                print()
            
            if all_success:
                print("🎉 All packages installed successfully!")
                print()
                print("✅ Setup complete! You can now run:")
                print("   python grape_disease_detector.py")
            else:
                print("⚠️ Some packages failed to install.")
                print("Please try installing them manually:")
                for package in need_to_install:
                    print(f"   pip install {package}")
        else:
            print("⏭️ Skipping package installation.")
            print("Please install missing packages manually before running the app.")
    else:
        print("🎉 All required packages are already installed!")
        print()
        print("✅ You're ready to run:")
        print("   python grape_disease_detector.py")
    
    print()
    print("📋 Requirements Summary:")
    print("- Python 3.7 or higher")
    print("- TensorFlow 2.x")
    print("- Pillow (PIL)")
    print("- NumPy")
    print("- tkinter (GUI library)")
    print("- best_grape_model.h5 (AI model file)")
    print()
    
    # Check for model file
    if os.path.exists('best_grape_model.h5'):
        print("✅ AI model file (best_grape_model.h5) found!")
    else:
        print("⚠️ AI model file (best_grape_model.h5) not found!")
        print("   Make sure to place the model file in the same folder as the app.")
    
    print()
    print("🎯 Ready to detect grape diseases!")

if __name__ == "__main__":
    main()