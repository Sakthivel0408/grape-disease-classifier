#!/usr/bin/env python3
"""
🍇 Grape Leaf Disease Detector - Package Setup
==============================================

Professional setup script for the Grape Disease Detector application.
Handles dependency installation and environment configuration.

Usage:
    python setup.py install    # Install as package
    python setup.py develop    # Install in development mode
    python setup.py --help     # Show help
"""

from setuptools import setup, find_packages
import os
import sys

# Read README file
def read_readme():
    """Read README file for long description."""
    try:
        with open("README.md", "r", encoding="utf-8") as fh:
            return fh.read()
    except FileNotFoundError:
        return "Grape Leaf Disease Detector - AI-powered plant disease detection"

# Read requirements
def read_requirements():
    """Read requirements from requirements.txt."""
    try:
        with open("requirements.txt", "r", encoding="utf-8") as fh:
            return [line.strip() for line in fh if line.strip() and not line.startswith("#")]
    except FileNotFoundError:
        return ["tensorflow>=2.10.0", "Pillow>=9.0.0", "numpy>=1.21.0"]

# Package information
NAME = "grape-disease-detector"
VERSION = "1.0.0"
AUTHOR = "Sakthivel A"
EMAIL = "asakthivel0408@gmail.com"
DESCRIPTION = "AI-powered grape leaf disease detection with 96.3% accuracy"
URL = "https://github.com/Sakthivel0408/grape-disease-classifier"
LICENSE = "MIT"

# Classifiers
CLASSIFIERS = [
    "Development Status :: 5 - Production/Stable",
    "Intended Audience :: Developers",
    "Intended Audience :: Science/Research", 
    "License :: OSI Approved :: MIT License",
    "Operating System :: OS Independent",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.8",
    "Programming Language :: Python :: 3.9",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
    "Topic :: Scientific/Engineering :: Image Recognition",
    "Topic :: Software Development :: Libraries :: Python Modules",
]

# Keywords
KEYWORDS = [
    "deep-learning", "computer-vision", "agriculture", "plant-disease", 
    "tensorflow", "cnn", "image-classification", "grape", "ai", "machine-learning"
]

# Entry points for command-line scripts
ENTRY_POINTS = {
    "console_scripts": [
        "grape-detector=app:main",
    ],
}

# Package data
PACKAGE_DATA = {
    "": ["*.h5", "*.md", "*.txt", "*.yml", "*.yaml"],
}

def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 8):
        print("❌ Error: Python 3.8 or higher is required!")
        print(f"   Current version: {sys.version}")
        print("   Please upgrade Python and try again.")
        sys.exit(1)
    else:
        print(f"✅ Python {sys.version.split()[0]} - Compatible")

def setup_package():
    """Setup the package."""
    print("🍇 Grape Disease Detector - Package Setup")
    print("=" * 45)
    print()
    
    # Check Python version
    check_python_version()
    
    # Setup configuration
    setup(
        name=NAME,
        version=VERSION,
        author=AUTHOR,
        author_email=EMAIL,
        description=DESCRIPTION,
        long_description=read_readme(),
        long_description_content_type="text/markdown",
        url=URL,
        license=LICENSE,
        packages=find_packages(),
        classifiers=CLASSIFIERS,
        keywords=" ".join(KEYWORDS),
        python_requires=">=3.8",
        install_requires=read_requirements(),
        entry_points=ENTRY_POINTS,
        package_data=PACKAGE_DATA,
        include_package_data=True,
        zip_safe=False,
        
        # Optional dependencies
        extras_require={
            "dev": [
                "jupyter>=1.0.0",
                "matplotlib>=3.5.0",
                "scikit-learn>=1.1.0",
                "pytest>=6.0.0",
                "black>=22.0.0",
                "flake8>=4.0.0",
            ],
            "notebooks": [
                "jupyter>=1.0.0",
                "matplotlib>=3.5.0",
                "seaborn>=0.11.0",
                "plotly>=5.0.0",
            ],
        },
        
        # Project URLs
        project_urls={
            "Bug Reports": f"{URL}/issues",
            "Source": URL,
            "Documentation": f"{URL}/wiki",
        },
    )
    
    print()
    print("🎉 Setup completed successfully!")
    print()
    print("📋 Next steps:")
    print("   1. Install dependencies: pip install -r requirements.txt")
    print("   2. Run the app: python app.py")
    print("   3. Or use command: grape-detector")
    print()

if __name__ == "__main__":
    setup_package()