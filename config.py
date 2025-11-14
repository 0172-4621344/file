"""
Configuration file for the Medical Image Diagnosis AI System
Contains all system parameters, model configurations, and settings
"""

import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
REPORTS_DIR = BASE_DIR / "reports"

# Ensure directories exist
for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR, REPORTS_DIR]:
    directory.mkdir(exist_ok=True)

# Model configurations
MODEL_CONFIG = {
    "image_size": (224, 224),
    "batch_size": 32,
    "epochs": 50,
    "learning_rate": 0.001,
    "early_stopping_patience": 10,
    "model_architecture": "EfficientNetB0",  # Options: ResNet50, EfficientNetB0, DenseNet121
}

# Disease categories for different imaging modalities
DISEASE_CATEGORIES = {
    "chest_xray": [
        "Normal",
        "Pneumonia",
        "COVID-19",
        "Tuberculosis",
        "Lung Cancer"
    ],
    "brain_mri": [
        "Normal",
        "Glioma",
        "Meningioma",
        "Pituitary Tumor"
    ],
    "bone_xray": [
        "Normal",
        "Fracture",
        "Arthritis"
    ]
}

# Confidence thresholds
CONFIDENCE_THRESHOLDS = {
    "high": 0.85,
    "medium": 0.65,
    "low": 0.50
}

# Privacy and security settings
PRIVACY_CONFIG = {
    "anonymize_data": True,
    "enable_audit_log": True,
    "data_retention_days": 90,
    "encryption_enabled": True,
    "require_consent": True
}

# User interface settings
UI_CONFIG = {
    "theme": "light",
    "max_upload_size_mb": 10,
    "supported_formats": [".jpg", ".jpeg", ".png", ".dcm"],
    "enable_accessibility": True,
    "show_explanations": True
}

# Explainability settings
EXPLAINABILITY_CONFIG = {
    "enable_gradcam": True,
    "enable_lime": False,  # Can be enabled for additional explanations
    "heatmap_alpha": 0.4,
    "colormap": "jet"
}

# Validation and testing
VALIDATION_CONFIG = {
    "test_split": 0.2,
    "validation_split": 0.1,
    "cross_validation_folds": 5,
    "random_seed": 42
}

# Ethical AI metrics
ETHICS_CONFIG = {
    "monitor_bias": True,
    "fairness_metrics": ["demographic_parity", "equal_opportunity"],
    "transparency_level": "high",
    "human_in_the_loop": True
}

# System metadata
SYSTEM_INFO = {
    "name": "MediVision AI",
    "version": "1.0.0",
    "description": "Human-Centered AI System for Medical Image Diagnosis",
    "developer": "Healthcare AI Research Team",
    "last_updated": "2025-11-14"
}
