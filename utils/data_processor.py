"""
Data Processing Utilities for Medical Image Analysis
Handles image loading, preprocessing, augmentation, and anonymization
"""

import numpy as np
import cv2
from PIL import Image
import os
from typing import Tuple, Optional, List
import hashlib
from datetime import datetime

class MedicalImageProcessor:
    """
    Comprehensive medical image processing class with privacy-preserving features
    """
    
    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        """
        Initialize the image processor
        
        Args:
            target_size: Target dimensions for image resizing
        """
        self.target_size = target_size
        
    def load_image(self, image_path: str) -> Optional[np.ndarray]:
        """
        Load an image from file path
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Loaded image as numpy array or None if loading fails
        """
        try:
            if image_path.lower().endswith('.dcm'):
                # Handle DICOM files
                import pydicom
                dcm = pydicom.dcmread(image_path)
                image = dcm.pixel_array
                # Normalize DICOM image
                image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
                image = image.astype(np.uint8)
                if len(image.shape) == 2:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            else:
                # Handle standard image formats
                image = cv2.imread(image_path)
                if image is None:
                    image = np.array(Image.open(image_path))
                if len(image.shape) == 2:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                elif image.shape[2] == 4:
                    image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
            return image
        except Exception as e:
            print(f"Error loading image {image_path}: {str(e)}")
            return None
    
    def preprocess_image(self, image: np.ndarray, normalize: bool = True) -> np.ndarray:
        """
        Preprocess image for model input
        
        Args:
            image: Input image as numpy array
            normalize: Whether to normalize pixel values
            
        Returns:
            Preprocessed image
        """
        # Resize image
        image = cv2.resize(image, self.target_size, interpolation=cv2.INTER_AREA)
        
        # Convert to float32
        image = image.astype(np.float32)
        
        # Normalize if requested
        if normalize:
            image = image / 255.0
        
        return image
    
    def augment_image(self, image: np.ndarray, augmentation_type: str = 'random') -> np.ndarray:
        """
        Apply data augmentation to image
        
        Args:
            image: Input image
            augmentation_type: Type of augmentation to apply
            
        Returns:
            Augmented image
        """
        if augmentation_type == 'horizontal_flip':
            return cv2.flip(image, 1)
        elif augmentation_type == 'vertical_flip':
            return cv2.flip(image, 0)
        elif augmentation_type == 'rotation':
            angle = np.random.randint(-15, 15)
            h, w = image.shape[:2]
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            return cv2.warpAffine(image, M, (w, h))
        elif augmentation_type == 'brightness':
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            hsv = hsv.astype(np.float32)
            hsv[:, :, 2] = hsv[:, :, 2] * (0.8 + np.random.random() * 0.4)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2], 0, 255)
            hsv = hsv.astype(np.uint8)
            return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        elif augmentation_type == 'zoom':
            zoom_factor = 1.0 + np.random.uniform(-0.1, 0.1)
            h, w = image.shape[:2]
            new_h, new_w = int(h * zoom_factor), int(w * zoom_factor)
            resized = cv2.resize(image, (new_w, new_h))
            if zoom_factor > 1:
                start_h = (new_h - h) // 2
                start_w = (new_w - w) // 2
                return resized[start_h:start_h+h, start_w:start_w+w]
            else:
                pad_h = (h - new_h) // 2
                pad_w = (w - new_w) // 2
                return cv2.copyMakeBorder(resized, pad_h, h-new_h-pad_h, 
                                         pad_w, w-new_w-pad_w, cv2.BORDER_CONSTANT)
        else:
            # Random augmentation
            augmentations = ['horizontal_flip', 'rotation', 'brightness', 'zoom']
            chosen = np.random.choice(augmentations)
            return self.augment_image(image, chosen)
    
    def anonymize_image(self, image: np.ndarray, remove_text: bool = True) -> np.ndarray:
        """
        Anonymize medical image by removing potential identifying information
        
        Args:
            image: Input image
            remove_text: Whether to attempt text removal
            
        Returns:
            Anonymized image
        """
        anonymized = image.copy()
        
        if remove_text:
            # Simple approach: blur potential text regions (usually at borders)
            h, w = anonymized.shape[:2]
            border_size = int(h * 0.05)  # 5% border
            
            # Blur top and bottom borders where text often appears
            if border_size > 0:
                anonymized[:border_size, :] = cv2.GaussianBlur(
                    anonymized[:border_size, :], (51, 51), 0
                )
                anonymized[-border_size:, :] = cv2.GaussianBlur(
                    anonymized[-border_size:, :], (51, 51), 0
                )
        
        return anonymized
    
    def generate_patient_id(self, original_id: str) -> str:
        """
        Generate anonymized patient ID using hashing
        
        Args:
            original_id: Original patient identifier
            
        Returns:
            Anonymized patient ID
        """
        hash_object = hashlib.sha256(original_id.encode())
        return f"ANON_{hash_object.hexdigest()[:12].upper()}"
    
    def enhance_image(self, image: np.ndarray, method: str = 'clahe') -> np.ndarray:
        """
        Enhance image quality for better visualization and analysis
        
        Args:
            image: Input image
            method: Enhancement method ('clahe', 'histogram_eq', 'sharpen')
            
        Returns:
            Enhanced image
        """
        if method == 'clahe':
            # Contrast Limited Adaptive Histogram Equalization
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            enhanced = cv2.merge([l, a, b])
            return cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
        elif method == 'histogram_eq':
            # Standard histogram equalization
            yuv = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
            yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
            return cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)
        elif method == 'sharpen':
            # Sharpening filter
            kernel = np.array([[-1, -1, -1],
                             [-1,  9, -1],
                             [-1, -1, -1]])
            return cv2.filter2D(image, -1, kernel)
        else:
            return image
    
    def extract_roi(self, image: np.ndarray, roi_coords: Optional[Tuple] = None) -> np.ndarray:
        """
        Extract region of interest from image
        
        Args:
            image: Input image
            roi_coords: Coordinates (x, y, w, h) or None for auto-detection
            
        Returns:
            Extracted ROI
        """
        if roi_coords:
            x, y, w, h = roi_coords
            return image[y:y+h, x:x+w]
        else:
            # Auto-detect ROI by finding the largest contour
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            _, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(largest_contour)
                return image[y:y+h, x:x+w]
            else:
                return image


class DatasetGenerator:
    """
    Generate synthetic medical image datasets for demonstration purposes
    """
    
    @staticmethod
    def create_sample_dataset(output_dir: str, num_samples: int = 20):
        """
        Create sample medical images for demonstration
        
        Args:
            output_dir: Directory to save sample images
            num_samples: Number of sample images to generate
        """
        os.makedirs(output_dir, exist_ok=True)
        
        categories = ['normal', 'pneumonia', 'covid19', 'tumor']
        
        for category in categories:
            category_dir = os.path.join(output_dir, category)
            os.makedirs(category_dir, exist_ok=True)
            
            for i in range(num_samples // len(categories)):
                # Create synthetic medical image
                img = DatasetGenerator._generate_synthetic_medical_image(category)
                filename = f"{category}_{i:03d}.png"
                filepath = os.path.join(category_dir, filename)
                cv2.imwrite(filepath, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    
    @staticmethod
    def _generate_synthetic_medical_image(category: str) -> np.ndarray:
        """
        Generate a synthetic medical image for demonstration
        
        Args:
            category: Disease category
            
        Returns:
            Synthetic medical image
        """
        # Create base image (simulating chest X-ray)
        img = np.ones((224, 224, 3), dtype=np.uint8) * 30
        
        # Add lung-like structures
        center_x, center_y = 112, 112
        
        # Left lung
        cv2.ellipse(img, (80, 112), (40, 60), 0, 0, 360, (60, 60, 60), -1)
        # Right lung
        cv2.ellipse(img, (144, 112), (40, 60), 0, 0, 360, (60, 60, 60), -1)
        
        # Add category-specific features
        if category == 'pneumonia':
            # Add cloudy patches
            for _ in range(5):
                x = np.random.randint(60, 164)
                y = np.random.randint(80, 144)
                cv2.circle(img, (x, y), np.random.randint(10, 20), (90, 90, 90), -1)
        elif category == 'covid19':
            # Add ground-glass opacities
            for _ in range(8):
                x = np.random.randint(60, 164)
                y = np.random.randint(80, 144)
                cv2.circle(img, (x, y), np.random.randint(8, 15), (80, 80, 80), -1)
        elif category == 'tumor':
            # Add mass
            x = np.random.randint(70, 154)
            y = np.random.randint(90, 134)
            cv2.circle(img, (x, y), np.random.randint(15, 25), (100, 100, 100), -1)
        
        # Add noise for realism
        noise = np.random.normal(0, 10, img.shape).astype(np.uint8)
        img = cv2.add(img, noise)
        
        return img
