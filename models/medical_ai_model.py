"""
Medical AI Model Implementation
Includes CNN architectures, training, prediction, and explainability features
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0, ResNet50, DenseNet121
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from typing import Tuple, List, Dict, Optional
import cv2
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import json

class MedicalImageClassifier:
    """
    Deep learning model for medical image classification with explainability
    """
    
    def __init__(self, 
                 num_classes: int,
                 input_shape: Tuple[int, int, int] = (224, 224, 3),
                 architecture: str = 'EfficientNetB0'):
        """
        Initialize the medical image classifier
        
        Args:
            num_classes: Number of disease categories
            input_shape: Input image shape
            architecture: Base architecture to use
        """
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.architecture = architecture
        self.model = None
        self.history = None
        self.class_names = []
        
    def build_model(self, pretrained: bool = True) -> keras.Model:
        """
        Build the CNN model with transfer learning
        
        Args:
            pretrained: Whether to use pretrained weights
            
        Returns:
            Compiled Keras model
        """
        # Select base model
        if self.architecture == 'EfficientNetB0':
            base_model = EfficientNetB0(
                include_top=False,
                weights='imagenet' if pretrained else None,
                input_shape=self.input_shape
            )
        elif self.architecture == 'ResNet50':
            base_model = ResNet50(
                include_top=False,
                weights='imagenet' if pretrained else None,
                input_shape=self.input_shape
            )
        elif self.architecture == 'DenseNet121':
            base_model = DenseNet121(
                include_top=False,
                weights='imagenet' if pretrained else None,
                input_shape=self.input_shape
            )
        else:
            raise ValueError(f"Unknown architecture: {self.architecture}")
        
        # Freeze base model layers initially
        base_model.trainable = False
        
        # Build complete model
        inputs = keras.Input(shape=self.input_shape)
        
        # Preprocessing
        x = layers.Rescaling(1./255)(inputs)
        
        # Base model
        x = base_model(x, training=False)
        
        # Classification head
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.2)(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        # Create model
        self.model = keras.Model(inputs=inputs, outputs=outputs, name=f'MedicalAI_{self.architecture}')
        
        # Compile model
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy', keras.metrics.AUC(name='auc'), 
                    keras.metrics.Precision(name='precision'),
                    keras.metrics.Recall(name='recall')]
        )
        
        return self.model
    
    def train(self, 
              train_data: np.ndarray,
              train_labels: np.ndarray,
              val_data: np.ndarray,
              val_labels: np.ndarray,
              epochs: int = 50,
              batch_size: int = 32) -> Dict:
        """
        Train the model
        
        Args:
            train_data: Training images
            train_labels: Training labels
            val_data: Validation images
            val_labels: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size
            
        Returns:
            Training history
        """
        if self.model is None:
            self.build_model()
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7
            ),
            keras.callbacks.ModelCheckpoint(
                'best_model.h5',
                monitor='val_accuracy',
                save_best_only=True
            )
        ]
        
        # Data augmentation
        datagen = ImageDataGenerator(
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            zoom_range=0.1,
            fill_mode='nearest'
        )
        
        # Train model
        self.history = self.model.fit(
            datagen.flow(train_data, train_labels, batch_size=batch_size),
            validation_data=(val_data, val_labels),
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history.history
    
    def predict(self, image: np.ndarray, return_confidence: bool = True) -> Dict:
        """
        Make prediction on a single image
        
        Args:
            image: Input image
            return_confidence: Whether to return confidence scores
            
        Returns:
            Prediction results dictionary
        """
        if self.model is None:
            raise ValueError("Model not built or loaded")
        
        # Ensure image has batch dimension
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        # Make prediction
        predictions = self.model.predict(image, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class])
        
        result = {
            'predicted_class': int(predicted_class),
            'predicted_label': self.class_names[predicted_class] if self.class_names else f"Class_{predicted_class}",
            'confidence': confidence,
            'confidence_level': self._get_confidence_level(confidence)
        }
        
        if return_confidence:
            result['all_probabilities'] = {
                self.class_names[i] if self.class_names else f"Class_{i}": float(predictions[0][i])
                for i in range(len(predictions[0]))
            }
        
        return result
    
    def _get_confidence_level(self, confidence: float) -> str:
        """Categorize confidence level"""
        if confidence >= 0.85:
            return "High"
        elif confidence >= 0.65:
            return "Medium"
        else:
            return "Low"
    
    def evaluate(self, test_data: np.ndarray, test_labels: np.ndarray) -> Dict:
        """
        Evaluate model performance
        
        Args:
            test_data: Test images
            test_labels: Test labels
            
        Returns:
            Evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not built or loaded")
        
        # Get predictions
        predictions = self.model.predict(test_data)
        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = np.argmax(test_labels, axis=1)
        
        # Calculate metrics
        test_loss, test_acc, test_auc, test_precision, test_recall = self.model.evaluate(
            test_data, test_labels, verbose=0
        )
        
        # Classification report
        report = classification_report(
            true_classes, 
            predicted_classes,
            target_names=self.class_names if self.class_names else None,
            output_dict=True
        )
        
        # Confusion matrix
        cm = confusion_matrix(true_classes, predicted_classes)
        
        results = {
            'test_loss': float(test_loss),
            'test_accuracy': float(test_acc),
            'test_auc': float(test_auc),
            'test_precision': float(test_precision),
            'test_recall': float(test_recall),
            'classification_report': report,
            'confusion_matrix': cm.tolist()
        }
        
        return results
    
    def save_model(self, filepath: str):
        """Save model to file"""
        if self.model:
            self.model.save(filepath)
            # Save class names
            with open(filepath.replace('.h5', '_classes.json'), 'w') as f:
                json.dump(self.class_names, f)
    
    def load_model(self, filepath: str):
        """Load model from file"""
        self.model = keras.models.load_model(filepath)
        # Load class names
        try:
            with open(filepath.replace('.h5', '_classes.json'), 'r') as f:
                self.class_names = json.load(f)
        except FileNotFoundError:
            print("Class names file not found")


class GradCAMExplainer:
    """
    Gradient-weighted Class Activation Mapping for model explainability
    """
    
    def __init__(self, model: keras.Model, layer_name: Optional[str] = None):
        """
        Initialize Grad-CAM explainer
        
        Args:
            model: Trained Keras model
            layer_name: Name of the convolutional layer to visualize
        """
        self.model = model
        
        # Find last convolutional layer if not specified
        if layer_name is None:
            for layer in reversed(model.layers):
                if len(layer.output_shape) == 4:  # Conv layer
                    layer_name = layer.name
                    break
        
        self.layer_name = layer_name
        self.grad_model = self._build_grad_model()
    
    def _build_grad_model(self) -> keras.Model:
        """Build gradient model for Grad-CAM"""
        return keras.Model(
            inputs=self.model.input,
            outputs=[
                self.model.get_layer(self.layer_name).output,
                self.model.output
            ]
        )
    
    def generate_heatmap(self, 
                        image: np.ndarray, 
                        class_idx: Optional[int] = None) -> np.ndarray:
        """
        Generate Grad-CAM heatmap
        
        Args:
            image: Input image
            class_idx: Target class index (uses predicted class if None)
            
        Returns:
            Heatmap as numpy array
        """
        # Ensure batch dimension
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        # Get gradients
        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(image)
            
            if class_idx is None:
                class_idx = tf.argmax(predictions[0])
            
            class_channel = predictions[:, class_idx]
        
        # Compute gradients
        grads = tape.gradient(class_channel, conv_outputs)
        
        # Global average pooling of gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight feature maps by gradients
        conv_outputs = conv_outputs[0]
        pooled_grads = pooled_grads.numpy()
        conv_outputs = conv_outputs.numpy()
        
        for i in range(len(pooled_grads)):
            conv_outputs[:, :, i] *= pooled_grads[i]
        
        # Create heatmap
        heatmap = np.mean(conv_outputs, axis=-1)
        heatmap = np.maximum(heatmap, 0)  # ReLU
        
        # Normalize
        if heatmap.max() > 0:
            heatmap /= heatmap.max()
        
        return heatmap
    
    def overlay_heatmap(self, 
                       image: np.ndarray, 
                       heatmap: np.ndarray,
                       alpha: float = 0.4,
                       colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
        """
        Overlay heatmap on original image
        
        Args:
            image: Original image
            heatmap: Grad-CAM heatmap
            alpha: Transparency of heatmap
            colormap: OpenCV colormap
            
        Returns:
            Image with heatmap overlay
        """
        # Resize heatmap to match image
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        
        # Convert heatmap to RGB
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, colormap)
        
        # Ensure image is uint8
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        
        # Overlay
        overlayed = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
        
        return overlayed


class UncertaintyQuantifier:
    """
    Quantify prediction uncertainty using Monte Carlo Dropout
    """
    
    def __init__(self, model: keras.Model, n_iterations: int = 30):
        """
        Initialize uncertainty quantifier
        
        Args:
            model: Trained model with dropout layers
            n_iterations: Number of Monte Carlo iterations
        """
        self.model = model
        self.n_iterations = n_iterations
    
    def predict_with_uncertainty(self, image: np.ndarray) -> Dict:
        """
        Make prediction with uncertainty estimation
        
        Args:
            image: Input image
            
        Returns:
            Prediction with uncertainty metrics
        """
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        # Multiple predictions with dropout enabled
        predictions = []
        for _ in range(self.n_iterations):
            pred = self.model(image, training=True)
            predictions.append(pred.numpy()[0])
        
        predictions = np.array(predictions)
        
        # Calculate statistics
        mean_pred = np.mean(predictions, axis=0)
        std_pred = np.std(predictions, axis=0)
        
        predicted_class = np.argmax(mean_pred)
        confidence = float(mean_pred[predicted_class])
        uncertainty = float(std_pred[predicted_class])
        
        return {
            'predicted_class': int(predicted_class),
            'confidence': confidence,
            'uncertainty': uncertainty,
            'uncertainty_level': 'High' if uncertainty > 0.1 else 'Medium' if uncertainty > 0.05 else 'Low',
            'mean_probabilities': mean_pred.tolist(),
            'std_probabilities': std_pred.tolist()
        }
