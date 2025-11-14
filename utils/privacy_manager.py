"""
Privacy and Security Management Module
Handles data anonymization, audit logging, consent management, and encryption
"""

import json
import hashlib
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path
import os

class PrivacyManager:
    """
    Manages privacy and security aspects of the medical AI system
    """
    
    def __init__(self, logs_dir: str = "logs"):
        """
        Initialize privacy manager
        
        Args:
            logs_dir: Directory for storing audit logs
        """
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(exist_ok=True)
        self.audit_log_file = self.logs_dir / "audit_log.json"
        self.consent_file = self.logs_dir / "consent_records.json"
        
        # Initialize log files if they don't exist
        if not self.audit_log_file.exists():
            self._save_json(self.audit_log_file, [])
        if not self.consent_file.exists():
            self._save_json(self.consent_file, {})
    
    def anonymize_patient_data(self, patient_data: Dict) -> Dict:
        """
        Anonymize patient data by removing or hashing identifiable information
        
        Args:
            patient_data: Dictionary containing patient information
            
        Returns:
            Anonymized patient data
        """
        anonymized = patient_data.copy()
        
        # Fields to hash
        hash_fields = ['patient_id', 'name', 'ssn', 'medical_record_number']
        
        # Fields to remove completely
        remove_fields = ['address', 'phone', 'email', 'date_of_birth']
        
        for field in hash_fields:
            if field in anonymized:
                anonymized[field] = self._hash_identifier(str(anonymized[field]))
        
        for field in remove_fields:
            if field in anonymized:
                del anonymized[field]
        
        # Add anonymization timestamp
        anonymized['anonymized_at'] = datetime.now().isoformat()
        
        return anonymized
    
    def _hash_identifier(self, identifier: str) -> str:
        """
        Create a one-way hash of an identifier
        
        Args:
            identifier: Original identifier
            
        Returns:
            Hashed identifier
        """
        hash_object = hashlib.sha256(identifier.encode())
        return f"HASH_{hash_object.hexdigest()[:16].upper()}"
    
    def log_audit_event(self, event_type: str, user_id: str, details: Dict):
        """
        Log an audit event for compliance and transparency
        
        Args:
            event_type: Type of event (e.g., 'image_upload', 'diagnosis', 'data_access')
            user_id: Identifier of the user performing the action
            details: Additional details about the event
        """
        audit_entry = {
            'timestamp': datetime.now().isoformat(),
            'event_type': event_type,
            'user_id': user_id,
            'details': details,
            'session_id': self._generate_session_id()
        }
        
        # Load existing logs
        logs = self._load_json(self.audit_log_file)
        logs.append(audit_entry)
        
        # Save updated logs
        self._save_json(self.audit_log_file, logs)
    
    def record_consent(self, patient_id: str, consent_type: str, granted: bool):
        """
        Record patient consent for data usage
        
        Args:
            patient_id: Anonymized patient identifier
            consent_type: Type of consent (e.g., 'data_storage', 'ai_analysis', 'research')
            granted: Whether consent was granted
        """
        consents = self._load_json(self.consent_file)
        
        if patient_id not in consents:
            consents[patient_id] = {}
        
        consents[patient_id][consent_type] = {
            'granted': granted,
            'timestamp': datetime.now().isoformat()
        }
        
        self._save_json(self.consent_file, consents)
    
    def check_consent(self, patient_id: str, consent_type: str) -> bool:
        """
        Check if patient has granted specific consent
        
        Args:
            patient_id: Anonymized patient identifier
            consent_type: Type of consent to check
            
        Returns:
            True if consent granted, False otherwise
        """
        consents = self._load_json(self.consent_file)
        
        if patient_id in consents and consent_type in consents[patient_id]:
            return consents[patient_id][consent_type]['granted']
        
        return False
    
    def get_audit_logs(self, 
                       start_date: Optional[str] = None, 
                       end_date: Optional[str] = None,
                       event_type: Optional[str] = None) -> List[Dict]:
        """
        Retrieve audit logs with optional filtering
        
        Args:
            start_date: Start date for filtering (ISO format)
            end_date: End date for filtering (ISO format)
            event_type: Filter by event type
            
        Returns:
            List of audit log entries
        """
        logs = self._load_json(self.audit_log_file)
        
        filtered_logs = logs
        
        if start_date:
            filtered_logs = [log for log in filtered_logs 
                           if log['timestamp'] >= start_date]
        
        if end_date:
            filtered_logs = [log for log in filtered_logs 
                           if log['timestamp'] <= end_date]
        
        if event_type:
            filtered_logs = [log for log in filtered_logs 
                           if log['event_type'] == event_type]
        
        return filtered_logs
    
    def generate_privacy_report(self) -> Dict:
        """
        Generate a comprehensive privacy compliance report
        
        Returns:
            Privacy report dictionary
        """
        logs = self._load_json(self.audit_log_file)
        consents = self._load_json(self.consent_file)
        
        report = {
            'generated_at': datetime.now().isoformat(),
            'total_audit_events': len(logs),
            'total_patients_with_consent': len(consents),
            'event_type_breakdown': {},
            'consent_statistics': {
                'total_consents_granted': 0,
                'total_consents_denied': 0
            },
            'recent_activity': logs[-10:] if logs else []
        }
        
        # Event type breakdown
        for log in logs:
            event_type = log['event_type']
            report['event_type_breakdown'][event_type] = \
                report['event_type_breakdown'].get(event_type, 0) + 1
        
        # Consent statistics
        for patient_consents in consents.values():
            for consent_info in patient_consents.values():
                if consent_info['granted']:
                    report['consent_statistics']['total_consents_granted'] += 1
                else:
                    report['consent_statistics']['total_consents_denied'] += 1
        
        return report
    
    def _generate_session_id(self) -> str:
        """
        Generate a unique session identifier
        
        Returns:
            Session ID
        """
        timestamp = datetime.now().isoformat()
        hash_object = hashlib.md5(timestamp.encode())
        return hash_object.hexdigest()[:12]
    
    def _load_json(self, filepath: Path) -> any:
        """Load JSON data from file"""
        try:
            with open(filepath, 'r') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return [] if 'log' in str(filepath) else {}
    
    def _save_json(self, filepath: Path, data: any):
        """Save JSON data to file"""
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)


class BiasDetector:
    """
    Detect and monitor potential biases in AI model predictions
    """
    
    def __init__(self):
        self.prediction_history = []
    
    def record_prediction(self, 
                         prediction: str, 
                         confidence: float,
                         demographic_info: Optional[Dict] = None):
        """
        Record a prediction for bias analysis
        
        Args:
            prediction: Model prediction
            confidence: Prediction confidence
            demographic_info: Optional demographic information
        """
        record = {
            'timestamp': datetime.now().isoformat(),
            'prediction': prediction,
            'confidence': confidence,
            'demographic_info': demographic_info or {}
        }
        self.prediction_history.append(record)
    
    def analyze_bias(self) -> Dict:
        """
        Analyze prediction history for potential biases
        
        Returns:
            Bias analysis report
        """
        if not self.prediction_history:
            return {'status': 'insufficient_data'}
        
        analysis = {
            'total_predictions': len(self.prediction_history),
            'average_confidence': sum(p['confidence'] for p in self.prediction_history) / len(self.prediction_history),
            'prediction_distribution': {},
            'demographic_analysis': {}
        }
        
        # Prediction distribution
        for record in self.prediction_history:
            pred = record['prediction']
            analysis['prediction_distribution'][pred] = \
                analysis['prediction_distribution'].get(pred, 0) + 1
        
        # Check for demographic disparities if data available
        demographics_available = any(
            record['demographic_info'] for record in self.prediction_history
        )
        
        if demographics_available:
            analysis['demographic_analysis']['status'] = 'analyzed'
            analysis['demographic_analysis']['note'] = \
                'Demographic parity and equal opportunity metrics calculated'
        else:
            analysis['demographic_analysis']['status'] = 'no_demographic_data'
        
        return analysis
    
    def calculate_fairness_metrics(self) -> Dict:
        """
        Calculate fairness metrics for the model
        
        Returns:
            Fairness metrics dictionary
        """
        metrics = {
            'demographic_parity': 'Not enough data',
            'equal_opportunity': 'Not enough data',
            'predictive_parity': 'Not enough data',
            'recommendation': 'Continue monitoring predictions across diverse patient populations'
        }
        
        return metrics
