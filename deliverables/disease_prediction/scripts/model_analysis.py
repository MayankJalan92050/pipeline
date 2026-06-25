# First Party Imports
import os
import sys
import logging
from pathlib import Path

# Third Party Imports
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List, Any

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
from logs.setup_logs import setup_logging

setup_logging()

logger = logging.getLogger("DiseasePrediction")
logger.info("Logging setup complete!")

class ShapAnalyzer:
    """
    A class for analyzing SHAP values specifically for CKD-positive patients.
    Provides functionality to identify and visualize the most influential features
    in the model's predictions.
    """
    
    def __init__(self, output_directory: str = r"deliverables/disease_prediction/output") -> None:
        """
            Initializes the ShapAnalyzer class with the specified output directory. If the output directory does not exist, it will be created.
            
            Args:
                output_directory (str): The path to the output directory where analysis results will be saved. Defaults to "deliverables/disease_prediction/output".
        """      
        self.logger = logger
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        
    def analyze_ckd_patient(
        self, 
        trained_model: Any,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        top_n: int = 150
    ) -> Tuple[List[tuple], List[str]]:
        """
        Analyze SHAP values for a CKD-positive patient and return top influential features.
        
        Args:
            trained_model: The trained machine learning model
            X_val: Validation features DataFrame
            y_val: Validation target Series
            top_n: Number of top features to return (default: 150)
            
        Returns:
            Tuple containing:
                - List of tuples (feature_name, shap_value) for top features
                - List of top feature names
                
        Raises:
            ValueError: If no CKD-positive patients found or invalid input
        """
        self.logger.info("Starting SHAP analysis for CKD-positive patient")
        
        try:
            # Select numeric features
            X_val_numeric = X_val.select_dtypes(include=[np.number])
            self.logger.debug(f"Selected [{X_val_numeric.shape[1]}] numeric features")
            
            # Initialize SHAP Explainer
            self.logger.info("Initializing SHAP Explainer")
            explainer = shap.TreeExplainer(trained_model, X_val_numeric, check_additivity=False)
            shap_values = explainer(X_val_numeric)
            
            # Find CKD-positive patients
            ckd_positive_indices = X_val[y_val == 1].index
            if len(ckd_positive_indices) == 0:
                self.logger.exception("No CKD-positive patients found in validation set")
                raise ValueError("No CKD-positive patients found in X_val!")
            
            # Get patient index
            patient_index = np.where(X_val_numeric.index == ckd_positive_indices[0])[0][0]
            shap_patient_values = shap_values[patient_index]
            
            # Generate visualization
            self.logger.info("Generating and saving waterfall plot")
            self._create_waterfall_plot(shap_patient_values)
            
            # Calculate top features
            top_features = np.argsort(-np.abs(shap_patient_values.values))[:top_n]
            top_features_info = [
                (X_val_numeric.columns[i], shap_patient_values.values[i]) 
                for i in top_features
            ]
            top_shap_features = [X_val_numeric.columns[i] for i in top_features]
            
            # Log results
            self.logger.info(f"Identified top [{top_n}] features for CKD prediction")
            self._save_feature_importance(top_features_info)
            
            return top_features_info, top_shap_features
            
        except Exception as e:
            self.logger.exception(f"Error in SHAP analysis: {str(e)}")
            raise
            
    def _create_waterfall_plot(self, shap_values: Any) -> None:
        """
            Creates a waterfall plot to visualize the SHAP values for a single patient.
            
            The plot is saved to the `self.output_directory` with the filename "shap_waterfall_plot.png".
            
            Args:
                shap_values (Any): The SHAP values for the patient.
            
            Raises:
                Exception: If there is an error saving the waterfall plot.
        """
        try:
            plt.switch_backend('Agg')  # Set non-interactive backend
            plt.figure(figsize=(12, 8))
            shap.waterfall_plot(shap_values)
            plot_path = self.output_directory / "shap_waterfall_plot.png"
            plt.savefig(plot_path, bbox_inches='tight', dpi=300)
            # plt.close()
            self.logger.info(f"Saved waterfall plot to {plot_path}")
        except Exception as e:
            self.logger.exception(f"Failed to save waterfall plot: {str(e)}")
            
    def _save_feature_importance(self, feature_info: List[tuple]) -> None:
        """
            Generates the output file path for saving the top SHAP feature importance values.
            
            The output file is named "top_shap_values.txt" and is saved in the `self.output_directory` directory.
        """
        output_file = self.output_directory / "top_shap_values.txt"
        try:
            with open(output_file, 'w') as f:
                f.write("Top Key Features for CKD Prediction:\n")
                f.write("-" * 40 + "\n")
                for feature, shap_value in feature_info:
                    f.write(f"{feature}: SHAP Value = {shap_value:.4f}\n")
            self.logger.info(f"Saved feature importance to {output_file}")
        except Exception as e:
            self.logger.exception(f"Failed to save feature importance: {str(e)}")
