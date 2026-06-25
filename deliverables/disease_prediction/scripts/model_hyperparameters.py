# First Party Imports
import os
import sys
from typing import Dict, Any, List
import logging
from pathlib import Path

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
from logs.setup_logs import setup_logging

setup_logging()
logger = logging.getLogger("DiseasePrediction")

class HyperparameterManager:
    """Manages hyperparameter configurations for different machine learning models."""
    
    def __init__(self):
        self.logger = logger
        self.hyperparameters = {
            'RandomForestClassifier': {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'random_state': [42]
            },
            'LogisticRegression': {
                'penalty': ['l1', 'l2', 'elasticnet', 'none'],
                'C': [0.01, 0.1, 1.0, 10.0],
                'solver': ['lbfgs', 'saga', 'liblinear'],
                'max_iter': [100, 200, 500]
            },
            'SVC': {
                'C': [0.1, 1.0, 10.0],
                'kernel': ['linear', 'poly', 'rbf', 'sigmoid'],
                'gamma': ['scale', 'auto'],
                'degree': [2, 3, 4]
            },
            'GradientBoostingClassifier': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'random_state': [42]
            },
            'XGBClassifier': {
                'n_estimators': [100, 200, 300],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [3, 6, 9],
                'subsample': [0.7, 0.8, 1.0],
                'colsample_bytree': [0.7, 0.8, 1.0],
                'enable_categorical': [True],
            },
            'KNeighborsClassifier': {
                'n_neighbors': [3, 5, 7, 9],
                'weights': ['uniform', 'distance'],
                'algorithm': ['auto', 'ball_tree', 'kd_tree', 'brute']
            },
            'GaussianNB': {},
            'DecisionTreeClassifier': {
                'criterion': ['gini', 'entropy', 'log_loss'],
                'splitter': ['best', 'random'],
                'max_depth': [5, 10, 20, None]
            },
            'AdaBoostClassifier': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2]
            },
            'SGDClassifier': {
                'loss': ['hinge', 'log', 'modified_huber'],
                'penalty': ['l2', 'l1', 'elasticnet'],
                'alpha': [0.0001, 0.001, 0.01]
            }
        }
    
    def get_hyperparameters(self, model_name: str) -> Dict[str, Any]:
        """
        Retrieve hyperparameters for a specific model.
        
        Args:
            model_name: Name of the machine learning model
            
        Returns:
            Dictionary containing hyperparameters for the specified model
            
        Raises:
            KeyError: If model name is not found in hyperparameters dictionary
        """
        try:
            self.logger.info(f"Retrieving hyperparameters for [{model_name}]")
            
            if not isinstance(model_name, str):
                raise TypeError("Model name must be a string")
                
            if model_name not in self.hyperparameters:
                available_models = list(self.hyperparameters.keys())
                self.logger.exception(f"Model [{model_name}] not found. Available models: {available_models}")
                raise KeyError(f"Model [{model_name}] not found in hyperparameters dictionary")
                
            params = self.hyperparameters[model_name]
            self.logger.debug(f"Retrieved parameters for [{model_name}]: {params}")
            
            return params
            
        except Exception as e:
            self.logger.exception(f"Error retrieving hyperparameters: {str(e)}")
            raise
            
    def list_available_models(self) -> List[str]:
        """Return list of all available model names."""
        return list(self.hyperparameters.keys())


# # Initialize hyperparameter manager
# param_manager = HyperparameterManager()

# try:
#     # Get hyperparameters for specific model
#     xgb_params = param_manager.get_hyperparameters('XGBClassifier')
#     print(xgb_params)
#     # List all available models
#     available_models = param_manager.list_available_models()
    
# except Exception as e:
#     logger.exception(f"Error in hyperparameter retrieval: {str(e)}")
