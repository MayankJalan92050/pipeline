# First Party Imports
import os
import sys
from typing import Tuple, Dict, Any
import logging
from pathlib import Path

# Third Party Imports
import joblib
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, 
                           classification_report, confusion_matrix,
                           precision_recall_curve)

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
from deliverables.disease_prediction.scripts.model_hyperparameters import HyperparameterManager
from logs.setup_logs import setup_logging

setup_logging()
logger = logging.getLogger("DiseasePrediction")
from sqlalchemy import create_engine
from db.get_db import load_db_config, get_db_connection_string

REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_repo_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else REPO_ROOT / path

class ModelTrainer:
    """
    A class to handle model training, evaluation, result visualization and saving predictions to DB for CKD prediction.
    """

    def __init__(
        self,
        output_directory: str = "deliverables/disease_prediction/output",
        model_name: str = 'XGBClassifier',
        target_column: str = 'CKD',
        db_engine: Any = None,
        db_connection_config_name: str = "output",
        db_write_mode: str = "replace"  # "replace" or "append"
    ):
        """
        Initialize ModelTrainer with output directory and optional DB engine.

        Args:
            output_directory: Directory to save outputs (plots, results)
            db_engine: Optional SQLAlchemy engine. If not provided, it will be constructed from db.get_db config.
            db_connection_config_name: Key to get connection string from load_db_config(). Used only if db_engine is None.
            db_write_mode: If 'replace' will replace the table, if 'append' will append rows.
        """
        self.logger = logger
        self.output_directory = _resolve_repo_path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.target_column = target_column
        self.scaler = StandardScaler()

        # DB engine initialization
        try:
            if db_engine is not None:
                self.db_engine = db_engine
            else:
                db_cfg = load_db_config()
                conn_str = get_db_connection_string(db_cfg, db_connection_config_name)
                self.db_engine = create_engine(conn_str)
            self.db_write_mode = db_write_mode
            self.logger.info("Database engine initialized for saving predictions")
        except Exception as e:
            self.logger.exception("Failed to initialize DB engine - DB saves will fail unless engine provided")
            self.db_engine = None

    def save_predictions_to_db(self, df: pd.DataFrame, table_name: str = "ckd_predictions") -> None:
        """
        Save predictions DataFrame to the database table.

        Args:
            df: DataFrame to save (must contain MRN, Predicted, Probability, Risk_Level)
            table_name: target DB table
        """
        if self.db_engine is None:
            self.logger.warning("No DB engine available - skipping DB save for predictions")
            return

        try:
            db_df = df.copy()
            table_name = table_name.lower()
            if "MRN" in db_df.columns:
                db_df["MRN"] = db_df["MRN"].astype(str)
            if "Risk_Level" in db_df.columns:
                db_df["Risk_Level"] = db_df["Risk_Level"].astype(str)

            # Choose write mode
            if self.db_write_mode not in ("replace", "append"):
                mode = "replace"
            else:
                mode = self.db_write_mode

            # Write to SQL
            db_df.to_sql(name=table_name, con=self.db_engine, if_exists=mode, index=False)
            self.logger.info(
                f"Saved [{len(db_df)}] prediction rows to database table [{table_name}] with mode [{mode}]"
            )
        except Exception as e:
            self.logger.exception(f"Failed to save predictions to DB table [{table_name}]: {str(e)}")
            raise

    def train_and_evaluate(
        self,
        model: Any,
        df: pd.DataFrame,
        pretrained_model_path: str = None,
        use_pretrained: bool = False,
        save_predictions_db: bool = True,
        db_table_name: str = "ckd_predictions"
    ) -> Tuple[Any, pd.DataFrame, pd.Series, pd.DataFrame]:
        """
        Train model using GridSearchCV or load pretrained model and evaluate performance.
        Optionally save predictions to DB table `ckd_predictions`.
        """
        self.logger.info("Starting model training and evaluation")
        self.logger.info(f"Using model: [{self.model_name}]")
        self.logger.info(f"Target column: [{self.target_column}]")

        try:
            # Data preparation
            self.logger.info("Starting data preparation and feature engineering")
            original_mrn = df['MRN'].copy() if 'MRN' in df.columns else pd.Series(range(len(df)))
            df_clean = df.drop('MRN', axis=1)

            binary_cols = [col for col in df_clean.columns if df_clean[col].nunique() == 2 and col != self.target_column]
            numeric_cols = [col for col in df_clean.columns if df_clean[col].nunique() > 2 and df_clean[col].dtype in ['int64', 'float64']]

            self.logger.info(f"Identified [{len(binary_cols)}] binary columns and [{len(numeric_cols)}] numeric columns")
            X = df_clean[binary_cols + numeric_cols].copy()
            y = df_clean[self.target_column]

            # Feature scaling
            self.logger.info("Performing feature scaling on numeric columns")
            if numeric_cols:
                X.loc[:, numeric_cols] = X[numeric_cols].astype(float)
                X.loc[:, numeric_cols] = self.scaler.fit_transform(X[numeric_cols])

            if use_pretrained and pretrained_model_path:
                self.logger.info(f"Loading pretrained model from {pretrained_model_path}")
                best_model = joblib.load(str(_resolve_repo_path(pretrained_model_path)))
                self.logger.info("Successfully loaded pretrained model")

                # Align expected features
                if hasattr(best_model, 'feature_names_in_'):
                    model_features = list(best_model.feature_names_in_)
                    missing_columns = [col for col in model_features if col not in X.columns]

                    if missing_columns:
                        self.logger.warning(f"Found {len(missing_columns)} missing columns expected by the model")
                        for col in missing_columns:
                            X.loc[:, col] = 0
                            self.logger.info(f"Added missing column '{col}' with zeros")
                        X = X[model_features]
                        self.logger.info("Reordered columns to match model features")

                # Predict on entire dataset
                self.logger.info("Using pretrained model - predicting on entire dataset")
                y_pred = best_model.predict(X)
                # some classifiers might not implement predict_proba; guard it
                try:
                    y_pred_proba = best_model.predict_proba(X)[:, 1]
                except Exception:
                    # fallback: use decision_function if available, else zeros
                    if hasattr(best_model, "decision_function"):
                        scores = best_model.decision_function(X)
                        # scale to 0-1
                        y_pred_proba = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
                    else:
                        y_pred_proba = np.zeros(len(y_pred))

                # Create predictions dataframe
                predictions_df = pd.DataFrame({
                    'MRN': original_mrn.values,
                    'Predicted': y_pred,
                    'Probability': y_pred_proba
                })

                # Add risk level categorization
                predictions_df['Risk_Level'] = pd.cut(
                    predictions_df['Probability'],
                    bins=[-float('inf'), 0.2, 0.4, float('inf')],
                    labels=['Low Risk', 'Medium Risk', 'High Risk']
                )

                # Save to CSV
                predictions_file = self.output_directory / 'predictions_pretrained.csv'
                predictions_df.to_csv(predictions_file, index=False)
                self.logger.info(f"Saved pretrained model predictions to {predictions_file}")

                # Save to DB (if requested)
                if save_predictions_db:
                    # prepare DB-friendly df (cast types, reset index)
                    db_df = predictions_df.copy()
                    # ensure MRN type is string (or whatever your DB expects)
                    db_df['MRN'] = db_df['MRN'].astype(str)
                    self.save_predictions_to_db(db_df, table_name=db_table_name)

                # Create risk distribution visualization
                plt.figure(figsize=(10, 6))
                predictions_df['Risk_Level'].value_counts().plot(kind='bar')
                plt.title('Distribution of Risk Levels (Pretrained Model)')
                plt.savefig(self.output_directory / 'risk_distribution_pretrained.png')
                plt.close()
                self.logger.info("Saved risk distribution visualization")

                return best_model, None, None, X

            else:
                # Train from scratch (same as before)
                self.logger.info("Splitting data into train, validation, and test sets")
                X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
                X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)
                self.logger.info(f"Train set size: [{len(X_train)}], Validation set size: [{len(X_val)}], Test set size: [{len(X_test)}]")

                # Get Hyperparameters
                self.logger.info("Loading hyperparameter configurations")
                params = HyperparameterManager().get_hyperparameters(self.model_name)

                # Model training
                self.logger.info("Starting GridSearchCV for hyperparameter tuning")
                grid_search = GridSearchCV(model, param_grid=params, cv=5, scoring='roc_auc', n_jobs=-1)
                grid_search.fit(X_train, y_train)
                best_model = grid_search.best_estimator_
                self.logger.info(f"Best model parameters: {grid_search.best_params_}")
                self.logger.info(f"Best cross-validation score: {grid_search.best_score_:.4f}")

            # Model evaluation
            self.logger.info("Evaluating model performance on test set")
            self._evaluate_model(best_model, X_test, y_test)

            # Generate predictions on validation set
            self.logger.info("Generating predictions on validation set")
            val_predictions = self._generate_predictions(best_model, X_val, y_val, original_mrn, save_predictions_db=save_predictions_db, db_table_name=db_table_name)

            # Create visualizations
            self.logger.info("Creating performance visualizations")
            self._create_visualizations(val_predictions)

            return best_model, X_val, y_val, X

        except Exception as e:
            self.logger.exception(f"Error in model training: {str(e)}")
            raise



    def _evaluate_model(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> None:
        """
            Evaluates the performance of a trained model on the test dataset and saves the evaluation metrics to a file.

            Args:
                model (Any): The trained model to evaluate.
                X_test (pd.DataFrame): The test features.
                y_test (pd.Series): The test target labels.

            Returns:
                None
        """
        y_pred = model.predict(X_test)
        self.logger.info(f"Generated predictions for [{len(y_pred)}] test samples")
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        self.logger.info("Calculated prediction probabilities")

        metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'AUC-ROC': roc_auc_score(y_test, y_pred_proba),
            'F1 Score': f1_score(y_test, y_pred)
        }
        self.logger.info(f"Calculated performance metrics - Accuracy: {metrics['Accuracy']:.4f}, AUC-ROC: {metrics['AUC-ROC']:.4f}, F1 Score: {metrics['F1 Score']:.4f}")

        # Save metrics
        self.logger.info("Writing evaluation metrics to file")
        with open(self.output_directory / 'model_metrics.txt', 'w') as f:
            for metric, value in metrics.items():
                f.write(f'{metric}: {value:.4f}\n')
            f.write('\nClassification Report:\n')
            f.write(classification_report(y_test, y_pred))

        self.logger.info(f"Successfully saved model evaluation metrics to {self.output_directory / 'model_metrics.txt'}")

    def _generate_predictions(self, model: Any, X_val: pd.DataFrame, y_val: pd.Series, original_mrn: pd.Series, save_predictions_db: bool = True, db_table_name: str = "ckd_predictions") -> pd.DataFrame:
        """
        Generates predictions on the validation set and saves the results to CSV and optionally to DB.
        """
        y_val_pred = model.predict(X_val)
        try:
            y_val_proba = model.predict_proba(X_val)[:, 1]
        except Exception:
            if hasattr(model, "decision_function"):
                scores = model.decision_function(X_val)
                y_val_proba = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
            else:
                y_val_proba = np.zeros(len(y_val_pred))

        # Create predictions dataframe
        predictions_df = pd.DataFrame({
            'MRN': original_mrn.iloc[X_val.index].astype(str).values,  # Map MRN using validation indices
            'CKD': y_val,
            'Predicted': y_val_pred,
            'Probability': y_val_proba
        })

        predictions_df['Risk_Level'] = pd.cut(
            predictions_df['Probability'],
            bins=[-float('inf'), 0.2, 0.4, float('inf')],
            labels=['Low Risk', 'Medium Risk', 'High Risk']
        )

        # Save predictions CSV
        predictions_df.to_csv(self.output_directory / 'predictions.csv', index=False)
        self.logger.info(f"Saved validation predictions to {self.output_directory / 'predictions.csv'}")

        # Save to DB if requested
        if save_predictions_db:
            db_df = predictions_df[['MRN', 'Predicted', 'Probability', 'Risk_Level']].copy()
            # If you want CKD label too, include it in DB
            db_df['CKD'] = predictions_df['CKD'].astype(int) if 'CKD' in predictions_df.columns else None
            # Cast MRN to string to avoid issues with integer PKs in some DBs
            db_df['MRN'] = db_df['MRN'].astype(str)
            self.save_predictions_to_db(db_df, table_name=db_table_name)

        return predictions_df


    def _create_visualizations(self, predictions: pd.DataFrame) -> None:
        """
            Creates various visualizations based on the provided predictions dataframe, including:
            - Confusion matrix
            - Precision-recall curve
            - Risk level distribution

            The visualizations are saved to the output directory specified by the `self.output_directory` attribute.
        """
        # Confusion Matrix
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(predictions['CKD'], predictions['Predicted'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.savefig(self.output_directory / 'confusion_matrix.png')
        plt.close()

        # Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(predictions['CKD'], predictions['Probability'])
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.savefig(self.output_directory / 'precision_recall_curve.png')
        plt.close()

        # Risk Distribution
        plt.figure(figsize=(10, 6))
        predictions['Risk_Level'].value_counts().plot(kind='bar')
        plt.title('Distribution of Risk Levels')
        plt.savefig(self.output_directory / 'risk_distribution.png')
        plt.close()

        self.logger.info("Saved all visualizations")
