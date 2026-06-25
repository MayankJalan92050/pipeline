# First Party Imports
import os
import sys
import logging
from pathlib import Path
from typing import Tuple, Dict, Any
import warnings
warnings.filterwarnings('ignore', category=UserWarning, message='.*Parameters: { "use_label_encoder" }.*')

# Third Party Imports
import pandas as pd
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from deliverables.disease_prediction.scripts.model_data_preparation import ModelDataPreparation
from deliverables.disease_prediction.scripts.model_trainer import ModelTrainer
from deliverables.disease_prediction.scripts.model_analysis import ShapAnalyzer
from logs.setup_logs import setup_logging

setup_logging()
logger = logging.getLogger("DiseasePrediction")
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIRECTORY = "deliverables/disease_prediction/model"


def _resolve_repo_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else REPO_ROOT / path

class DiseasePredictionPipeline:
    """
    Pipeline for disease prediction model training and analysis.
    
    This pipeline handles:
    1. Data preprocessing and feature selection
    2. Model training and evaluation or loading pretrained model
    3. SHAP analysis for feature importance
    
    Attributes:
        output_directory (str): Directory path for saving model outputs
        debug (bool): Enable debug mode for additional logging and outputs
        min_nonzero_count (int): Minimum number of non-zero values required to keep a feature
        categorical_columns (List[str]): List of categorical columns to encode
        rename_mapping (Dict[str,str]): Mapping of original column names to new names
        model_params (Dict): XGBoost model parameters
        drop_columns (List[str]): Columns to drop during preprocessing
        pretrained_model_path (str): Path to load pretrained XGBoost model
    """
    
    def __init__(
        self, 
        output_directory: str = "deliverables/disease_prediction/output", 
        debug: bool = False,
        min_nonzero_count: int = 20,
        model_params: Dict = None,
        pretrained_model_path: str = None,
        save_predictions_db: bool = True,
        db_table_name: str = "ckd_predictions",
        db_write_mode: str = "replace"
    ):
        self.output_directory = str(_resolve_repo_path(output_directory))
        self.debug = debug
        self.min_nonzero_count = min_nonzero_count
        self.pretrained_model_path = pretrained_model_path
        self.use_pretrained = True if pretrained_model_path else False
        self.save_predictions_db = save_predictions_db
        self.db_table_name = db_table_name
        self.db_write_mode = db_write_mode
        self.categorical_columns = ['Smoking', 'Alcohol', 'DOD', 'Race', 'Gender', 'Location_categorey', 'Ethnicity']
        self.rename_mapping = {
                'smoking': 'Smoking',
                'alcohol': 'Alcohol',
                'death_date': 'DOD',
                'race_source_value': 'Race',
                'ethnicity_source_value': 'Ethnicity',
                'location_categorey': 'Location_categorey',
                'gender_source_value': 'Gender',
                'person_id': 'MRN',
                'Alcohol_Active Drinker': 'Alcohol_Active',
                'Alocohol_Former Drinker': 'Alcohol_Former'
            }
        self.drop_columns = ['birth_datetime']
        self.model_params = model_params or {
            'eval_metric': 'logloss',
            'random_state': 42
        }
        
    def preprocess_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocesses features by removing columns with low information value.
        
        Args:
            df (pd.DataFrame): Input dataframe with features
            
        Returns:
            pd.DataFrame: Processed dataframe with filtered features
        """
        logger.info("Starting feature preprocessing")
        try:
            
            # Drop birth_datetime column
            df = df.drop(columns=['birth_datetime'], errors='ignore')
            
            # Column renaming mapping
            df = df.rename(columns=self.rename_mapping)
            
            # # Label encoding for categorical columns
            # categorical_columns = self.categorical_columns
            # encoders = {}
            # encoding_mappings = []
            
            # for col in categorical_columns:
            #     if col in df.columns:
            #         encoder = LabelEncoder()
            #         df[col] = encoder.fit_transform(df[col].astype(str))
            #         encoders[col] = encoder
                    
            #         # Store mappings if in debug mode
            #         if hasattr(self, 'debug') and self.debug:
            #             for original_value, encoded_value in zip(encoder.classes_, encoder.transform(encoder.classes_)):
            #                 encoding_mappings.append({
            #                     'feature_name': col,
            #                     'feature_value': original_value,
            #                     'value_label': encoded_value
            #                 })
            
            # # Save mappings to CSV if in debug mode
            # if hasattr(self, 'debug') and self.debug and encoding_mappings:
            #     mapping_df = pd.DataFrame(encoding_mappings)
            #     mapping_df.to_csv(os.path.join(self.output_directory, 'label_encoding_mappings.csv'), index=False)
            #     logger.info("Label encoding mappings saved to CSV")
            
            # Clean column names to be XGBoost compatible
            df.columns = [str(col).replace('[', '').replace(']', '').replace('<', '_lt_') for col in df.columns]
            
            columns = df.columns
            sum_columns = {}
            
            if self.pretrained_model_path is None:
                # Calculate non-zero counts for each column
                logger.debug("Calculating non-zero counts for features")
                for column in columns:
                    # Check column data type
                    if pd.api.types.is_numeric_dtype(df[column]):
                        if df[column].nunique() == 2:
                            sum_columns[column] = df[column].sum()
                        else:
                            sum_columns[column] = (df[column] != 0).sum()
                    else:
                        # For non-numeric columns, count non-empty values
                        sum_columns[column] = df[column].notna().sum()
                
                # Create summary DataFrame
                columns_df = pd.DataFrame(sum_columns.items(), columns=['Column', 'NonZeroCount'])
                
                # Filter low-information columns
                less_than_20 = columns_df[columns_df["NonZeroCount"] < 20]
                logger.info(f"Identified {len(less_than_20)} columns with fewer than 20 non-zero values")
                
                # Drop low-information columns
                df = df.drop(columns=less_than_20["Column"])
                logger.info(f"Remaining features after preprocessing: [{len(df.columns)}]")
            
            return df
            
        except Exception as e:
            logger.error(f"Error in feature preprocessing: {str(e)}")
            raise
    
    def run_pipeline(self) -> Dict[str, Any]:
        """
        Executes the complete disease prediction pipeline.
        
        Returns:
            Dict containing model results and analysis
        """
        try:
            logger.info("Starting disease prediction pipeline")
            
            # Get data from preparation class (placeholder)
            data_preparation = ModelDataPreparation(
                debug = self.debug,
                use_pretrained = self.use_pretrained,
                # categorical_columns = self.categorical_columns
            )
            df = data_preparation.prepare_model_features()
            logger.info(f"Features Before preprocessing: {list(df.columns)}")
            
            # Preprocess features
            df = self.preprocess_features(df)

            # logger.info(f"Features after preprocessing: {list(df.columns)}")
            
            trainer = ModelTrainer(
                output_directory=self.output_directory,
                db_write_mode=self.db_write_mode,
            )
            
            if self.pretrained_model_path:
                logger.info(f"Checking pretrained artifacts in {self.pretrained_model_path}")
                model_dir = _resolve_repo_path(self.pretrained_model_path)
                # print(model_dir)
                joblib_files = list(model_dir.glob("*.joblib"))
                
                if joblib_files:
                    logger.info("Found existing joblib artifacts")
                    trained_model = XGBClassifier()
                    # trained_model.load_model(self.pretrained_model_path)
                    best_model, X_val, y_val, X = trainer.train_and_evaluate(
                        model=trained_model,
                        df=df,
                        use_pretrained=True,
                        pretrained_model_path=joblib_files[0],
                        save_predictions_db=self.save_predictions_db,
                        db_table_name=self.db_table_name,
                    )
                else:
                    logger.info("No joblib artifacts found, training from scratch")
                    logger.info("Initializing new model training")
                    trained_model, X_val, y_val, X = trainer.train_and_evaluate(
                        model=XGBClassifier(**self.model_params),
                        df=df,
                        use_pretrained=False,
                        save_predictions_db=self.save_predictions_db,
                        db_table_name=self.db_table_name,
                    )
            else:
                logger.info("Initializing new model training")
                trained_model, X_val, y_val, X = trainer.train_and_evaluate(
                    model=XGBClassifier(**self.model_params),
                    df=df,
                    use_pretrained=False,
                    save_predictions_db=self.save_predictions_db,
                    db_table_name=self.db_table_name,
                )
                logger.info("Model training completed successfully")

            if self.pretrained_model_path is None:
                # Run SHAP analysis
                logger.info("Starting SHAP analysis")
                analyzer = ShapAnalyzer()
                top_features_info, top_shap_features = analyzer.analyze_ckd_patient(
                    trained_model,
                    X_val,
                    y_val,
                    top_n=150
                )
                logger.info("SHAP analysis completed successfully")
            
                return {
                    "model": trained_model,
                    "validation_data": (X_val, y_val),
                    "feature_importance": top_features_info,
                    "top_shap_features": top_shap_features
                }
            
            return {
                    "model": trained_model,
                    "validation_data": (X_val, y_val)
            }
            
        except Exception as e:
            logger.error(f"Pipeline execution failed: {str(e)}")
            raise


def run_disease_prediction_pipeline(
    debug: bool = False,
    mode: str = "use_saved_model",
    model_directory: str | None = None,
) -> Dict[str, Any]:
    """
    Execute the disease prediction pipeline using either saved artifacts or
    a fresh training run.

    Args:
        debug (bool): Enable debug outputs.
        mode (str): `use_saved_model` to load any existing joblib artifacts from
            the model directory and fall back to training if none exist, or
            `retrain` to ignore saved artifacts and train from scratch.
        model_directory (str | None): Optional override for the model artifact
            directory. Defaults to the repo-relative disease prediction model folder.
    """
    if mode not in {"use_saved_model", "retrain"}:
        raise ValueError("mode must be one of 'use_saved_model' or 'retrain'")

    pretrained_model_path = None
    if mode == "use_saved_model":
        pretrained_model_path = model_directory or DEFAULT_MODEL_DIRECTORY

    logger.info("Starting disease prediction pipeline in mode [%s]", mode)
    pipeline = DiseasePredictionPipeline(
        debug=debug,
        pretrained_model_path=pretrained_model_path,
    )
    return pipeline.run_pipeline()
