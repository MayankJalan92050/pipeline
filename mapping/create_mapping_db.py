# First Party Imports
import sys
import os
import logging
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor, as_completed

# Third Party Imports
import pandas as pd
import sqlalchemy
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from datetime import datetime
from typing import Dict, List, Any, Tuple, Optional

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from db.get_db import load_db_config, get_db_connection_string
from logs.setup_logs import setup_logging

setup_logging()

logger = logging.getLogger("MedicalCodes")
logger.info("Logging setup complete!")

class MappingLoader:
    """
    Handles loading of mapping files (Excel and CSV) into the mapping database.
    Supports multi-threaded file processing and provides detailed logging.
    """
    
    def __init__(self, mapping_engine: Optional[Engine] = None):
        """
        Initialize the MappingLoader with database configuration.
        
        Args:
            mapping_engine: Optional SQLAlchemy engine instance
        """
        self.db_config = load_db_config()
        self.mapping_engine = mapping_engine if mapping_engine else create_engine(
            get_db_connection_string(self.db_config, "mapping")
        )
        self.mapping_dir = os.path.join(os.path.dirname(__file__), 'dependencies')
        logger.info(f"MappingLoader initialized with mapping directory: {self.mapping_dir}")

    def get_mapping_files(self) -> List[Tuple[str, str]]:
        """
        Scans the mapping directory for Excel and CSV files.
        
        Returns:
            List of tuples containing (file_path, file_type)
        """
        mapping_files = []
        for file in os.listdir(self.mapping_dir):
            file_path = os.path.join(self.mapping_dir, file)
            if file.endswith('.xlsx') or file.endswith('.xls'):
                mapping_files.append((file_path, 'excel'))
            elif file.endswith('.csv'):
                mapping_files.append((file_path, 'csv'))
        
        logger.info(f"Found {len(mapping_files)} mapping files to process")
        return mapping_files

    def read_file(self, file_info: Tuple[str, str]) -> Tuple[str, pd.DataFrame]:
        """
        Reads a single mapping file and returns its contents as a DataFrame.
        
        Args:
            file_info: Tuple of (file_path, file_type)
            
        Returns:
            Tuple of (table_name, DataFrame)
        """
        file_path, file_type = file_info
        table_name = os.path.splitext(os.path.basename(file_path))[0].lower()
        
        try:
            if file_type == 'excel':
                
                if table_name.lower() == 'icd10desc':
                    df = pd.read_excel(file_path, sheet_name="DX_to_CCSR_Mapping", skiprows=1)

                else:
                    df = pd.read_excel(file_path)
            else:
                df = pd.read_csv(file_path)
            
            # Standardize column names
            df.columns = df.columns.str.lower().str.replace(' ', '_').str.replace('-', '_')
            
            logger.info(f"Successfully read file: {file_path} with {len(df)} rows")
            return table_name, df
            
        except Exception as e:
            logger.error(f"Error reading file {file_path}: {str(e)}")
            raise

    def load_to_database(self, table_data: Tuple[str, pd.DataFrame]) -> bool:
        """
        Loads a DataFrame into the mapping database.
        
        Args:
            table_data: Tuple of (table_name, DataFrame)
            
        Returns:
            bool: Success status
        """
        table_name, df = table_data
        
        try:
            df.to_sql(
                name=table_name,
                con=self.mapping_engine,
                if_exists='replace',
                index=False,
                chunksize=1000
            )
            logger.info(f"Successfully loaded {len(df)} rows to table: {table_name}")
            return True
            
        except SQLAlchemyError as e:
            logger.error(f"Database error loading table {table_name}: {str(e)}")
            return False

    def create_cluster_mapping(self) -> bool:
        """
        Creates and loads the cluster mapping table with predefined data.
        
        Returns:
            bool: Success status
        """
        cluster_data = {
            'cluster': [4.00, 2.00, 0.00, 1.00, 3.00],
            'cluster_description': [
                'Diabetes with Moderate Comorbidities',
                'Obesity and Orthopedic Conditions',
                'Multimorbidity Patients on Long-term Drug Therapy',
                'Chronic Kidney Disease with High Comorbidity',
                'Hypertension with High Comorbidity'
            ],
            'image_url': [
                'https://i.ibb.co/n7qzwBN/healthy.png',
                'https://i.ibb.co/mX6bss6/gym.png',
                'https://i.ibb.co/p3Hf6sN/syringe.png',
                'https://i.ibb.co/Rh2gbjZ/kidney.png',
                'https://i.ibb.co/m8jN9Gd/hypertension.png'
            ],
            'cluster_description_2': [
                'A cluster characterized by diabetic patients with lower hospital encounter rates but higher arterial studies. Notable for having slightly higher Black population and former drinkers.',
                'The largest cluster, focused on patients with orthopedic issues particularly affecting chest, hip and knee. Shows higher rates of hip-related radiological interventions.',
                'Predominantly White American patients seeking care for muscle weakness and long-term diabetes drug management. Generally follows average diagnostic and procedural patterns.',
                'Primarily elderly patients (80+ years) with kidney diseases requiring end-of-life treatment. Former alcohol drinkers with higher rates of vein and arterial interventions.',
                'Small cluster with high surgical intervention rates (50%) and significant ulcer issues. Characterized by higher alcoholic population and increased rates of abdominal studies and amputations.'
            ]
        }
        
        try:
            df = pd.DataFrame(cluster_data)
            df.to_sql(
                name='cluster_mapping',
                con=self.mapping_engine,
                if_exists='replace',
                index=False
            )
            logger.info("Successfully created cluster_mapping table")
            return True
        except SQLAlchemyError as e:
            logger.error(f"Database error creating cluster_mapping table: {str(e)}")
            return False
    
    def process_all_files(self, max_workers: int = 4) -> Dict[str, bool]:
        """
        Processes all mapping files and loads them into the database using multiple threads.
        
        Args:
            max_workers: Maximum number of concurrent threads
            
        Returns:
            Dict mapping table names to their load status
        """
        results = {}
        mapping_files = self.get_mapping_files()
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # First, read all files
            future_to_file = {
                executor.submit(self.read_file, file_info): file_info
                for file_info in mapping_files
            }
            
            # Process completed file reads and load to database
            for future in as_completed(future_to_file):
                try:
                    table_name, df = future.result()
                    # Load to database
                    success = self.load_to_database((table_name, df))
                    results[table_name] = success
                    
                except Exception as e:
                    file_info = future_to_file[future]
                    logger.error(f"Failed to process {file_info[0]}: {str(e)}")
                    results[os.path.basename(file_info[0])] = False

        logger.info(f"Completed processing {len(results)} mapping files")
        
        logger.info("Creating cluster_mapping table")
        self.create_cluster_mapping()
        results["cluster_mapping"] = True
        
        
        return results

def main():
    loader = MappingLoader()
    results = loader.process_all_files()
    
    # Print results summary
    success_count = sum(1 for status in results.values() if status)
    logger.info(f"Successfully loaded {success_count} out of {len(results)} mapping files")
    
    for table, status in results.items():
        logger.info(f"Table {table}: {'Success' if status else 'Failed'}")

if __name__ == "__main__":
    main()
