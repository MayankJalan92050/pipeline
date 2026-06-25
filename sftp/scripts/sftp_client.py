import pysftp
from pathlib import Path
from typing import List, Dict
import pandas as pd
from io import BytesIO
import logging
from .config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SFTPClient:
    def __init__(self, config: Config):
        self.config = config
        self.cnopts = pysftp.CnOpts()
        self.cnopts.hostkeys = None
        
    def connect(self):
        return pysftp.Connection(
            host=self.config.sftp.host,
            port=int(self.config.sftp.port),
            username=self.config.sftp.username,
            password=self.config.sftp.password,
            cnopts=self.cnopts
        )
    
    def _is_valid_file(self, filename: str) -> bool:
        return any(filename.lower().endswith(ext) 
                  for ext in self.config.file_processing.allowed_extensions)
    
    def fetch_excel_files(self) -> Dict[str, pd.DataFrame]:
        """
            Fetches all valid Excel files from the configured SFTP remote directory, processes them, and returns a dictionary of Pandas DataFrames.
            
            This method establishes an SFTP connection, navigates to the configured remote directory, and retrieves a list of files. It then filters the list to include only valid files (based on the configured allowed extensions), logs information about the files, and processes each valid file using the `_process_file` method. The resulting Pandas DataFrames are stored in a dictionary and returned.
            
            If any errors occur during the SFTP operation, an exception is raised.
        """     
        
        dataframes = {}
        
        try:
            with self.connect() as sftp:
                logger.info("SFTP connection established successfully")
                sftp.cwd(self.config.sftp.remote_directory)
                files = sftp.listdir()
                valid_files = [f for f in files if self._is_valid_file(f)]
                total_files = len(valid_files)
                
                logger.info(f"Found {total_files} valid files in {self.config.sftp.remote_directory}")
                logger.info("Files to process:")
                for file in valid_files:
                    logger.info(f"- {file}")
                
                for idx, file in enumerate(valid_files, 1):
                    dataframes[Path(file).stem] = self._process_file(sftp, file, idx, total_files)
                    
            return dataframes
            
        except Exception as e:
            logger.error(f"SFTP operation failed: {str(e)}")
            raise

    def _process_file(self, sftp, filename: str, current_idx: int, total_files: int) -> pd.DataFrame:
        """
            Processes a single Excel file fetched from the SFTP remote directory.
            
            This method is responsible for reading the contents of the specified Excel file from the SFTP server, and returning a Pandas DataFrame containing the file's data.
            
            Args:
                sftp (pysftp.Connection): The active SFTP connection to use for file operations.
                filename (str): The name of the Excel file to process.
                current_idx (int): The index of the current file being processed.
                total_files (int): The total number of files to be processed.
            
            Returns:
                pd.DataFrame: A Pandas DataFrame containing the data from the processed Excel file.
        """      
        logger.info(f"Processing file [{current_idx}/{total_files}]: {filename}")
        
        with sftp.open(filename, 'rb') as remote_file:
            file_bytes = remote_file.read()
        
        return pd.read_excel(BytesIO(file_bytes))

