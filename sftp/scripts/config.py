from dataclasses import dataclass
from typing import List
from dotenv import load_dotenv
import yaml
from pathlib import Path
import os

load_dotenv()

@dataclass
class SFTPConfig:
    host: str
    port: int
    username: str
    password: str
    remote_directory: str

@dataclass
class FileConfig:
    allowed_extensions: List[str]
    output_directory: str

@dataclass
class Config:
    sftp: SFTPConfig
    file_processing: FileConfig

    @staticmethod
    def resolve_env_vars(config_dict: dict) -> dict:
        """Resolve environment variables in config values"""
        for section in config_dict:
            if isinstance(config_dict[section], dict):
                for key, value in config_dict[section].items():
                    if isinstance(value, str) and value.startswith('${') and value.endswith('}'):
                        env_var = value[2:-1]
                        config_dict[section][key] = os.environ.get(env_var)
        return config_dict
    
    @classmethod
    def from_yaml(cls, config_path: str) -> 'Config':
        with open(config_path, 'r') as file:
            config_dict = yaml.safe_load(file)
        
        # Resolve environment variables before creating config objects
        config_dict = cls.resolve_env_vars(config_dict)

        sftp = SFTPConfig(**config_dict['sftp'])
        file_processing = FileConfig(**config_dict['file_processing'])
        return cls(sftp=sftp, file_processing=file_processing)
