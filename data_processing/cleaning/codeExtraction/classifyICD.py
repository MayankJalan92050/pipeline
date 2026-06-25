# First Party Imports
import os
import sys
import logging

# Third Party Imports
import pandas as pd

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
from logs.setup_logs import setup_logging

setup_logging()

logger = logging.getLogger("MedicalCodes")
logger.debug("Logging setup complete!")

def get_icd_categories():
    """
    Reads and processes ICD categories from an Excel file.
    Returns a dictionary mapping ICD-10-CM codes to their category descriptions.
    """
    logging.info("Starting to read ICD categories from Excel file")
    
    try:
        # Read Excel file, skipping the first row which typically contains headers
        categories_df = pd.read_excel(r'data_processing/cleaning/dependencies/allICDCodes.xlsx', sheet_name='DX_to_CCSR_Mapping',skiprows=1)
        logger.debug(f"Read {len(categories_df)} rows from Excel file")
    except FileNotFoundError:
        # Log error and raise exception if the input file is not found
        logger.error(r"ICD categories Excel file not found at 'data_processing/cleaning/dependencies/allICDCodes.xlsx'")
        raise FileNotFoundError("ICD categories Excel file not found")
    
    # Extract only the relevant columns for processing
    categories_df = categories_df[['ICD-10-CM Code', 'CCSR Category Description']]
    logger.debug("Filtered columns to ICD-10-CM Code and CCSR Category Description")
    
    # Group by ICD code and concatenate descriptions with |    
    categories_df = categories_df.groupby('ICD-10-CM Code')['CCSR Category Description'].agg('|'.join).reset_index()
    logger.debug("Grouped categories by ICD code")
    
    # Create a dictionary for faster lookup of categories by ICD code
    result_dict = dict(zip(categories_df['ICD-10-CM Code'], categories_df['CCSR Category Description']))
    logger.info(f"Created dictionary with {len(result_dict)} ICD categories")
    return result_dict

def categorize_icd(code, categories):
    """
    Categorizes a given ICD code using the provided categories dictionary.
    Returns the category description or 'Unknown Category' if not found.
    
    Args:
        code: The ICD code to categorize
        categories: Dictionary mapping ICD codes to their categories
    """
    logger.debug(f"Attempting to categorize ICD code: {code}")

    try:
        # Standardize input by converting to string and removing whitespace
        code = str(code).strip()

        # Check if the code exists in our categories dictionary
        if code in categories:
            logger.debug(f"Found category for code {code}")
            return categories[code]
        
        # If code not found, log a warning and return default category
        logger.warning(f"No category found for code {code}")
        return 'Unknown Category'
    
    except (ValueError, TypeError) as e:
        # Handle any conversion errors that might occur
        logging.error(f"Error processing code {code}: {str(e)}")
        # Attempt to match the raw code as a fallback
        if code in categories:
            return categories[code]
        return 'Unknown Category'

#     logging.info("Starting ICD code categorization process")
#     # Get the new categories dictionary from ALL_CPT_Codes file
#     icd_categories = get_icd_categories()
#     # Read input file
#     input_file = 'Input/CPT_ICD_Codes.xlsx'
#     sheet_name = 'Diagnossis_Codes'
#     column_name = 'Diagnosis_codes'

#     logging.info(f"Reading input file: {input_file}")
#     # Load input Excel file
#     df = pd.read_excel(input_file, sheet_name=sheet_name)

#     if column_name not in df.columns:
#         logging.error(f"Column '{column_name}' not found in the sheet '{sheet_name}'.")
#         raise KeyError(f"Column '{column_name}' not found in the sheet '{sheet_name}'.")

#     # Ensure CPT codes are strings
#     df[column_name] = df[column_name].astype(str).str.strip()
#     df['ICD'] = df[column_name].str.replace('.','')
#     logging.debug("Preprocessed ICD codes")

#     # Classify CPT codes using new categories
#     logging.info("Starting ICD code classification")
#     df['Category'] = df['ICD'].apply(lambda x: categorize_icd(x, icd_categories))
#     df.drop(columns=['ICD'], inplace=True)
    
#     # Save results
#     output_file = 'Output/ICD_Categorized.xlsx'
#     df.to_excel(output_file, index=False)
#     logging.info(f"Categorized ICD codes saved to '{output_file}'.")

# except FileNotFoundError:
#     logging.error(f"Required input files not found. Please check the file paths.")
# except KeyError as e:
#     logging.error(str(e))
# except Exception as e:
#     logging.error(f"An unexpected error occurred: {str(e)}")
