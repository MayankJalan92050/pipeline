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

def get_cpt_categories():
    """
    Read and process CPT categories from Excel file
    Returns dictionary mapping CPT codes to categories
    
    The function:
    1. Reads an Excel file containing CPT codes and their categories
    2. Validates required columns exist
    3. Creates a mapping dictionary from CPT codes to their categories
    """
    try:
        # Attempt to read the Excel file containing CPT categories
        logger.info("Loading CPT categories from Excel file")
        categories_df = pd.read_excel('data_processing/cleaning/dependencies/allCPTCodes.xlsx', sheet_name='Sheet1')
        
        # Verify that required columns exist in the Excel file
        if 'Category' not in categories_df.columns or 'CPT Codes' not in categories_df.columns:
            logger.error("Required columns 'Category' and 'CPT Codes' not found in Excel file")
            raise KeyError("Missing required columns in CPT categories file")
            
        # Extract only needed columns and create a dictionary mapping
        categories_df = categories_df[['Category', 'CPT Codes']]
        categories_dict = dict(zip(categories_df['CPT Codes'], categories_df['Category']))
        logger.info(f"Successfully loaded {len(categories_dict)} CPT categories")
        return categories_dict
        
    except FileNotFoundError:
        logger.error("CPT categories file not found at data_processing/cleaning/dependencies/allCPTCodes.xlsx")
        raise
    except Exception as e:
        logger.error(f"Error loading CPT categories: {str(e)}")
        raise

def categorize_cpt(code, categories):
    """
    Categorize a CPT code using exact matching from the ALL_CPT_Codes file.
    Attempts integer conversion for better matching.
    
    The function tries multiple approaches to match a CPT code:
    1. Converts the code to an integer for numeric matching
    2. Uses string matching if integer conversion fails
    3. Returns 'Unknown Category' if no match is found
    
    Args:
        code: The CPT code to categorize (can be string or numeric)
        categories: Dictionary mapping CPT codes to their categories
    """
    logger.debug(f"Attempting to categorize CPT code: {code}")
    
    try:
        # Clean the input code and attempt integer conversion
        code = str(code).strip()
        code_int = int(code)
        
        # Try matching using integer value first
        if code_int in categories:
            logger.debug(f"Found category match using integer value for code {code}")
            return categories[code_int]
            
        # Try matching using string value if integer match fails
        if code in categories:
            logger.debug(f"Found category match using string value for code {code}")
            return categories[code]
            
        # No match found in either attempt
        logger.warning(f"No category found for CPT code: {code}")
        return 'Unknown Category'
        
    except (ValueError, TypeError):
        # Handle non-numeric codes or conversion errors
        if code in categories:
            logger.debug(f"Found category match for non-numeric code {code}")
            return categories[code]
            
        logger.warning(f"No category found for non-numeric CPT code: {code}")
        return 'Unknown Category'

# def compare_cpt_sets(file1_path, file2_path, sheet1_name, sheet2_name, col1_name, col2_name):
#     """
#     Compare two sets of CPT codes and find their intersection
#     """
#     # Read both Excel files
#     df1 = pd.read_excel(file1_path, sheet_name=sheet1_name)
#     df2 = pd.read_excel(file2_path, sheet_name=sheet2_name)
    
#     # Convert CPT codes to strings and create sets
#     set1 = set(df1[col1_name].astype(str).str.strip())
#     set2 = set(df2[col2_name].astype(str).str.strip())
    
#     # Find intersection
#     common_cpts = set1.intersection(set2)
    
#     # Print results
#     print(f"\nSet 1 total CPT codes: {len(set1)}")
#     print(f"Set 2 total CPT codes: {len(set2)}")
#     print(f"Common CPT codes: {len(common_cpts)}")
#     print("\nIntersection of CPT codes:")
#     print(sorted(common_cpts))
    
#     return common_cpts


# Example usage
# common_codes = compare_cpt_sets(
#     'Input/CPT_ICD_Codes.xlsx',
#     'Input/allCPTCodes.xlsx',
#     'Procedure_codes',
#     'Sheet1',
#     'CPT codes',
#     'CPT Codes'
# )


# Main execution
# try:
#     # Get the new categories dictionary from ALL_CPT_Codes file
#     cpt_categories = get_cpt_categories()
#     # print(cpt_categories)
#     # Read input file
#     input_file = 'Input/CPT_ICD_Codes.xlsx'
#     sheet_name = 'Procedure_codes'
#     column_name = 'CPT codes'

#     # Load input Excel file
#     df = pd.read_excel(input_file, sheet_name=sheet_name)

#     if column_name not in df.columns:
#         raise KeyError(f"Column '{column_name}' not found in the sheet '{sheet_name}'.")

#     # Ensure CPT codes are strings
#     df[column_name] = df[column_name].astype(str).str.strip()

#     # Classify CPT codes using new categories
#     df['Category'] = df[column_name].apply(lambda x: categorize_cpt(x, cpt_categories))

#     # Save results
#     output_file = 'Output/CPT_Categorized.xlsx'
#     df.to_excel(output_file, index=False)
#     print(f"Categorized CPT codes saved to '{output_file}'.")

# except FileNotFoundError:
#     print(f"Required input files not found. Please check the file paths.")
# except KeyError as e:
#     print(e)
# except Exception as e:
#     print(f"An error occurred: {e}")
