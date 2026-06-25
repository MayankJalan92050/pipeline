# First Party Imports
import os
import sys
import logging

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from data_processing.cleaning.codeExtraction.getNDCodes import extract_entities, get_ndc_code
from data_processing.cleaning.codeExtraction.classifyICD import get_icd_categories
from data_processing.cleaning.codeExtraction.classifyCPT import get_cpt_categories, categorize_cpt
from logs.setup_logs import setup_logging

setup_logging()

logger = logging.getLogger("MedicalCodes")
logger.debug("Logging setup complete!")

class NDC():
    
    def getCode(drug_text: str) -> dict:
        """
        Get drug details including NDC code for a given drug text
        
        Args:
            drug_text (str): Drug text in format "drug_name strength dosage_form" 
                            or "drug_name (brand_name) strength dosage_form"
        
        Returns:
            dict: Dictionary containing drug details with keys:
                - ndc_code: NDC code(s) for the drug
                - drug_name: Generic name of the drug
                - brand_name: Brand name if available
                - strength: Dosage strength
                - dosage_form: Form of medication
                - manufacturer: Manufacturer name
                - debug_url: API URL used for verification
        """
        logger.info(f"Processing drug text: {drug_text}")
        
        # Extract drug components
        entities = extract_entities(drug_text)
        
        if not entities:
            logger.error("Failed to parse drug text")
            return {"error": "Could not parse drug text"}
            
        # Get NDC code and details
        logger.debug(f"Extracted entities: {entities}")
        ndc_results, debug_url = get_ndc_code(
            drug_name=entities['Drug Name'],
            strength=entities['Dosage Strength'],
            dosage_form=entities['Dosage Form'],
            brand_name=entities['Brand Name']
        )
        
        if ndc_results:
            result = ndc_results[0]
            logger.info(f"Found NDC code: [{result['NDC Code']}]")
            return {
                "ndc_code": result['NDC Code'],
                "drug_name": result['Drug'],
                "brand_name": result['Brand Name'],
                "strength": result['Strength'],
                "dosage_form": result['Dosage Form'],
                "manufacturer": result['Manufacturer'],
                "debug_url": debug_url
            }
        
        logger.warning("No NDC code found for the given drug")
        return {"error": "No NDC code found for the given drug"}

class ICD():

    def getCategory(icd_code: str) -> str:
        """
        Get the category description for a given ICD-10 code
        
        Args:
            icd_code (str): ICD-10 code to lookup
            
        Returns:
            str: Category description(s) for the ICD code
        """
        logger.info(f"Looking up category for ICD code: {icd_code}")
        
        # Get the categories mapping
        categories = get_icd_categories()
        
        # Clean the input code
        code = str(icd_code).strip().replace('.', '')
        logger.debug(f"Cleaned ICD code: {code}")
        
        # Return the category if found, otherwise return Unknown
        category = categories.get(code, 'Unknown Category')
        if category == 'Unknown Category':
            logger.warning(f"No category found for ICD code: {icd_code}")
        else:
            logger.info(f"Found category: {category}")
        return category

class CPT():
    
    def getCategory(cpt_code: str) -> str:
        """
        Get the category description for a given CPT code
        
        Args:
            cpt_code (str): CPT code to lookup
            
        Returns:
            str: Category description for the CPT code
        """
        logger.info(f"Looking up category for CPT code: {cpt_code}")
        
        # Get the categories mapping
        categories = get_cpt_categories()
        logger.debug(f"Loaded {len(categories)} CPT categories")
        
        # Get category using the existing categorize_cpt function
        category = categorize_cpt(cpt_code, categories)
        
        if category == 'Unknown Category':
            logger.warning(f"No category found for CPT code: {cpt_code}")
        else:
            logger.info(f"Found category: {category}")
            
        return category

if __name__ == "__main__":

    # Example usage for NDC code
    drug_info = "clopidogreL (PLAVIX) 75 mg tablet"
    result = NDC.getCode(drug_info)
    logger.info(result)

    # # Example usage for ICD code
    # icd_code = "I10"
    # category = ICD.getCategory(icd_code)
    # logger.info(f"ICD Code: {icd_code}")
    # logger.info(f"Category: {category}")
    
    # # Example CPT usage
    # cpt_code = "61105"
    # cpt_category = CPT.getCategory(cpt_code)
    # logger.info(f"CPT Code: {cpt_code}")
    # logger.info(f"Category: {cpt_category}")

