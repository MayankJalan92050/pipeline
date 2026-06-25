# First-party imports
import sys
import os
import re
import logging
import threading
import time
from threading import current_thread
from concurrent.futures import ThreadPoolExecutor, as_completed

# Third-party imports
import pandas as pd
import requests

# Local Imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
from logs.setup_logs import setup_logging

setup_logging()

logger = logging.getLogger("MedicalCodes")
logger.debug("Logging setup complete!")

class ApiKeyBank:
    """
        This class manages a bank of API keys, providing a thread-safe way to retrieve an available key for making API requests. It maintains a dictionary of API keys, each with a request counter and last reset time. The `get_available_key()` method returns the next available key, cycling through the keys and resetting the request counter if a second has passed since the last reset.
    """        
    def __init__(self):
        self.api_keys = {
            "06Y1QFPqHDpy15WTBnuREDvM7KudkiEslHU2FLLY": {"requests": 0, "last_reset": time.time(), "limit": 4},
            "75MpPhHhozI71IS9HHlNp1EBrnhq7FHtuR8Jxc9e": {"requests": 0, "last_reset": time.time(), "limit": 4},
            "2otGcdrwtc5989EpZle16sSCO8x3IQNKKp9Hwzfa": {"requests": 0, "last_reset": time.time(), "limit": 4}
        }
        self.current_key_index = 0
        self.keys_list = list(self.api_keys.keys())
        self.lock = threading.Lock()

    def get_available_key(self):
        """
            Retrieves the next available API key from the key bank, cycling through the available keys and resetting the request counter if a second has passed since the last reset. This method is thread-safe and ensures that the API keys are used within their respective rate limits.
        """                
        with self.lock:
            current_time = time.time()
            attempts = 0
            max_attempts = len(self.api_keys)
            
            while attempts < max_attempts:
                key = self.keys_list[self.current_key_index]
                info = self.api_keys[key]
                
                # Reset counter if 1 second has passed
                if current_time - info["last_reset"] >= 1:
                    info["requests"] = 0
                    info["last_reset"] = current_time
                
                # Use key if under limit
                if info["requests"] < info["limit"]:
                    info["requests"] += 1
                    # Move to next key for next request
                    self.current_key_index = (self.current_key_index + 1) % len(self.keys_list)
                    return key
                
                # Try next key
                self.current_key_index = (self.current_key_index + 1) % len(self.keys_list)
                attempts += 1
            
            # If all keys are at limit, wait and use next available key
            time.sleep(1)
            key = self.keys_list[self.current_key_index]
            self.api_keys[key]["requests"] = 1
            self.api_keys[key]["last_reset"] = time.time()
            self.current_key_index = (self.current_key_index + 1) % len(self.keys_list)
            return key

api_key_bank = ApiKeyBank()

def get_ndc_code(drug_name, strength, dosage_form, brand_name=None):
    """
        Retrieves the National Drug Code (NDC) for a given drug based on the provided drug name, strength, dosage form, and brand name (if available). This function uses the FDA's API to search for the NDC code and returns a list of matching results, along with a debug URL for the API request.
    
        The function tries different search strategies in order of preference, starting with the most specific search using the provided parameters, and falling back to less specific searches if no results are found. It also handles cases where the brand name is not provided, or where the first word of the drug name is used as the brand name.
        
        The function returns a list of dictionaries, where each dictionary represents a matching drug result, with keys for the NDC Code, Drug Name, Brand Name, Strength, Dosage Form, and Manufacturer. If multiple matching results are found, the NDC Codes are combined with a '|' separator.
    """  
    # Get an available API key from the key bank
    api_key = api_key_bank.get_available_key()
    base_url = f"https://api.fda.gov/drug/ndc.json?api_key={api_key}&"
    logger.info(f"Searching NDC code for: {drug_name} {strength} {dosage_form} {brand_name}")
    
    # Replace forward slashes with hyphens in drug and brand names
    drug_name = drug_name.replace('/','-') if drug_name else None
    brand_name = brand_name.replace('/','-') if brand_name else None
    
    # If no brand name is provided, try using the drug name as brand name
    if brand_name is None:
        logger.warning(f"Attempting search with drug name '{drug_name}' as brand name")
        results, debug_url = get_ndc_code(
            drug_name=None,  # Empty generic name
            strength=strength,
            dosage_form=dosage_form,
            brand_name=drug_name  # Use drug_name as brand_name
        )
        if results:
            return results, debug_url
        else:
            logger.warning(f"Search with drug name ['{drug_name}'] as brand name failed, trying without brand name")
        
            
    def build_query(include_brand=True, exact_brand=False, simplified_generic=False):
        """
            Builds an FDA API query string based on the provided parameters. The function handles different formats for the drug name, processes the strength parameter with unit handling, standardizes common dosage form abbreviations, and adds the brand name to the query if specified.
            
            The function returns the final query string that can be used to make an API request to the FDA to retrieve NDC codes.
        """      

        # Builds FDA API query string based on provided parameters
        logger.debug(f"Building query with params - include_brand: {include_brand}, exact_brand: {exact_brand}")
        search_params = []
        
        if drug_name:
            # Handle drug name processing with different formats
            if simplified_generic:
                # Use simplified format without quotes for generic name
                drug_query = f"({'+'.join(drug_name.lower().replace('-', ' ').split())})"
                search_params.append(f"generic_name:{drug_query}")
            else:
                # Handle hyphenated drug names
                if '-' in drug_name:
                    drug_components = drug_name.split('-')
                    processed_components = [
                        f'"{"+".join(comp.strip().split())}"' if ' ' in comp else comp.strip()
                        for comp in drug_components
                    ]
                    drug_query = f"({'+AND+'.join(processed_components)})"
                    search_params.append(f"generic_name:{drug_query}")
                else:
                    # Handle simple drug names
                    drug_query = f'{drug_name.lower().replace(" ", "+")}' if ' ' in drug_name else drug_name.lower()
                    search_params.append(f"generic_name:{drug_query}")
                
        # Process strength parameter with unit handling
        if strength:
            STRENGTH_UNITS = ['mg/ml', 'mcg/ml', 'mg', 'mcg', 'ml', 'g', 'iu', 'units', 'unit', 'µg', 'mmol']

            def clean_strength(strength):
                # Extract first number if format is "X mg/Y mL"
                if '/' in strength:
                    strength = strength.split('/')[0]
                strength_lower = strength.lower()
                for unit in STRENGTH_UNITS:
                    strength_lower = strength_lower.replace(unit, '')
                return strength_lower.replace(',', '').strip()

            # Handle range strengths (e.g., 5-10 mg)
            strength_values = [clean_strength(val) for val in strength.split('-')] if '-' in strength else [clean_strength(strength)]
            strength_query = f"({'+AND+'.join(f'{val}*' for val in strength_values)})" if len(strength_values) > 1 else f"{strength_values[0]}*"
            search_params.append(f"active_ingredients.strength:{strength_query}")
        
        # Standardize common dosage form abbreviations
        if dosage_form:
            dosageForm = 'tablet' if dosage_form.lower() == 'tab' else dosage_form
            dosageForm = 'capsule' if dosage_form.lower() == 'cap' else dosageForm
            search_params.append(f"dosage_form:{dosageForm.lower()}")
        
        # Add brand name to query if specified
        if include_brand and brand_name:
            brand_query = (f'brand_name:"{"+".join(brand_name.lower().split())}"' 
                         if ' ' in brand_name.strip() 
                         else f"brand_name.exact:{brand_name.upper()}" if exact_brand 
                         else f"brand_name:{brand_name.lower()}")
            search_params.append(brand_query)
        
        final_query = "+AND+".join(search_params)
        logger.debug(f"Generated query: {final_query}")
        return final_query

    def make_api_request(query):
        """
            Makes an HTTP request to the FDA API using the provided query.
            
            Args:
                query (str): The search query to be used in the API request.
            
            Returns:
                requests.Response or None: The API response object if the request is successful, otherwise None.
        """           
        
        # Make HTTP request to FDA API
        url = f"{base_url}search={query}&limit=5"
        try:
            response = requests.get(url)
            if response.status_code == 404:
                logger.info(f"No results found for query: {url}")
                return None
            response.raise_for_status()
            return response
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {str(e)}")
            return None

    def format_drug_result(drug):
        """
            Formats the drug information from the API response into a standardized dictionary.
            
            Args:
                drug (dict): The drug information from the API response.
            
            Returns:
                dict: A dictionary containing the standardized drug information, including the NDC code, drug name, brand name, strength, dosage form, and manufacturer.
        """
                
        # Format API response into standardized dictionary
        strength_info = (" and ".join(ingredient['strength'] 
                        for ingredient in drug['active_ingredients'])
                        if drug.get('active_ingredients') else 'N/A')
        
        result = {
            "NDC Code": drug['product_ndc'],
            "Drug": drug['generic_name'],
            "Brand Name": drug.get('brand_name', 'N/A'),
            "Strength": strength_info,
            "Dosage Form": drug['dosage_form'],
            "Manufacturer": drug['labeler_name']
        }
        # logger.info("Found drug result:", result)
        return result
    
    def filter_duplicate_drugs(formatted_results):
        """
            Filters a list of formatted drug results to remove duplicate entries and combine NDC codes.
            
            Args:
                formatted_results (list[dict]): A list of dictionaries containing the formatted drug information.
            
            Returns:
                list[dict]: A list of unique drug results, with combined NDC codes if multiple results exist for the same drug.
        """    
        # Remove duplicate drug entries and combine NDC codes
        if not formatted_results:
            return formatted_results
            
        unique_results = [formatted_results[0]]
        
        for result in formatted_results[1:]:
            is_duplicate = False
            for unique in unique_results:
                if (result['Drug'] == unique['Drug'] and
                    result['Brand Name'] == unique['Brand Name'] and
                    result['Strength'] == unique['Strength'] and
                    result['Dosage Form'] == unique['Dosage Form']):
                    is_duplicate = True
                    break
            if not is_duplicate and len(unique_results) < 2:
                unique_results.append(result)
                
        # Combine NDC codes with | separator if multiple results exist
        if len(unique_results) > 1:
            unique_results[0]['NDC Code'] = f"{unique_results[0]['NDC Code']}|{unique_results[1]['NDC Code']}"
            return [unique_results[0]]
        
        return unique_results
    
    def try_search_strategies(search_strategies, brand_name, base_url, strength_mode="with"):
        """
            Tries different search strategies to find NDC codes for a given drug, starting with the brand name and then falling back to other strategies if necessary. Returns the found NDC codes and a debug URL.
            
            Args:
                search_strategies (list): A list of tuples, where each tuple contains a strategy name and a function to build the search query.
                brand_name (str): The brand name of the drug.
                base_url (str): The base URL for the API requests.
                strength_mode (str, optional): Indicates whether to search for the drug with or without the strength. Defaults to "with".
            
            Returns:
                tuple: A tuple containing the list of found NDC codes and the debug URL.
        """
        
        # Try different search strategies to find NDC code
        brand_results = None
        brand_url = None
        
        for strategy_name, query_builder in search_strategies:
            if not brand_name and strategy_name != "without brand name":
                continue
            
            logger.info(f"Trying search [{strategy_name}] [{strength_mode} strength]")
            query = query_builder()
            response = make_api_request(query)
            
            if response and response.status_code == 200:
                data = response.json()
                results = data.get('results', [])
                
                if results:
                    logger.info(f"Found {len(results)} results for {strategy_name}")
                    debug_url = f"{base_url}search={query}&limit=5"
                    
                    # Handle single result case
                    if len(results) == 1:
                        return filter_duplicate_drugs([format_drug_result(results[0])]), debug_url
                    
                    # Skip unreliable results
                    if not drug_name and strategy_name == "without brand name" and len(results) > 1:
                        logger.warning("Results are Not Reliable as drug name is not provided")
                        continue
                    
                    # Handle multiple results with brand name
                    if strategy_name == "with brand name" and len(results) > 1:
                        brand_results = results
                        brand_url = debug_url
                        continue
                    
                    # Handle exact brand name matches
                    elif strategy_name == "with exact brand name":
                        if len(results) == 1:
                            return filter_duplicate_drugs([format_drug_result(drug) for drug in results]), debug_url
                        exact_brand_results = results
                        exact_brand_url = debug_url
                        if 'brand_results' in locals():
                            final_results = brand_results if len(brand_results) < len(exact_brand_results) else exact_brand_results
                            final_url = brand_url if len(brand_results) < len(exact_brand_results) else exact_brand_url
                            return filter_duplicate_drugs([format_drug_result(drug) for drug in final_results]), final_url
                    
                    return filter_duplicate_drugs([format_drug_result(drug) for drug in results]), debug_url
        
        # Return brand results as fallback if they exist
        if brand_results:
            return filter_duplicate_drugs([format_drug_result(drug) for drug in brand_results]), brand_url

        return None, None
    
    
    # Search strategy: Try with brand name first, then exact brand, then without brand
    # Define search strategies in order of preference
    search_strategies = [
        ("with brand name", lambda: build_query(include_brand=True, exact_brand=False)),
        ("with exact brand name", lambda: build_query(include_brand=True, exact_brand=True)),
        ("without brand name", lambda: build_query(include_brand=False)),
        ("simplified format", lambda: build_query(include_brand=True, exact_brand=False, simplified_generic=True))
    ]

    # Try search with strength first
    results, debug_url = try_search_strategies(search_strategies, brand_name, base_url, "with")
    if results:
        return results, debug_url

    # If no results, try with first word of drug name
    if drug_name and ' ' in drug_name:
        logger.info("Retrying search with first word of drug name")
        original_drug_name = drug_name
        drug_name = drug_name.split()[0]
        results, debug_url = try_search_strategies(search_strategies, brand_name, base_url, "with")
        drug_name = original_drug_name  # Restore original drug name
        if results:
            return results, debug_url
    
    # If still no results, try without strength
    original_strength = strength
    strength = None
    results, debug_url = try_search_strategies(search_strategies, brand_name, base_url, "without")
    strength = original_strength

    if results:
        return results, debug_url

    logger.warning("No matching NDC codes found with or without strength")
    return [], None

def extract_entities(drug_info):
    """
        Extracts drug information entities from a given drug text using regular expression patterns.
        
        The function takes a `drug_info` string as input and returns a dictionary containing the extracted entities, such as drug name, brand name, dosage strength, and dosage form. If a pattern does not match, the function will use the first word of the `drug_info` string as the default drug name.
        
        The function logs the extracted entities at the debug level using the `logger.debug()` function.
    """
    # Extract drug information from text using regex patterns
    logger.info(f"Extracting entities from: {drug_info}")
    patterns = {
        "Drug Name": r"^[\w\s\-\+]+(?=\()",
        "Brand Name": r"\(([^0-9\s]{1,}(?:\s+[^0-9\s]{1,})?)\)",
        "Dosage Strength": r"(\d+(?:[.,]\d+)?(?:\s*[-/]\s*\d+(?:[.,]\d+)?)*\s*(?:mg|mcg|mL|IU|units?|g|µg|mmol)(?:[/-]\d+\s*(?:mg|mcg|mL|IU|units?|g|µg|mmol))*)",
        "Dosage Form": r"(tablet|tab|solution|capsule|cap|syrup|injection|suspension|gel|powder|spray|lotion)"
    }

    entities = {}
    for entity_name, pattern in patterns.items():
        match = re.search(pattern, drug_info, re.IGNORECASE)
        if entity_name == "Drug Name" and not match:
            # Default to first word if pattern doesn't match
            first_word = drug_info.split()[0].strip()
            entities[entity_name] = first_word
        else:
            entities[entity_name] = match.group(0 if entity_name != "Brand Name" else 1).strip() if match else None
        logger.debug(f"Extracted {entity_name}: {entities[entity_name]}")

    return entities

def process_single_row(row_data):
    """
        Processes a single row of drug information, extracting relevant entities such as drug name, dosage strength, dosage form, and brand name. Attempts to retrieve the corresponding NDC code using the extracted entities, and returns the index, NDC code, and debug URL if successful, or None values if no NDC code is found.
    """        
    # Process a single row of drug information
    idx, row = row_data
    current_thread().name = f"NDC-Worker-{idx}"
    logger.info(f"Processing row {idx}")
    
    drug_text = row['Text']
    entities = extract_entities(drug_text)
    
    if entities:
        ndc_results, debug_url = get_ndc_code(
            drug_name=entities['Drug Name'],
            strength=entities['Dosage Strength'],
            dosage_form=entities['Dosage Form'],
            brand_name=entities['Brand Name']
        )
        
        if ndc_results:
            return idx, ndc_results[0]['NDC Code'], debug_url
    
    return idx, None, None
def process_ndc_codes_file(max_workers=4):
    logger.info("Starting NDC codes file processing with ThreadPool")
    
    try:
        # Read the CSV file
        df = pd.read_csv('NDC_codes.csv')
    except Exception as e:
        logger.error(f"Error reading the CSV file: {e}")
        return None
    
    # Create new column for debug URL
    df['Debug_URL'] = ''
    
    # Process null NDC Code rows
    null_mask = df['NDC code'].isnull()
    rows_to_process = list(df[null_mask].iterrows())
    
    total_rows = len(rows_to_process)
    logger.info(f"Found {total_rows} rows with missing NDC codes")
    
    # Process rows using ThreadPool
    futures = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for row_data in rows_to_process:
            try:
                futures.append(executor.submit(process_single_row, row_data))
            except Exception as e:
                logger.error(f"Error submitting task for row {row_data[0]}: {e}")
            
        # Process results as they complete
        for future in as_completed(futures):
            try:
                idx, ndc_code, debug_url = future.result()
                if ndc_code:
                    df.loc[idx, 'NDC code'] = ndc_code
                    df.loc[idx, 'Debug_URL'] = debug_url
                    if debug_url is None:
                        logger.warning(f"Row {idx}: NDC code found but debug URL is missing")
            except Exception as e:
                logger.error(f"Error processing row: {e}")
    
    # Save the updated dataframe
    try:
        df.to_csv('NDC_codes_updated.csv', index=False)
        logger.info("Completed processing NDC codes file")
    except Exception as e:
        logger.error(f"Error saving the updated CSV file: {e}")
    
    return df


# Execute the processing with ThreadPool
# processed_df = process_ndc_codes_file(max_workers=6)


# drug_text = "cranberry 400 mg Cap"
# entities = extract_entities(drug_text)
# print(entities)

# if entities:
#     ndc_results, debug_url = get_ndc_code(
#         drug_name=entities['Drug Name'],
#         strength=entities['Dosage Strength'],
#         dosage_form=entities['Dosage Form'],
#         brand_name=entities['Brand Name']
#     )
#     print(ndc_results)
#     print(debug_url)
    # if ndc_results:
    #     return idx, ndc_results[0]['NDC Code'], debug_url

# # Example usage
# drug_info_list = [
#     "adhesive tape (Medipore Soft Cloth Tape) 4 X 10 \"-yard Tape",
#     "calcium carbonate-vitamin D3 (CALCIUM 600 + D,3,) 600-125 mg-unit Tab",
#     "calcium carbonate-vitamin D3 500 mg-10 mcg (400 unit) Tab",
#     "calcium citrate 250 mg calcium Tab",
#     "dexamethasone (DECADRON) injection 4 mg",
#     "canagliflozin (Invokana) 100 mg tablet",
#     "canagliflozin (INVOKANA) 300 mg tablet",
#     "canagliflozin-metformin (Invokamet XR) 50-1,000 mg tablet",
#     "canagliflozin-metformin (INVOKAMET) 150-1,000 mg tablet",
#     "canagliflozin-metformin (Invokamet) 150-500 mg tablet",
#     "candesartan (ATACAND) 32 MG tablet",
#     "dextroamphetamine-amphetamine (ADDERALL) 30 mg tablet",
#     "dorzolamide-timoloL (COSOPT) 22.3-6.8 mg/mL ophthalmic solution",
#     "fluticasone propion-salmeteroL (AirDuo RespiClick) 113-14 mcg/actuation respiclick inhaler",
#     "cholecalciferol (VITAMIN D3) 125 mcg (5,000 unit) capsule",
# ]

# # Extract entities for each example
# for drug_info in drug_info_list:
#     extracted_entities = extract_entities(drug_info)
#     print(extracted_entities)
