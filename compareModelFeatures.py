import os
import joblib
import pandas as pd
from datetime import datetime

# Load the model
model_path = 'deliverables/disease_prediction/model/CKD_prediciton.joblib'
model = joblib.load(model_path)

# Load and preprocess the features CSV
features_path = 'deliverables/disease_prediction/output/merged_features.csv'
df = pd.read_csv(features_path)

# Apply the specified transformations
df = df.drop(columns=['birth_datetime'], errors='ignore')

rename_map = {
    'smoking': 'Smoking',
    'alcohol': 'Alcohol', 
    'death_date': 'DOD',
    'race_source_value': 'Race',
    'gender_source_value': 'Gender',
    'person_id': 'MRN'
}
df = df.rename(columns=rename_map)

# Get model features
model_features = model.feature_names_in_ if hasattr(model, 'feature_names_in_') else []
csv_features = df.columns.tolist()

# Create comparison dataframes
common_features = sorted(set(model_features) & set(csv_features))
missing_features = sorted(set(model_features) - set(csv_features))
extra_features = sorted(set(csv_features) - set(model_features))

# Create comparison report
print("\n=== Column Comparison Report ===\n")

print("1. Features present in both model and CSV:")
for feature in common_features:
    print(f"  ✓ {feature}")

print("\n2. Features expected by model but missing in CSV:")
for feature in missing_features:
    print(f"  ✗ {feature}")

print("\n3. Extra features in CSV not used by model:")
for feature in extra_features:
    print(f"  + {feature}")

print(f"\nSummary:")
print(f"- Total model features: {len(model_features)}")
print(f"- Total CSV columns: {len(csv_features)}")
print(f"- Matching features: {len(common_features)}")
print(f"- Missing features: {len(missing_features)}")
print(f"- Extra features: {len(extra_features)}")


# Remove previous feature comparison files
output_dir = 'deliverables/disease_prediction/output'
for file in os.listdir(output_dir):
    if file.startswith('feature_comparison_') and file.endswith('.xlsx'):
        os.remove(os.path.join(output_dir, file))

# Create Excel report
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_path = f'deliverables/disease_prediction/output/feature_comparison_{timestamp}.xlsx'

with pd.ExcelWriter(output_path) as writer:
    # Summary sheet
    summary_data = {
        'Metric': ['Total Model Features', 'Total CSV Columns', 'Matching Features', 'Missing Features', 'Extra Features'],
        'Count': [len(model_features), len(csv_features), len(common_features), len(missing_features), len(extra_features)]
    }
    pd.DataFrame(summary_data).to_excel(writer, sheet_name='Summary', index=False)
    
    # Detailed comparison sheets
    pd.DataFrame(common_features, columns=['Common Features']).to_excel(writer, sheet_name='Common Features', index=False)
    pd.DataFrame(missing_features, columns=['Missing Features']).to_excel(writer, sheet_name='Missing Features', index=False)
    pd.DataFrame(extra_features, columns=['Extra Features']).to_excel(writer, sheet_name='Extra Features', index=False)
    
    # Full feature list comparison
    comparison_data = {
        'Model Features': pd.Series(sorted(model_features)),
        'CSV Features': pd.Series(sorted(csv_features))
    }
    pd.DataFrame(comparison_data).to_excel(writer, sheet_name='Full Comparison', index=False)

print(f"\nDetailed comparison saved to: {output_path}")
