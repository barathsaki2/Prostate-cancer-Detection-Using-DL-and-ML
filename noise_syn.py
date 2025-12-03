import pandas as pd
import numpy as np

np.random.seed(42)
n_samples = 100_000
half_samples = n_samples // 2

# ----------------------
# Benign class (0)
# ----------------------
age_b = np.random.normal(60, 7, half_samples)
psa_b = np.random.normal(4, 1.5, half_samples)
volume_b = np.random.normal(35, 10, half_samples)
psa_density_b = psa_b / volume_b
symptom_score_b = np.random.normal(2, 1, half_samples)
bmi_b = np.random.normal(26, 3, half_samples)

# ----------------------
# Malignant class (1)
# ----------------------
age_m = np.random.normal(65, 8, half_samples)
psa_m = np.random.normal(10, 5, half_samples)
volume_m = np.random.normal(40, 12, half_samples)
psa_density_m = psa_m / volume_m
symptom_score_m = np.random.normal(5, 2, half_samples)
bmi_m = np.random.normal(27, 4, half_samples)

# ----------------------
# Combine into DataFrame
# ----------------------
df_b = pd.DataFrame({
    'Age': age_b,
    'PSA': psa_b,
    'Prostate_volume': volume_b,
    'PSA_density': psa_density_b,
    'Symptom_score': symptom_score_b,
    'BMI': bmi_b,
    'diagnosis_result': 'B'
})

df_m = pd.DataFrame({
    'Age': age_m,
    'PSA': psa_m,
    'Prostate_volume': volume_m,
    'PSA_density': psa_density_m,
    'Symptom_score': symptom_score_m,
    'BMI': bmi_m,
    'diagnosis_result': 'M'
})

df = pd.concat([df_b, df_m]).reset_index(drop=True)
df['id'] = np.arange(1, n_samples+1)

# Shuffle dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save CSV
df.to_csv("synthetic_prostate_cancer.csv", index=False)

print("Dataset created:", df.shape)
print(df.head())
