📌 Project Overview

This project demonstrates data cleaning and preprocessing techniques on two real-world datasets:

House Prices Dataset

Medical Appointment No Shows Dataset

The goal is to:

Identify missing values

Visualize missing data patterns

Apply appropriate imputation techniques

Remove columns with excessive missing data

Validate and compare dataset quality before and after cleaning
🛠️ Technologies Used

Python 🐍

Pandas

NumPy

Matplotlib

Jupyter Notebook / Google Colab
house_prices.csv
medical_appointments.csv
🚀 How to Run

Open Google Colab or Jupyter Notebook

Upload both CSV files

Run the Python script cell by cell
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load datasets
house_df = pd.read_csv("house_prices.csv")
medical_df = pd.read_csv("medical_appointments.csv")

def clean_dataset(df, dataset_name):
    print(f"\n----- {dataset_name} -----")

    # 1. Identify missing values
    missing_before = df.isnull().sum()
    print("\nMissing Values Before Cleaning:\n", missing_before)

    # 2. Visualize missing values (only if present)
    missing_plot = missing_before[missing_before > 0]
    if not missing_plot.empty:
        missing_plot.plot(kind='bar', figsize=(10,4))
        plt.title(f"Missing Values in {dataset_name}")
        plt.ylabel("Count")
        plt.show()
    else:
        print("No missing values found. Skipping visualization.")

    # 3. Remove columns with extremely high missing values (>50%)
    threshold = 0.5 * len(df)
    df = df.dropna(axis=1, thresh=len(df) - threshold)

    # 4. Separate numerical and categorical columns
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    cat_cols = df.select_dtypes(include=['object']).columns

    # 5. Mean/Median imputation for numerical columns
    for col in num_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    # 6. Mode imputation for categorical columns
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            if not df[col].mode().empty:
                df[col] = df[col].fillna(df[col].mode()[0])
            else:
                df[col] = df[col].fillna("Unknown")

    # 7. Validate dataset after cleaning
    print("\nMissing Values After Cleaning:\n", df.isnull().sum())

    return df

# Apply cleaning
clean_house_df = clean_dataset(house_df, "House Prices Dataset")
clean_medical_df = clean_dataset(medical_df, "Medical Appointment Dataset")

# Compare before vs after
print("\n--- Dataset Comparison ---")
print("House Prices Before:", house_df.shape)
print("House Prices After :", clean_house_df.shape)

print("Medical Appointments Before:", medical_df.shape)
print("Medical Appointments After :", clean_medical_df.shape)
Dataset shape comparison shows:

Data quality improvement

Columns removed (if necessary)

Dataset readiness for ML models
Conclusion

This project demonstrates a robust, reusable preprocessing pipeline that works on multiple datasets and prepares them for machine learning and data analysis tasks.
