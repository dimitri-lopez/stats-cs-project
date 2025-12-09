#!/usr/bin/env python3
import os
import pandas as pd
import numpy as np
from typing import Dict, List, Any
from constants import *
from itertools import product

def _filter_and_rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filters the DataFrame to keep specified columns and renames them.

    Args:
        df (pd.DataFrame): The raw input DataFrame.

    Returns:
        pd.DataFrame: A DataFrame with selected and renamed columns.
    """
    return df[COLUMNS_TO_KEEP].rename(columns=COLUMN_RENAME_MAP)

def _set_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sets the appropriate data types for the columns.

    This function converts the date column to datetime objects and other
    specified columns to their designated types (e.g., 'category', 'string').

    Args:
        df (pd.DataFrame): The DataFrame after column selection and renaming.

    Returns:
        pd.DataFrame: The DataFrame with corrected data types.
    """
    df['date_first_symptoms'] = pd.to_datetime(
        df['date_first_symptoms'], errors='coerce'
    )
    return df.astype(DTYPES_MAP)

def _recategorize_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Renames the values within categorical columns for better readability.

    Args:
        df (pd.DataFrame): The DataFrame with dtypes already set.
                           Categorical columns must be of 'category' dtype.

    Returns:
        pd.DataFrame: The DataFrame with recategorized values.
    """
    for col, mapping in CATEGORY_RENAME_MAP.items():
        # Ensure the column exists and is a categorical type
        if col in df.columns and pd.api.types.is_categorical_dtype(df[col]):
            df[col] = df[col].cat.rename_categories(mapping)
    return df

def _reclassify_disease(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates a new 'disease' column by simplifying the 'final_classification'.

    The new column will contain 'dengue', 'chikungunya', or 'other'.

    Args:
        df: The DataFrame containing the 'final_classification' column.

    Returns:
        The DataFrame with the new 'disease' column added.
    """
    conditions = [
        df['final_classification'].str.contains('dengue', case=False, na=False),
        df['final_classification'].str.contains('chikungunya', case=False, na=False)
    ]
    choices = ['dengue', 'chikungunya']
    df['disease'] = np.select(conditions, choices, default='other')
    df['disease'] = df['disease'].astype('category')
    return df

def clean_arbovirus_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Runs the full data cleaning pipeline for the arbovirus dataset.

    This wrapper function performs the following steps in order:
    1. Filters columns to a predefined subset and renames them.
    2. Sets the appropriate data types for each column.
    3. Renames the levels of categorical variables for clarity.

    Args:
        df (pd.DataFrame): The raw arbovirus DataFrame.

    Returns:
        pd.DataFrame: The cleaned and processed DataFrame.
    """
    processed_df = (
        df.copy()
        .pipe(_filter_and_rename_columns)
        .pipe(_set_dtypes)
        .pipe(_recategorize_values)
        .pipe(_reclassify_disease)
    )
    return processed_df

def clean_all_arbovirus_data():
    dfs = []
    years = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023]
    for year, virus in product(years, ["chik", "dengue"]):
        df = pd.read_parquet(f"{DATA_DIRECTORY}{virus}{year}.parquet")
        cleaned_df = clean_arbovirus_data(df)
        dfs.append(cleaned_df)
    df = pd.concat(dfs)
    df = df[df['date_first_symptoms'].dt.year >= min(years)] 
    df = df[df['date_first_symptoms'].dt.year <= max(years)] 
    # df = df.drop_duplicates(subset=['case_id'], keep='first')
    return df

def get_monthly_arbovirus_data(recalculate = False):
    filename = f"./monthly_counts.pkl"

    if not recalculate and os.path.exists(filename):
        return pd.read_pickle(filename)

    df = clean_all_arbovirus_data()
    df['month'] = df['date_first_symptoms'].dt.month
    df['year'] = df['date_first_symptoms'].dt.year
    df['month_year'] = df['date_first_symptoms'].dt.to_period('M')
    monthly_df = (df
                .groupby(['year', 'month', 'month_year', 'disease'])
                .size()
                .unstack(fill_value=0)
                .reset_index()
                .drop(columns = "other")
                )

    population_df_filename = f"./population.csv"
    population_df = pd.read_csv(population_df_filename)
    monthly_df = pd.merge(monthly_df, population_df, on = "year", how = "left")

    os.makedirs(DATA_DIRECTORY, exist_ok=True)
    monthly_df.to_pickle(filename)
    return monthly_df

def convert_to_incidence_rates(df):
    filename = f"{DATA_DIRECTORY}/../population.csv"
    population_df = pd.read_csv(filename)
    population_df['year'] = population_df['year'].astype(int)
    population_df = population_df.set_index('year')

    df['dengue'] = df.apply(
        lambda row: row['dengue'] / population_df.loc[row['year'], 'population'] * 100000,
        axis=1
    )
    df['chikungunya'] = df.apply(
        lambda row: row['chikungunya'] / population_df.loc[row['year'], 'population'] * 100000,
        axis=1
    )
    return df

if __name__ == '__main__':
    # This block demonstrates how to use the cleaning function.
    # It will only run when the script is executed directly.
    try:
        # Load the raw data
        raw_df = pd.read_parquet("./data/BrazilArbovirusData/chik2015.parquet")

        # Apply the cleaning pipeline
        cleaned_df = clean_arbovirus_data(raw_df)

        # Display information about the cleaned DataFrame
        print("--- Cleaned DataFrame Info ---")
        cleaned_df.info()
        print("\n--- Cleaned DataFrame Head ---")
        print(cleaned_df.head())

        # Verify category renaming
        print("\n--- Value Counts for 'final_classification' ---")
        print(cleaned_df['final_classification'].value_counts(dropna=False))
        print("\n--- Value Counts for 'confirmation_criteria' ---")
        print(cleaned_df['confirmation_criteria'].value_counts(dropna=False))

    except FileNotFoundError:
        print("Error: The data file could not be found.")
        print("Please ensure 'chik2015.parquet' is in the correct directory.")
