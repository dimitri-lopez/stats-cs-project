#!/usr/bin/env python3
import pandas as pd
import glob
import os
from constants import *

def get_data(file_pattern, columns=None):
    """
    Reads files matching a pattern from a directory, combines them,
    and subsets by specified columns.

    Args:
        file_pattern (str): The glob pattern to match files (e.g., "dengue*.parquet").
        columns (list, optional): A list of column names to subset the DataFrame by.
                                  If None, all columns are kept. Defaults to None.

    Returns:
        pandas.DataFrame: A DataFrame containing the combined and subsetted data.
    """
    
    parquet_files = glob.glob(file_pattern)
    
    if not parquet_files:
        print(f"No files matching '{file_pattern}' found in {DATA_DIRECTORY}")
        return pd.DataFrame()
        
    list_of_dfs = []
    for file in sorted(parquet_files):  # Sorting ensures consistent order
        try:

            df = pd.read_parquet(file)
            # Subset the DataFrame if columns are provided
            if columns:
                # Ensure only existing columns are selected
                valid_columns = [col for col in columns if col in df.columns]
                if not valid_columns:
                    print("None of the specified columns exist in the DataFrame.")
                    return pd.DataFrame()
                else:
                    df = df[valid_columns]
            list_of_dfs.append(df)
        except Exception as e:
            print(f"Error reading {file}: {e}")

    combined_df = pd.concat(list_of_dfs, ignore_index=True)

    return combined_df

def get_chg_data(columns=None):
    """
    Reads all 'chikungunyaXXXX.parquet' files from the data directory,
    combines them into a single DataFrame, and subsets by specified columns.

    Args:
        columns (list, optional): A list of column names to subset the DataFrame by.
                                  If None, all columns are kept. Defaults to None.

    Returns:
        pandas.DataFrame: A DataFrame containing the combined and subsetted chikungunya data.
    """
    file_pattern = os.path.join(DATA_DIRECTORY, "chikungunya*.parquet")
    return get_data(file_pattern, columns=columns)

def get_dengue_data(columns=None):
    """
    Reads all 'dengueXXXX.parquet' files from the data directory,
    combines them into a single DataFrame, and subsets by specified columns.

    Args:
        columns (list, optional): A list of column names to subset the DataFrame by.
                                  If None, all columns are kept. Defaults to None.

    Returns:
        pandas.DataFrame: A DataFrame containing the combined and subsetted dengue data.
    """
    file_pattern = os.path.join(DATA_DIRECTORY, "dengue*.parquet")
    return get_data(file_pattern, columns=columns)

def get_zika_data(columns=None):
    """
    Reads all 'zikaXXXX.parquet' files from the data directory,
    combines them into a single DataFrame, and subsets by specified columns.

    Args:
        columns (list, optional): A list of column names to subset the DataFrame by.
                                  If None, all columns are kept. Defaults to None.

    Returns:
        pandas.DataFrame: A DataFrame containing the combined and subsetted zika data.
    """
    file_pattern = os.path.join(DATA_DIRECTORY, "zika*.parquet")
    return get_data(file_pattern, columns=columns)
