# # src/data_ingestion.py

# import os
# from dotenv import load_dotenv
# import kagglehub

# load_dotenv()

# DATASET = os.getenv("KAGGLE_DATASET")
# RAW_DATA_DIR = os.getenv("RAW_DATA_DIR")


# def download_full_dataset():
#     """
#     Downloads the full Kaggle dataset to a local directory.
#     """
#     if not DATASET:
#         raise ValueError("KAGGLE_DATASET not set in .env")

#     print("Downloading full dataset from Kaggle...")
#     dataset_path = kagglehub.dataset_download(DATASET)

#     print(f"Dataset downloaded to: {dataset_path}")
#     return dataset_path


# if __name__ == "__main__":
#     path = download_full_dataset()
#     print("Download complete ✅")

# src/data_ingestion.py

import pandas as pd
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"


def load_raw_data():
    """
    Load raw Instacart CSV files from data/raw directory.
    """
    orders = pd.read_csv(DATA_DIR / "orders.csv")
    order_products = pd.read_csv(DATA_DIR / "order_products__prior.csv")
    products = pd.read_csv(DATA_DIR / "products.csv")
    aisles = pd.read_csv(DATA_DIR / "aisles.csv")
    departments = pd.read_csv(DATA_DIR / "departments.csv")

    return orders, order_products, products, aisles, departments


def create_base_table():
    """
    Join orders, products, aisles, and departments
    to create a unified transaction table.
    """
    orders, order_products, products, aisles, departments = load_raw_data()

    # Merge order products with orders
    df = order_products.merge(
        orders,
        on="order_id",
        how="left"
    )

    # Merge products
    df = df.merge(
        products,
        on="product_id",
        how="left"
    )

    # Merge aisles
    df = df.merge(
        aisles,
        on="aisle_id",
        how="left"
    )

    # Merge departments
    df = df.merge(
        departments,
        on="department_id",
        how="left"
    )

    return df


if __name__ == "__main__":
    base_df = create_base_table()

    print("Base table created successfully ✅")
    print("Shape:", base_df.shape)
    print(base_df.head())
