# engineer_data.py
import pandas as pd
import os

INPUT_FILE = "data/burger-king-menu.csv"
OUTPUT_FILE = "data/engineered_menu.csv"

def engineer():
    df = pd.read_csv(INPUT_FILE)

    # Create health-related boolean columns
    df["diabetes_friendly"] = df["Total Carb (g)"] < 30
    df["heart_friendly"] = df["Fat (g)"] < 10
    df["low_sodium"] = df["Sodium (mg)"] < 500

    # Save engineered dataset
    df.to_csv(OUTPUT_FILE, index=False)

    print("Data engineering complete! Saved to", OUTPUT_FILE)

if __name__ == "__main__":
    engineer()
