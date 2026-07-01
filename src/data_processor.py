import pandas as pd
import numpy as np
import os


class DataProcessor:
    """
    Raw data ko load karke clean karta hai.
    Missing values, wrong data types, outliers —
    sab handle karta hai.
    """

    def __init__(self):
        self.raw_path       = "data/raw/students.csv"
        self.processed_path = "data/processed/students_clean.csv"
        self.df             = None


    # ================================
    # LOAD
    # ================================

    def load(self) -> pd.DataFrame:
        """CSV file parho aur DataFrame banao"""

        print("Loading data...")
        self.df = pd.read_csv(self.raw_path)

        print(f"Loaded    → {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        return self.df


    # ================================
    # INSPECT — Data ko samjho
    # ================================

    def inspect(self) -> None:
        """Data ke baare mein poori info dikhao"""

        print("\n" + "="*50)
        print("   DATA INSPECTION REPORT")
        print("="*50)

        print(f"\nShape         : {self.df.shape}")
        print(f"Total Students: {len(self.df)}")

        print("\nColumn Types:")
        print(self.df.dtypes)

        print("\nMissing Values:")
        missing = self.df.isnull().sum()
        if missing.sum() == 0:
            print("No missing values found ✅")
        else:
            print(missing[missing > 0])

        print("\nDuplicate Rows:", self.df.duplicated().sum())

        print("\nBasic Stats:")
        print(self.df[["math", "english", "science", "urdu", "average"]].describe().round(2))


    # ================================
    # CLEAN — Data theek karo
    # ================================

    def clean(self) -> pd.DataFrame:
        """Data clean karo"""

        print("\nCleaning data...")

        original_count = len(self.df)

        # Step 1 — Duplicates hatao
        self.df = self.df.drop_duplicates()
        print(f"Duplicates removed : {original_count - len(self.df)}")

        # Step 2 — Missing values fill karo
        # Marks mein missing → Subject ka average dal do
        for subject in ["math", "english", "science", "urdu"]:
            missing_count = self.df[subject].isnull().sum()
            if missing_count > 0:
                self.df[subject] = self.df[subject].fillna(
                    self.df[subject].mean().round()
                )
                print(f"Filled {missing_count} missing values in {subject}")

        # Step 3 — Marks range check karo (0-100)
        for subject in ["math", "english", "science", "urdu"]:
            invalid = self.df[
                (self.df[subject] < 0) | (self.df[subject] > 100)
            ]
            if len(invalid) > 0:
                self.df[subject] = self.df[subject].clip(0, 100)
                print(f"Fixed {len(invalid)} invalid marks in {subject}")

        # Step 4 — Attendance range check (0-100)
        self.df["attendance"] = self.df["attendance"].clip(0, 100)

        # Step 5 — Average recalculate karo clean data se
        self.df["average"] = self.df[
            ["math", "english", "science", "urdu"]
        ].mean(axis=1).round(2)

        print(f"\nClean data ready → {len(self.df)} students")
        return self.df


    # ================================
    # SAVE
    # ================================

    def save(self) -> None:
        """Clean data save karo"""

        os.makedirs("data/processed", exist_ok=True)
        self.df.to_csv(self.processed_path, index=False)
        print(f"Saved → {self.processed_path}")


    # ================================
    # FULL PIPELINE — Sab ek saath
    # ================================

    def run(self) -> pd.DataFrame:
        """
        Ek function se poora kaam:
        Load → Inspect → Clean → Save
        """
        self.load()
        self.inspect()
        self.clean()
        self.save()
        return self.df