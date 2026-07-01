import numpy as np
import pandas as pd
import os


# ================================
# CONFIGURATION
# ================================

TOTAL_STUDENTS = 1000
RANDOM_SEED    = 42
OUTPUT_PATH    = "data/raw/students.csv"


# ================================
# DATA GENERATOR CLASS
# ================================

class StudentDataGenerator:
    """
    1000 students ka realistic fake data generate karta hai.
    Intentionally messy data bhi add karta hai —
    taake DataProcessor ka kaam real lage.
    """

    def __init__(self, total_students: int = TOTAL_STUDENTS, seed: int = RANDOM_SEED):
        self.total_students = total_students
        self.seed           = seed
        np.random.seed(self.seed)

        self.first_names = [
            "Ali", "Sara", "Umar", "Fatima", "Bilal",
            "Ayesha", "Hassan", "Zainab", "Ahmed", "Maryam",
            "Hamza", "Sana", "Tariq", "Nadia", "Kamran",
            "Hina", "Asad", "Rabia", "Fahad", "Amna",
            "Junaid", "Hira", "Saad", "Maira", "Faisal"
        ]

        self.classes = ["10-A", "10-B", "10-C", "10-D", "10-E"]


    def generate(self) -> pd.DataFrame:
        """
        Poora dataset generate karke DataFrame return karta hai.
        Aakhir mein messy data add karta hai — real world jaisa.
        """

        print(f"Generating data for {self.total_students} students...")

        df = pd.DataFrame({
            "roll_number" : self._generate_roll_numbers(),
            "name"        : self._generate_names(),
            "class"       : self._generate_classes(),
            "math"        : self._generate_marks(mean=65, std=15),
            "english"     : self._generate_marks(mean=68, std=12),
            "science"     : self._generate_marks(mean=62, std=18),
            "urdu"        : self._generate_marks(mean=70, std=10),
            "attendance"  : self._generate_attendance(),
        })

        df["average"] = df[["math", "english", "science", "urdu"]].mean(axis=1).round(2)
        df["grade"]   = df["average"].apply(self._assign_grade)
        df["status"] = df["average"].apply(
    lambda x: "Pass" if x >= 60 else "Fail"
)

        # Real world jaisa messy data
        df = self._add_mess(df)

        return df


    def save(self, df: pd.DataFrame) -> None:
        """DataFrame ko CSV file mein save karta hai."""

        base_dir    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_path = os.path.join(base_dir, "data", "raw", "students.csv")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)

        print(f"Data saved → {output_path}")
        print(f"Shape      → {df.shape}")


    # ================================
    # PRIVATE HELPER METHODS
    # ================================

    def _generate_roll_numbers(self) -> list:
        return [f"2024-{str(i).zfill(4)}" for i in range(1, self.total_students + 1)]


    def _generate_names(self) -> np.ndarray:
        return np.random.choice(self.first_names, self.total_students)


    def _generate_classes(self) -> np.ndarray:
        return np.random.choice(self.classes, self.total_students)


    def _generate_marks(self, mean: int, std: int) -> np.ndarray:
        """
        Normal distribution se marks banao.
        Zyada tar students average ke paas honge.
        """
        return np.random.normal(mean, std, self.total_students).clip(0, 100).astype(int)


    def _generate_attendance(self) -> np.ndarray:
        return np.random.randint(50, 101, self.total_students)


    def _assign_grade(self, avg: float) -> str:
        if avg >= 90: return "A+"
        elif avg >= 80: return "A"
        elif avg >= 70: return "B"
        elif avg >= 60: return "C"
        elif avg >= 50: return "D"
        else:           return "F"


    def _add_mess(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Real world jaisa messy data banao:
        - Missing values
        - Out of range marks
        - Duplicate rows
        """

        # 30 rows mein missing values
        missing_indices = np.random.choice(df.index, 30, replace=False)
        df.loc[missing_indices[:10],  "math"]    = np.nan
        df.loc[missing_indices[10:20], "english"] = np.nan
        df.loc[missing_indices[20:],  "science"] = np.nan

        # 10 rows mein invalid marks
        bad_indices = np.random.choice(df.index, 10, replace=False)
        df.loc[bad_indices[:5], "math"] = 110
        df.loc[bad_indices[5:], "urdu"] = -5

        # 15 duplicate rows
        duplicates = df.sample(15, random_state=42)
        df = pd.concat([df, duplicates], ignore_index=True)

        print(f"Messy data added  → Missing: 30 | Invalid: 10 | Duplicates: 15")

        return df