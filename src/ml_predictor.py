import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.preprocessing import LabelEncoder
import os


class StudentMLPredictor:
    """
    Student data se ML model train karta hai.
    Predict karta hai — student Pass karega ya Fail.

    Features (Input):
        math, english, science, urdu, attendance

    Target (Output):
        status → Pass / Fail
    """

    def __init__(self, df: pd.DataFrame):
        self.df          = df.copy()
        self.model       = None
        self.features    = ["math", "english", "science", "urdu", "attendance"]
        self.target      = "status"
        self.X_train     = None
        self.X_test      = None
        self.y_train     = None
        self.y_test      = None


    # ================================
    # STEP 1 — DATA PREPARE
    # ================================

    def prepare_data(self) -> None:
        """
        ML ke liye data tayar karo.

        Features  = Jo cheezein model dekhega (marks, attendance)
        Target    = Jo predict karna hai (Pass/Fail)
        """

        print("\n" + "="*50)
        print("   PREPARING DATA FOR ML")
        print("="*50)

        # Features aur Target alag karo
        X = self.df[self.features]
        y = self.df[self.target]

        print(f"\nFeatures : {self.features}")
        print(f"Target   : {self.target}")
        print(f"Pass     : {(y == 'Pass').sum()}")
        print(f"Fail     : {(y == 'Fail').sum()}")

        # Train/Test Split — 80% train, 20% test
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size    = 0.2,     # 20% testing ke liye
            random_state = 42,      # Reproducible
            stratify     = y        # Pass/Fail ratio same rakho
        )

        print(f"\nTraining data   : {len(self.X_train)} students")
        print(f"Testing data    : {len(self.X_test)} students")


    # ================================
    # STEP 2 — TRAIN MODEL
    # ================================

    def train(self) -> None:
        """
        Random Forest model train karo.

        Random Forest:
        → Bahut saare Decision Trees banata hai
        → Sab ki vote se final result nikalti hai
        → Accurate aur reliable hai
        """

        print("\n" + "="*50)
        print("   TRAINING MODEL")
        print("="*50)

        self.model = RandomForestClassifier(
            n_estimators = 100,    # 100 trees banao
            random_state = 42
        )

        self.model.fit(self.X_train, self.y_train)
        print("\nModel trained successfully ✅")


    # ================================
    # STEP 3 — EVALUATE
    # ================================

    def evaluate(self) -> None:
        """
        Model kitna accurate hai — check karo.
        Test data pe predict karo — real answers se compare karo.
        """

        print("\n" + "="*50)
        print("   MODEL EVALUATION")
        print("="*50)

        # Test data pe predict karo
        y_pred = self.model.predict(self.X_test)

        # Accuracy
        accuracy = accuracy_score(self.y_test, y_pred)
        print(f"\nAccuracy : {accuracy * 100:.2f}%")

        # Detailed Report
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred))

        # Confusion Matrix
        cm = confusion_matrix(self.y_test, y_pred, labels=["Pass", "Fail"])
        print("\nConfusion Matrix:")
        print(f"                  Predicted Pass  Predicted Fail")
        print(f"  Actual Pass  :       {cm[0][0]:4}              {cm[0][1]:4}")
        print(f"  Actual Fail  :       {cm[1][0]:4}              {cm[1][1]:4}")



    # ================================
    # STEP 4 — FEATURE IMPORTANCE
    # ================================

    def feature_importance(self) -> None:
        """
        Konsi cheez Pass/Fail mein sabse zyada affect karti hai?
        """

        print("\n" + "="*50)
        print("   FEATURE IMPORTANCE")
        print("="*50)

        importance = pd.Series(
            self.model.feature_importances_,
            index=self.features
        ).sort_values(ascending=False)

        print("\nSabse zyada impact karne wali cheezein:\n")
        for feature, imp in importance.items():
            bar = "█" * int(imp * 50)
            print(f"  {feature:<12} {imp:.4f}  {bar}")


    # ================================
    # STEP 5 — PREDICT NEW STUDENT
    # ================================

    def predict_student(
        self,
        math: int,
        english: int,
        science: int,
        urdu: int,
        attendance: int
    ) -> None:
        """
        Naye student ki prediction karo.
        Marks dalo — model batayega Pass karega ya Fail.
        """

        print("\n" + "="*50)
        print("   NEW STUDENT PREDICTION")
        print("="*50)

        # Input data
        student_data = pd.DataFrame([{
            "math"       : math,
            "english"    : english,
            "science"    : science,
            "urdu"       : urdu,
            "attendance" : attendance
        }])

        # Predict
        prediction   = self.model.predict(student_data)[0]
        probability  = self.model.predict_proba(student_data)[0]
        classes      = self.model.classes_

        print(f"\nStudent Marks:")
        print(f"  Math       : {math}")
        print(f"  English    : {english}")
        print(f"  Science    : {science}")
        print(f"  Urdu       : {urdu}")
        print(f"  Attendance : {attendance}%")
        print(f"  Average    : {(math+english+science+urdu)/4:.1f}")

        print(f"\nPrediction  : {prediction} 🎯")

        for cls, prob in zip(classes, probability):
            print(f"  {cls} probability: {prob*100:.1f}%")


    # ================================
    # RUN ALL
    # ================================

    def run_all(self) -> None:
        self.prepare_data()
        self.train()
        self.evaluate()
        self.feature_importance()

        # Test predictions
        print("\n--- Test: Good Student ---")
        self.predict_student(
            math=85, english=80, science=78,
            urdu=82, attendance=90
        )

        print("\n--- Test: Struggling Student ---")
        self.predict_student(
            math=35, english=40, science=30,
            urdu=38, attendance=55
        )