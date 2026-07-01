import pandas as pd
import numpy as np


class StudentAnalyzer:
    """
    Clean data ka deep statistical analysis karta hai.
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df


    # ================================
    # OVERALL SUMMARY
    # ================================

    def overall_summary(self) -> None:

        print("\n" + "="*50)
        print("   OVERALL SUMMARY")
        print("="*50)

        total    = len(self.df)
        passed   = len(self.df[self.df["status"] == "Pass"])
        failed   = total - passed

        print(f"\nTotal Students : {total}")
        print(f"Passed         : {passed} ({passed/total*100:.1f}%)")
        print(f"Failed         : {failed} ({failed/total*100:.1f}%)")

        print(f"\nOverall Average : {self.df['average'].mean():.2f}")
        print(f"Highest Score   : {self.df['average'].max():.2f}")
        print(f"Lowest Score    : {self.df['average'].min():.2f}")
        print(f"Std Deviation   : {self.df['average'].std():.2f}")


    # ================================
    # SUBJECT ANALYSIS
    # ================================

    def subject_analysis(self) -> None:

        print("\n" + "="*50)
        print("   SUBJECT WISE ANALYSIS")
        print("="*50)

        subjects = ["math", "english", "science", "urdu"]

        print(f"\n{'Subject':<12} {'Avg':>6} {'Max':>6} {'Min':>6} {'Pass%':>7}")
        print("-" * 42)

        for subject in subjects:
            avg    = self.df[subject].mean()
            max_   = self.df[subject].max()
            min_   = self.df[subject].min()
            pass_p = (self.df[subject] >= 40).mean() * 100

            print(f"{subject:<12} {avg:>6.1f} {max_:>6} {min_:>6} {pass_p:>6.1f}%")


    # ================================
    # GRADE DISTRIBUTION
    # ================================

    def grade_distribution(self) -> None:

        print("\n" + "="*50)
        print("   GRADE DISTRIBUTION")
        print("="*50)

        grade_order  = ["A+", "A", "B", "C", "D", "F"]
        grade_counts = self.df["grade"].value_counts()

        print()
        for grade in grade_order:
            count = grade_counts.get(grade, 0)
            bar   = "█" * (count // 10)
            print(f"  {grade:2} | {count:4} students | {bar}")


    # ================================
    # TOP & BOTTOM STUDENTS
    # ================================

    def top_students(self, n: int = 10) -> pd.DataFrame:

        print(f"\n" + "="*50)
        print(f"   TOP {n} STUDENTS")
        print("="*50)

        top = self.df.nlargest(n, "average")[
            ["roll_number", "name", "class", "average", "grade"]
        ]
        print(top.to_string(index=False))
        return top


    def bottom_students(self, n: int = 10) -> pd.DataFrame:

        print(f"\n" + "="*50)
        print(f"   BOTTOM {n} STUDENTS — Need Attention")
        print("="*50)

        bottom = self.df.nsmallest(n, "average")[
            ["roll_number", "name", "class", "average", "grade"]
        ]
        print(bottom.to_string(index=False))
        return bottom


    # ================================
    # CLASS WISE ANALYSIS
    # ================================

    def class_analysis(self) -> pd.DataFrame:

        print("\n" + "="*50)
        print("   CLASS WISE ANALYSIS")
        print("="*50)

        class_stats = self.df.groupby("class").agg(
            students   = ("name",    "count"),
            average    = ("average", "mean"),
            highest    = ("average", "max"),
            lowest     = ("average", "min"),
            pass_rate  = ("status",  lambda x: (x == "Pass").mean() * 100)
        ).round(2)

        print(class_stats)
        return class_stats


    # ================================
    # Z-SCORE ANALYSIS
    # ================================

    def zscore_analysis(self) -> None:
        """
        Z-Score batata hai ke ek student
        average se kitna door hai.

        Z = (student_marks - mean) / std_deviation

        Z >  2  → Exceptionally good
        Z < -2  → Needs serious help
        """

        print("\n" + "="*50)
        print("   Z-SCORE ANALYSIS")
        print("="*50)

        mean = self.df["average"].mean()
        std  = self.df["average"].std()

        self.df["zscore"] = ((self.df["average"] - mean) / std).round(2)

        exceptional = self.df[self.df["zscore"] >  2][["name", "average", "zscore"]]
        struggling  = self.df[self.df["zscore"] < -2][["name", "average", "zscore"]]

        print(f"\nMean   : {mean:.2f}")
        print(f"Std Dev: {std:.2f}")

        print(f"\nExceptional Students (Z > 2)  : {len(exceptional)}")
        print(exceptional.to_string(index=False))

        print(f"\nStruggling Students (Z < -2)  : {len(struggling)}")
        print(struggling.to_string(index=False))


    # ================================
    # ATTENDANCE VS PERFORMANCE
    # ================================

    def attendance_analysis(self) -> None:

        print("\n" + "="*50)
        print("   ATTENDANCE VS PERFORMANCE")
        print("="*50)

        # Attendance groups
        self.df["att_group"] = pd.cut(
            self.df["attendance"],
            bins   = [0, 60, 75, 90, 100],
            labels = ["Poor (0-60)", "Average (61-75)",
                      "Good (76-90)", "Excellent (91-100)"]
        )

        att_stats = self.df.groupby("att_group", observed=True).agg(
            students = ("name",    "count"),
            avg_marks= ("average", "mean"),
            pass_rate= ("status",  lambda x: (x == "Pass").mean() * 100)
        ).round(2)

        print("\n", att_stats)


    # ================================
    # RUN ALL
    # ================================

    def run_all(self) -> None:
        """Poora analysis ek saath"""
        self.overall_summary()
        self.subject_analysis()
        self.grade_distribution()
        self.top_students()
        self.bottom_students()
        self.class_analysis()
        self.zscore_analysis()
        self.attendance_analysis()