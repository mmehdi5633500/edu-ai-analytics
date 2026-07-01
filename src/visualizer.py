import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os


class StudentVisualizer:
    """
    Student data ke professional graphs banata hai.
    Sab figures reports/figures/ mein save hote hain.
    """

    def __init__(self, df: pd.DataFrame):
        self.df          = df
        self.output_dir  = "reports/figures"
        self.colors      = {
            "primary"  : "#2E86AB",
            "success"  : "#27AE60",
            "warning"  : "#F39C12",
            "danger"   : "#E74C3C",
            "purple"   : "#8E44AD",
            "dark"     : "#2C3E50"
        }
        os.makedirs(self.output_dir, exist_ok=True)


    # ================================
    # GRAPH 1 — Grade Distribution
    # ================================

    def plot_grade_distribution(self) -> None:

        grade_order  = ["A+", "A", "B", "C", "D", "F"]
        grade_colors = ["#27AE60", "#2ECC71", "#3498DB",
                        "#F39C12", "#E67E22", "#E74C3C"]

        counts = [
            self.df[self.df["grade"] == g].shape[0]
            for g in grade_order
        ]

        plt.figure(figsize=(10, 6))
        bars = plt.bar(grade_order, counts, color=grade_colors, edgecolor="white", linewidth=1.5)

        # Har bar pe count dikhao
        for bar, count in zip(bars, counts):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 5,
                str(count),
                ha="center", fontsize=11, fontweight="bold"
            )

        plt.title("Grade Distribution — All Students", fontsize=16, fontweight="bold", pad=20)
        plt.xlabel("Grade", fontsize=12)
        plt.ylabel("Number of Students", fontsize=12)
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        path = f"{self.output_dir}/grade_distribution.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved → {path}")


    # ================================
    # GRAPH 2 — Subject Comparison
    # ================================

    def plot_subject_comparison(self) -> None:

        subjects = ["math", "english", "science", "urdu"]
        averages = [self.df[s].mean() for s in subjects]
        colors   = [self.colors["primary"], self.colors["success"],
                    self.colors["warning"], self.colors["purple"]]

        plt.figure(figsize=(10, 6))
        bars = plt.bar(subjects, averages, color=colors,
                       edgecolor="white", linewidth=1.5)

        for bar, avg in zip(bars, averages):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{avg:.1f}",
                ha="center", fontsize=11, fontweight="bold"
            )

        plt.title("Average Marks by Subject", fontsize=16, fontweight="bold", pad=20)
        plt.xlabel("Subject", fontsize=12)
        plt.ylabel("Average Marks", fontsize=12)
        plt.ylim(0, 100)
        plt.axhline(y=40, color="red", linestyle="--",
                    alpha=0.7, label="Pass Line (40)")
        plt.legend()
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        path = f"{self.output_dir}/subject_comparison.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved → {path}")


    # ================================
    # GRAPH 3 — Marks Distribution
    # ================================

    def plot_marks_distribution(self) -> None:

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        subjects  = ["math", "english", "science", "urdu"]
        colors    = [self.colors["primary"], self.colors["success"],
                     self.colors["warning"], self.colors["purple"]]

        for ax, subject, color in zip(axes.flatten(), subjects, colors):
            ax.hist(self.df[subject], bins=20, color=color,
                    edgecolor="white", alpha=0.8)
            ax.axvline(self.df[subject].mean(), color="red",
                       linestyle="--", linewidth=2, label=f"Mean: {self.df[subject].mean():.1f}")
            ax.set_title(f"{subject.capitalize()} Marks", fontsize=13, fontweight="bold")
            ax.set_xlabel("Marks")
            ax.set_ylabel("Students")
            ax.legend()
            ax.grid(alpha=0.3)

        plt.suptitle("Marks Distribution by Subject",
                     fontsize=16, fontweight="bold", y=1.02)
        plt.tight_layout()

        path = f"{self.output_dir}/marks_distribution.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved → {path}")


    # ================================
    # GRAPH 4 — Class Comparison
    # ================================

    def plot_class_comparison(self) -> None:

        class_avg = self.df.groupby("class")["average"].mean().sort_values(ascending=False)

        plt.figure(figsize=(10, 6))
        bars = plt.bar(class_avg.index, class_avg.values,
                       color=self.colors["primary"],
                       edgecolor="white", linewidth=1.5)

        for bar, val in zip(bars, class_avg.values):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f"{val:.1f}",
                ha="center", fontsize=11, fontweight="bold"
            )

        plt.title("Average Performance by Class",
                  fontsize=16, fontweight="bold", pad=20)
        plt.xlabel("Class", fontsize=12)
        plt.ylabel("Average Marks", fontsize=12)
        plt.ylim(0, 100)
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        path = f"{self.output_dir}/class_comparison.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved → {path}")


    # ================================
    # GRAPH 5 — Attendance vs Marks
    # ================================

    def plot_attendance_vs_marks(self) -> None:

        plt.figure(figsize=(10, 6))
        scatter = plt.scatter(
            self.df["attendance"],
            self.df["average"],
            c=self.df["average"],
            cmap="RdYlGn",
            alpha=0.5,
            s=20
        )

        plt.colorbar(scatter, label="Average Marks")
        plt.title("Attendance vs Academic Performance",
                  fontsize=16, fontweight="bold", pad=20)
        plt.xlabel("Attendance (%)", fontsize=12)
        plt.ylabel("Average Marks", fontsize=12)
        plt.axhline(y=40, color="red", linestyle="--",
                    alpha=0.7, label="Pass Line")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        path = f"{self.output_dir}/attendance_vs_marks.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved → {path}")


    # ================================
    # GRAPH 6 — Pass/Fail Pie Chart
    # ================================

    def plot_pass_fail(self) -> None:

        counts = self.df["status"].value_counts()

        plt.figure(figsize=(8, 8))
        plt.pie(
            counts.values,
            labels=counts.index,
            colors=[self.colors["success"], self.colors["danger"]],
            autopct="%1.1f%%",
            startangle=90,
            textprops={"fontsize": 13}
        )
        plt.title("Pass / Fail Ratio",
                  fontsize=16, fontweight="bold", pad=20)
        plt.tight_layout()

        path = f"{self.output_dir}/pass_fail.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved → {path}")


    # ================================
    # RUN ALL
    # ================================

    def run_all(self) -> None:
        print("\n" + "="*50)
        print("   GENERATING VISUALIZATIONS")
        print("="*50 + "\n")

        self.plot_grade_distribution()
        self.plot_subject_comparison()
        self.plot_marks_distribution()
        self.plot_class_comparison()
        self.plot_attendance_vs_marks()
        self.plot_pass_fail()

        print(f"\nAll graphs saved → {self.output_dir}/")