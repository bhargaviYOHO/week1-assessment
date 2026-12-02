from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)

    # 1. NumPy: 4 students x 3 subjects marks
    marks = np.array([
        [78, 85, 80],
        [90, 88, 92],
        [65, 70, 68],
        [82, 79, 85],
    ])
    print("Marks shape:", marks.shape)
    student_avgs = np.mean(marks, axis=1)
    subject_avgs = np.mean(marks, axis=0)
    print("Student averages:", student_avgs)
    print("Subject averages:", subject_avgs)

    grace_marks = marks + 5
    weights = np.array([0.3, 0.4, 0.3])
    weighted_scores = np.dot(grace_marks, weights)
    print("Weighted scores (after +5 grace):", weighted_scores)

    # 2. Load employees.csv and inspect
    df_emp = pd.read_csv(data_dir / "employees.csv")
    print("\n--- employees.csv info() ---")
    df_emp.info()
    print("\n--- employees.csv describe() ---")
    print(df_emp.describe(include="all"))
    print("\n--- loc example (row 0, name & salary) ---")
    print(df_emp.loc[0, ["name", "salary"]])
    print("\n--- iloc example (first 2 rows, first 3 cols) ---")
    print(df_emp.iloc[:2, :3])
    print("\n--- Filtered (salary > 55000) ---")
    print(df_emp[df_emp["salary"] > 55000])

    # 3. Create departments.csv (with one extra department having no employees)
    dept_rows = [
        {"department": "Sales", "head": "Vikram", "budget": 400000},
        {"department": "HR", "head": "Neha", "budget": 300000},
        {"department": "IT", "head": "Arjun", "budget": 850000},
        {"department": "Finance", "head": "Kavita", "budget": 500000},
        {"department": "Marketing", "head": "Rohan", "budget": 250000},
    ]
    df_dept = pd.DataFrame(dept_rows)
    df_dept.to_csv(data_dir / "departments.csv", index=False)

    # Inject 2 missing salaries and 1 duplicate row, then clean
    dirty_emp = df_emp.copy()
    dirty_emp.loc[0, "salary"] = np.nan
    dirty_emp.loc[2, "salary"] = np.nan
    dirty_emp = pd.concat([dirty_emp, dirty_emp.iloc[[1]]], ignore_index=True)

    cleaned_emp = dirty_emp.drop_duplicates().copy()
    median_salary = cleaned_emp["salary"].median()
    cleaned_emp["salary"] = cleaned_emp["salary"].fillna(median_salary)
    cleaned_emp["id"] = cleaned_emp["id"].astype(int)
    cleaned_emp["salary"] = cleaned_emp["salary"].astype(float)

    # 4. Groupby aggregation and merges with departments.csv
    agg_df = cleaned_emp.groupby("department", as_index=False).agg(
        headcount=("id", "count"),
        avg_salary=("salary", "mean"),
        max_salary=("salary", "max"),
    )
    print("\n--- Groupby aggregation ---")
    print(agg_df)

    hc_map = dict(zip(agg_df["department"], agg_df["headcount"]))
    print(
        f"Headcount: Sales {hc_map.get('Sales', 0)} | "
        f"HR {hc_map.get('HR', 0)} | "
        f"IT {hc_map.get('IT', 0)} | "
        f"Finance {hc_map.get('Finance', 0)}"
    )

    inner_merged = pd.merge(cleaned_emp, df_dept, on="department", how="inner")
    left_merged = pd.merge(cleaned_emp, df_dept, on="department", how="left")
    outer_merged = pd.merge(cleaned_emp, df_dept, on="department", how="outer")

    print("\nInner merge rows:", len(inner_merged))
    print("Left merge rows:", len(left_merged))
    print("Outer merge rows:", len(outer_merged))

    no_emp_depts = outer_merged[outer_merged["name"].isna()]["department"].dropna().unique().tolist()
    print("Outer join: department with no employees listed:", no_emp_depts)

    # 5. Four Matplotlib charts saved as PNG + 1 insight each
    # Chart 1: Bar chart - Average salary by department
    plt.figure(figsize=(8, 5))
    plt.bar(agg_df["department"], agg_df["avg_salary"], color="steelblue", label="Avg Salary")
    plt.title("Average Salary by Department")
    plt.xlabel("Department")
    plt.ylabel("Average Salary (INR)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(reports_dir / "chart1_bar_dept_salary.png")
    plt.close()
    print("Insight 1: IT leads average department salary, while headcount is spread across four active teams.")

    # Chart 2: Histogram - Salary distribution
    plt.figure(figsize=(8, 5))
    plt.hist(cleaned_emp["salary"], bins=6, color="seagreen", edgecolor="black", label="Employees")
    plt.title("Employee Salary Distribution")
    plt.xlabel("Salary (INR)")
    plt.ylabel("Number of Employees")
    plt.legend()
    plt.tight_layout()
    plt.savefig(reports_dir / "chart2_hist_salary.png")
    plt.close()
    print("Insight 2: Most employees earn between ₹45,000 and ₹75,000, with one high earner at ₹90,000.")

    # Chart 3: Scatter plot - Employee ID vs Salary
    plt.figure(figsize=(8, 5))
    plt.scatter(cleaned_emp["id"], cleaned_emp["salary"], color="darkorange", label="Employee Salary")
    plt.title("Employee ID vs Salary")
    plt.xlabel("Employee ID")
    plt.ylabel("Salary (INR)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(reports_dir / "chart3_scatter_id_salary.png")
    plt.close()
    print("Insight 3: Salaries vary widely across employee IDs with no upward trend by ID number.")

    # Chart 4: Line chart - Weighted student scores
    students = [f"Student {i + 1}" for i in range(len(weighted_scores))]
    plt.figure(figsize=(8, 5))
    plt.plot(students, weighted_scores, marker="o", color="purple", label="Weighted Score")
    plt.title("Weighted Student Scores After Grace Marks")
    plt.xlabel("Student")
    plt.ylabel("Weighted Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(reports_dir / "chart4_line_student_scores.png")
    plt.close()
    print("Insight 4: Student 2 achieves the highest weighted score, while Student 3 is lowest.")


if __name__ == "__main__":
    main()