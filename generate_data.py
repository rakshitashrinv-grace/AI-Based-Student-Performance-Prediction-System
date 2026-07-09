import numpy as np
import pandas as pd

np.random.seed(42)
n = 800

attendance = np.random.uniform(40, 100, n)
previous_gpa = np.random.uniform(1.5, 5.0, n)
assignment_submission = np.random.uniform(30, 100, n)
study_hours = np.random.uniform(0, 30, n)
internal_test_avg = np.random.uniform(30, 100, n)
participation_score = np.random.uniform(0, 10, n)

# Weighted score to decide performance realistically
composite = (
    attendance * 0.20 +
    (previous_gpa / 5 * 100) * 0.25 +
    assignment_submission * 0.20 +
    (study_hours / 30 * 100) * 0.10 +
    internal_test_avg * 0.20 +
    (participation_score / 10 * 100) * 0.05
)

def categorize(score):
    if score >= 85:
        return "Excellent"
    elif score >= 70:
        return "Good"
    elif score >= 50:
        return "Average"
    else:
        return "Needs Support"

performance = [categorize(s) for s in composite]

df = pd.DataFrame({
    "attendance": attendance.round(1),
    "previous_gpa": previous_gpa.round(2),
    "assignment_submission_rate": assignment_submission.round(1),
    "study_hours_per_week": study_hours.round(1),
    "internal_test_average": internal_test_avg.round(1),
    "participation_score": participation_score.round(1),
    "performance": performance
})

df.to_csv("student_data.csv", index=False)
print("Dataset generated: student_data.csv")
print(df["performance"].value_counts())
