import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("data")

def load_oulad():
    student_info = pd.read_csv(DATA_DIR / "studentInfo.csv")
    student_vle = pd.read_csv(DATA_DIR / "studentVle.csv")
    assessments = pd.read_csv(DATA_DIR / "studentAssessment.csv")
    return student_info, student_vle, assessments

def engineer_vle_features(student_vle: pd.DataFrame) -> pd.DataFrame:
    weekly = student_vle.copy()
    weekly["week"] = weekly["date"] // 7
    features = weekly.groupby("id_student").agg(
        total_clicks=("sum_click", "sum"),
        active_weeks=("week", "nunique"),
        unique_resources=("id_site", "nunique"),
        avg_clicks_per_day=("sum_click", "mean"),
        max_single_day_clicks=("sum_click", "max"),
    ).reset_index()
    features["click_velocity"] = features["total_clicks"] / (features["active_weeks"] + 1)
    return features

def engineer_assessment_features(assessments: pd.DataFrame) -> pd.DataFrame:
    return assessments.groupby("id_student").agg(
        avg_score=("score", "mean"),
        submission_count=("id_assessment", "count"),
        avg_submission_lag=("date_submitted", "mean"),
    ).reset_index()

def build_dataset():
    student_info, student_vle, assessments = load_oulad()
    vle_feat = engineer_vle_features(student_vle)
    assess_feat = engineer_assessment_features(assessments)
    df = student_info.merge(vle_feat, on="id_student", how="left")
    df = df.merge(assess_feat, on="id_student", how="left")
    df["at_risk"] = df["final_result"].isin(["Fail", "Withdrawn"]).astype(int)
    df.to_csv(DATA_DIR / "features.csv", index=False)
    print(f"Dataset built: {len(df)} students, {df['at_risk'].mean():.1%} at risk")
    return df

if __name__ == "__main__":
    build_dataset()
