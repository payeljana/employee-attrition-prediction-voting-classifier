"""Deterministic dataset generator for Employee Attrition Prediction using Voting Classifier."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_attrition_voting_data(n_samples: int = 2500, seed: int = 109) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(22, 60, size=n_samples)
    department = rng.choice(["Engineering", "Sales", "Operations", "HR"], size=n_samples, p=[0.46, 0.28, 0.18, 0.08])
    business_travel = rng.choice(["Non-Travel", "Travel_Rarely", "Travel_Frequently"], size=n_samples, p=[0.14, 0.65, 0.21])
    overtime = rng.choice(["Yes", "No"], size=n_samples, p=[0.30, 0.70])
    marital_status = rng.choice(["Single", "Married", "Divorced"], size=n_samples, p=[0.34, 0.45, 0.21])
    distance_km = rng.integers(1, 35, size=n_samples)
    stock_option_level = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.42, 0.36, 0.16, 0.06])
    training_times_last_year = rng.integers(0, 7, size=n_samples)
    job_satisfaction = rng.integers(1, 5, size=n_samples)
    work_life_balance = rng.integers(1, 5, size=n_samples)
    environment_satisfaction = rng.integers(1, 5, size=n_samples)
    total_experience_years = np.clip(age - rng.integers(20, 25, size=n_samples), 0, 38)
    years_at_company = np.clip((total_experience_years * rng.uniform(0.25, 0.85, n_samples)).round().astype(int), 0, 32)
    years_with_curr_manager = np.clip((years_at_company * rng.uniform(0.2, 0.85, n_samples)).round().astype(int), 0, 20)
    monthly_income = (3000 + total_experience_years * 350 + (department == "Engineering") * 1200 + rng.normal(0, 950, n_samples)).clip(2400, 21000).round().astype(int)

    logit = (
        -2.05
        + 1.85 * (overtime == "Yes")
        + 0.90 * (business_travel == "Travel_Frequently")
        + 0.65 * (marital_status == "Single")
        - 0.65 * (stock_option_level - 0.85)
        - 0.62 * (job_satisfaction - 2.5)
        - 0.55 * (work_life_balance - 2.5)
        - 0.48 * (environment_satisfaction - 2.5)
        + 0.05 * (distance_km - 17)
        - 0.55 * ((monthly_income - 7500) / 3000.0)
        - 0.10 * (years_with_curr_manager - 4)
        - 0.16 * (training_times_last_year - 3)
        + rng.normal(0, 0.30, n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    attrition = np.where(rng.uniform(0, 1, n_samples) < prob, "Yes", "No")

    return pd.DataFrame(
        {
            "age": age,
            "department": department,
            "business_travel": business_travel,
            "overtime": overtime,
            "marital_status": marital_status,
            "distance_km": distance_km,
            "stock_option_level": stock_option_level,
            "training_times_last_year": training_times_last_year,
            "job_satisfaction": job_satisfaction,
            "work_life_balance": work_life_balance,
            "environment_satisfaction": environment_satisfaction,
            "total_experience_years": total_experience_years,
            "years_at_company": years_at_company,
            "years_with_curr_manager": years_with_curr_manager,
            "monthly_income": monthly_income,
            "attrition": attrition,
        }
    )


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "employee_attrition_voting.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_attrition_voting_data()
    df.to_csv(out_path, index=False)
    print(f"Saved dataset {df.shape} (attrition={(df['attrition'] == 'Yes').mean():.2%}) to {out_path}")


if __name__ == "__main__":
    main()
