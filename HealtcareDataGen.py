import uuid

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class HealthcareDataGenerator:
    """Generate synthetic healthcare data with one row per doctor visit."""

    def __init__(self, n_patients: int = 1000, random_seed: int = 42):
        self.n_patients = n_patients
        self.np_random = np.random.default_rng(random_seed)

    def _generate_patient_ids(self) -> list[str]:
        return [str(uuid.uuid4()) for _ in range(self.n_patients)]

    def _generate_patient_level_data(self) -> pd.DataFrame:
        patient_ids = self._generate_patient_ids()

        ages = self.np_random.gamma(shape=5, scale=10, size=self.n_patients)
        ages = np.clip(ages, 18, 95).astype(int)

        genders = self.np_random.choice(["F", "M"], size=self.n_patients, p=[0.51, 0.49])

        blood_types = ["O+", "A+", "B+", "AB+", "O-", "A-", "B-", "AB-"]
        blood_probs = np.array([0.37, 0.34, 0.10, 0.04, 0.06, 0.06, 0.02, 0.01])
        blood_probs = blood_probs / blood_probs.sum()
        blood_group = self.np_random.choice(blood_types, size=self.n_patients, p=blood_probs)

        marital_status = self.np_random.choice(
            ["Single", "Married", "Divorced", "Widowed"],
            size=self.n_patients,
            p=[0.3, 0.5, 0.15, 0.05],
        )

        annual_income_usd = self.np_random.lognormal(mean=10.8, sigma=0.6, size=self.n_patients)
        smoker = self.np_random.choice([True, False], size=self.n_patients, p=[0.2, 0.8])
        weekly_exercise_hours = self.np_random.poisson(lam=2, size=self.n_patients)

        heights_cm = np.zeros(self.n_patients)
        mask_f = genders == "F"
        mask_m = genders == "M"
        heights_cm[mask_f] = self.np_random.normal(162, 6, size=mask_f.sum())
        heights_cm[mask_m] = self.np_random.normal(175, 7, size=mask_m.sum())

        base_bmi = self.np_random.normal(25, 4, size=self.n_patients)
        weights_kg = base_bmi * (heights_cm / 100) ** 2

        return pd.DataFrame(
            {
                "patient_id": patient_ids,
                "age": ages,
                "gender": genders,
                "blood_type": blood_group,
                "marital_status": marital_status,
                "annual_income_usd": np.round(annual_income_usd, 2),
                "smoker": smoker,
                "weekly_exercise_hours": weekly_exercise_hours,
                "height_cm": np.round(heights_cm, 1),
                "weight_kg": np.round(weights_kg, 1),
            }
        )

    def _assign_cardiovascular_risk(self, patients_df: pd.DataFrame) -> pd.Series:
        bmi = patients_df["weight_kg"] / ((patients_df["height_cm"] / 100) ** 2)
        risk_score = (
            (patients_df["smoker"].astype(int) * 2)
            + ((bmi > 30).astype(int) * 2)
            + ((patients_df["age"] > 60).astype(int) * 2)
            + ((patients_df["weekly_exercise_hours"] < 1).astype(int))
        )

        return pd.Series(
            np.select(
                [risk_score >= 5, risk_score >= 3],
                ["High", "Medium"],
                default="Low",
            )
        )

    def _generate_visit_level_data(self, patients_df: pd.DataFrame) -> pd.DataFrame:
        risk = self._assign_cardiovascular_risk(patients_df)
        patients_df = patients_df.copy()
        patients_df["cardio_risk"] = risk

        insurance_by_patient = self.np_random.choice(
            ["Public", "Private", "Out-of-pocket"],
            size=self.n_patients,
            p=[0.6, 0.3, 0.1],
        )
        patients_df["insurance_type"] = insurance_by_patient

        base_visits = self.np_random.poisson(lam=1.6, size=self.n_patients) + 1
        risk_adjust = np.where(risk == "High", 2, np.where(risk == "Medium", 1, 0))
        visit_count = np.clip(base_visits + risk_adjust, 1, 12)
        patients_df["yearly_visits"] = visit_count

        records = []
        specialties = ["General Medicine", "Cardiology", "Endocrinology", "Pulmonology", "Dermatology"]
        specialty_probs = [0.45, 0.2, 0.15, 0.1, 0.1]

        for _, patient in patients_df.iterrows():
            for visit_number in range(1, int(patient["yearly_visits"]) + 1):
                bmi = patient["weight_kg"] / ((patient["height_cm"] / 100) ** 2)

                glucose = self.np_random.normal(90, 10)
                if patient["cardio_risk"] == "High":
                    glucose += self.np_random.normal(35, 15)
                elif patient["cardio_risk"] == "Medium":
                    glucose += self.np_random.normal(12, 10)

                systolic_bp = 100 + (0.5 * patient["age"]) + (1.2 * bmi) + self.np_random.normal(0, 10)
                diastolic_bp = (0.65 * systolic_bp) + self.np_random.normal(0, 5)

                cholesterol_total = 150 + (0.5 * patient["age"]) + (1.5 * bmi) + self.np_random.normal(0, 15)
                hdl = self.np_random.normal(50, 10)
                triglycerides = self.np_random.lognormal(mean=4.8, sigma=0.4)
                ldl = cholesterol_total - hdl - (triglycerides / 5)

                hemoglobin = self.np_random.normal(13.5, 1.0) if patient["gender"] == "F" else self.np_random.normal(15.0, 1.0)
                creatinine = self.np_random.normal(1.0, 0.2)
                alt_enzyme = self.np_random.exponential(scale=20) + 10

                hypertensive = systolic_bp > 140
                diabetic = glucose > 126
                hospitalized_days = int(self.np_random.exponential(scale=1.0))

                visit_type = self.np_random.choice(
                    ["Routine", "Follow-up", "Urgent"],
                    p=[0.55, 0.3, 0.15],
                )
                specialty = self.np_random.choice(specialties, p=specialty_probs)

                base_cost = (self.np_random.pareto(a=3) + 1) * 450
                cost_total_usd = (
                    base_cost
                    + (hospitalized_days * 1100)
                    + (visit_number * 70)
                    + (250 if visit_type == "Urgent" else 0)
                )

                satisfaction = 5 - (hospitalized_days * 0.12) - (np.log1p(cost_total_usd) * 0.12) + self.np_random.normal(0, 0.5)
                satisfaction = int(np.clip(np.round(satisfaction), 1, 5))

                visit_date = (
                    pd.Timestamp("2025-01-01")
                    + pd.to_timedelta(int(self.np_random.integers(0, 365)), unit="D")
                )

                records.append(
                    {
                        "patient_id": patient["patient_id"],
                        "visit_id": str(uuid.uuid4()),
                        "visit_number": visit_number,
                        "visit_date": visit_date.date().isoformat(),
                        "visit_type": visit_type,
                        "specialty": specialty,
                        "age": int(patient["age"]),
                        "gender": patient["gender"],
                        "blood_type": patient["blood_type"],
                        "marital_status": patient["marital_status"],
                        "annual_income_usd": patient["annual_income_usd"],
                        "smoker": bool(patient["smoker"]),
                        "weekly_exercise_hours": int(patient["weekly_exercise_hours"]),
                        "cardio_risk": patient["cardio_risk"],
                        "insurance_type": patient["insurance_type"],
                        "height_cm": patient["height_cm"],
                        "weight_kg": patient["weight_kg"],
                        "bmi": round(bmi, 2),
                        "heart_rate": int(self.np_random.normal(75, 12)),
                        "systolic_bp": int(systolic_bp),
                        "diastolic_bp": int(diastolic_bp),
                        "fasting_glucose": round(glucose, 1),
                        "total_cholesterol": round(cholesterol_total, 1),
                        "hdl_cholesterol": round(hdl, 1),
                        "triglycerides": round(triglycerides, 1),
                        "ldl_cholesterol": round(ldl, 1),
                        "hemoglobin": round(hemoglobin, 1),
                        "creatinine": round(creatinine, 2),
                        "alt_enzyme": int(alt_enzyme),
                        "diabetic": bool(diabetic),
                        "hypertensive": bool(hypertensive),
                        "hospitalized_days": hospitalized_days,
                        "cost_total_usd": round(cost_total_usd, 2),
                        "satisfaction": satisfaction,
                    }
                )

        return pd.DataFrame(records)

    def generate(self) -> pd.DataFrame:
        patients = self._generate_patient_level_data()
        visits = self._generate_visit_level_data(patients)
        return visits.sort_values(["patient_id", "visit_number"]).reset_index(drop=True)


def plot_dataset_overview(df: pd.DataFrame) -> None:
    """Display and save key exploratory charts for the synthetic dataset."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].hist(df["age"], bins=30, color="#2a9d8f", alpha=0.85)
    axes[0].set_title("Age Distribution")
    axes[0].set_xlabel("Age")
    axes[0].set_ylabel("Count")

    visits_by_patient = df.groupby("patient_id")["visit_id"].count()
    axes[1].hist(visits_by_patient, bins=12, color="#e76f51", alpha=0.85)
    axes[1].set_title("Visits Per Patient")
    axes[1].set_xlabel("Number of Visits")
    axes[1].set_ylabel("Count")

    insurance_labels = ["Public", "Private", "Out-of-pocket"]
    box_data = [
        df.loc[df["insurance_type"] == label, "cost_total_usd"].to_numpy()
        for label in insurance_labels
    ]
    # Handle both old and new Matplotlib APIs for boxplot tick labels.
    try:
        axes[2].boxplot(box_data, tick_labels=insurance_labels, patch_artist=True)
    except TypeError:
        axes[2].boxplot(box_data, labels=insurance_labels, patch_artist=True)
    axes[2].set_title("Cost by Insurance Type")
    axes[2].set_xlabel("Insurance")
    axes[2].set_ylabel("Cost (USD)")
    axes[2].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    plt.savefig("healthcare_synthetic_data_overview.png", dpi=150)
    backend = plt.get_backend().lower()
    if "agg" not in backend:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    generator = HealthcareDataGenerator(n_patients=1200, random_seed=42)
    dataset = generator.generate()

    print("Generated visit-level synthetic healthcare data")
    print(dataset.head())
    print(f"Total patients: {dataset['patient_id'].nunique()}")
    print(f"Total visits: {len(dataset)}")

    dataset.to_csv("healthcare_synthetic_data.csv", index=False)
    plot_dataset_overview(dataset)
    