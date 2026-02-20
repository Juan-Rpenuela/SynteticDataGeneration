import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import uuid


class HealcareDataGenerator:

    """Generate synthetic healthcare data for testing and development purposes."""
    def __init__(self,n_rows: int = 1000, random_seed: int = 42):
        self.n_rows = n_rows
        self.np_random = np.random.default_rng(random_seed)

    def _generate_keys(self) -> list:
        """Generate unique patient IDs."""
        return [str(uuid.uuid4()) for _ in range(self.n_rows)]
    
    def _generate_demographics(self) -> pd.DataFrame:
        """1. Datos Demográficos"""
        gen_ids = self._generate_keys()
        # edad: Gamma (alpha=5, scale=10) -> range ~18-95
        # Ajustamos para asegurar rango adulto: Gamma + 18 y clipeamos
        ages = self.np_random.gamma(shape=5, scale=10, size=self.n_rows)
        ages = np.clip(ages, 18, 95).astype(int)
        
        # genero: Bernoulli (p=0.51 para Mujer)
        genders = self.np_random.choice(['F', 'M'], size=self.n_rows, p=[0.51, 0.49])
        
        # grupo_sanguineo: Multinomial (prevalencias aprox.)
        blood_types = ['O+', 'A+', 'B+', 'AB+', 'O-', 'A-', 'B-', 'AB-']
        blood_probs = [0.37, 0.34, 0.10, 0.04, 0.06, 0.06, 0.02, 0.01]
        # Normalizar por si acaso
        blood_probs = np.array(blood_probs) / np.sum(blood_probs)
        blood_groups = self.np_random.choice(blood_types, size=self.n_rows, p=blood_probs)
        
        # estado_civil: Condicionado a la edad (simplificación)
        # Probabilidades base que varían según edad sería complejo, usaremos distribución fija por ahora
        civil_status_opts = ['Soltero', 'Casado', 'Divorciado', 'Viudo']
        civil_status = self.np_random.choice(civil_status_opts, size=self.n_rows, p=[0.3, 0.5, 0.15, 0.05])
        
        # ingreso_anual: Log-Normal
        # Media logarítmica y sigma para obtener valores realistas (ej. media 50k)
        annual_income = self.np_random.lognormal(mean=10.8, sigma=0.6, size=self.n_rows)
        
        return pd.DataFrame({
            'patient_id': gen_ids,
            'edad': ages,
            'genero': genders,
            'grupo_sanguineo': blood_groups,
            'estado_civil': civil_status,
            'ingreso_anual': np.round(annual_income, 2)
        })

    def _generate_biometrics(self, df_demo: pd.DataFrame) -> pd.DataFrame:
        """2. Biometría y Signos Vitales"""
        n = self.n_rows
        
        # altura_cm: Normal diferenciada por género
        heights = np.zeros(n)
        mask_f = df_demo['genero'] == 'F'
        mask_m = df_demo['genero'] == 'M'
        
        heights[mask_f] = self.np_random.normal(162, 6, size=mask_f.sum())
        heights[mask_m] = self.np_random.normal(175, 7, size=mask_m.sum())
        
        # peso_kg: Relación con altura + ruido
        # IMC promedio ~25, Peso = IMC * (Altura/100)^2
        # Añadimos ruido para variar la complexión
        base_bmi = self.np_random.normal(25, 4, size=n) 
        weights = base_bmi * (heights/100)**2
        
        # bmi: Cálculo determinista
        bmi = weights / ((heights/100)**2)
        
        # frecuencia_card: Normal
        heart_rate = self.np_random.normal(75, 12, size=n).astype(int)
        
        # presion_sistolica: Regresión + Ruido
        noise = self.np_random.normal(0, 10, size=n)
        sys_bp = 100 + (0.5 * df_demo['edad']) + (1.2 * bmi) + noise
        
        # presion_diastolica: Proporcional
        dias_bp = (0.65 * sys_bp) + self.np_random.normal(0, 5, size=n)
        
        return pd.DataFrame({
            'altura_cm': np.round(heights, 1),
            'peso_kg': np.round(weights, 1),
            'bmi': np.round(bmi, 2),
            'presion_sistolica': sys_bp.astype(int),
            'presion_diastolica': dias_bp.astype(int),
            'frecuencia_card': heart_rate
        })

    def _generate_labs(self, df_demo: pd.DataFrame, df_bio: pd.DataFrame) -> pd.DataFrame:
        """3. Marcadores de Laboratorio"""
        n = self.n_rows
        
        # glucosa_ayunas: Bimodal
        # 70% sanos (media 90), 30% diabéticos/pre (media 150)
        is_diabetic_group = self.np_random.random(n) < 0.3
        glucose = np.where(
            is_diabetic_group,
            self.np_random.normal(150, 20, size=n),
            self.np_random.normal(90, 10, size=n)
        )
        
        # colesterol_tot: Aumenta con edad y BMI
        chol_base = 150 + (0.5 * df_demo['edad']) + (1.5 * df_bio['bmi'])
        cholesterol = chol_base + self.np_random.normal(0, 15, size=n)
        
        # hdl_colesterol: Normal
        hdl = self.np_random.normal(50, 10, size=n)
        
        # trigliceridos: Log-Normal
        triglycerides = self.np_random.lognormal(mean=4.8, sigma=0.4, size=n)
        
        # ldl_colesterol: Friedewald Formula
        ldl = cholesterol - hdl - (triglycerides / 5)
        
        # hemoglobina: Diferenciada por género
        hemoglobin = np.zeros(n)
        mask_f = df_demo['genero'] == 'F'
        mask_m = df_demo['genero'] == 'M'
        hemoglobin[mask_f] = self.np_random.normal(13.5, 1.0, size=mask_f.sum())
        hemoglobin[mask_m] = self.np_random.normal(15.0, 1.0, size=mask_m.sum())
        
        # creatinina: Normal
        creatinine = self.np_random.normal(1.0, 0.2, size=n)
        
        # alt_enzima: Exponencial (valores bajos comunes)
        alt = self.np_random.exponential(scale=20, size=n) + 10  # Base line + exp
        
        return pd.DataFrame({
            'glucosa_ayunas': np.round(glucose, 1),
            'colesterol_tot': np.round(cholesterol, 1),
            'hdl_colesterol': np.round(hdl, 1),
            'trigliceridos': np.round(triglycerides, 1),
            'ldl_colesterol': np.round(ldl, 1),
            'hemoglobina': np.round(hemoglobin, 1),
            'creatinina': np.round(creatinine, 2),
            'alt_enzima': alt.astype(int)
        })

    def _generate_lifestyle_diagnosis(self, df_merged: pd.DataFrame) -> pd.DataFrame:
        """4. Diagnósticos y Estilo de Vida"""
        n = self.n_rows
        
        # fumador: Bernoulli p=0.20
        smoker = self.np_random.choice([True, False], size=n, p=[0.20, 0.80])
        
        # ejercicio_sem: Poisson lambda=2
        exercise = self.np_random.poisson(lam=2, size=n)
        
        # Diagnósticos calculados
        diabetic = df_merged['glucosa_ayunas'] > 126
        hypertensive = df_merged['presion_sistolica'] > 140
        
        # Riesgo cardio: Lógica simple basada en factores
        # Alto: (Fumador Y Hipertenso) O (Diabetico Y BMI>30)
        risk_score = (
            (smoker.astype(int) * 2) + 
            (hypertensive.astype(int) * 2) + 
            (diabetic.astype(int) * 2) +
            ((df_merged['bmi'] > 30).astype(int)) +
            ((df_merged['edad'] > 60).astype(int))
        )
        
        cardio_risk = []
        for score in risk_score:
            if score >= 4:
                cardio_risk.append('Alto')
            elif score >= 2:
                cardio_risk.append('Medio')
            else:
                cardio_risk.append('Bajo')
                
        return pd.DataFrame({
            'fumador': smoker,
            'ejercicio_sem': exercise,
            'diabetico': diabetic,
            'hipertenso': hypertensive,
            'riesgo_cardio': cardio_risk
        })

    def _generate_admin_finance(self, df_merged: pd.DataFrame) -> pd.DataFrame:
        """5. Gestión y Finanzas"""
        n = self.n_rows
        
        # visitas_año: Poisson lambda=1.5 (+ ajuste por riesgo)
        # Personas con alto riesgo van más al médico
        base_visits = self.np_random.poisson(lam=1.5, size=n)
        risk_visit_add = np.where(df_merged['riesgo_cardio'] == 'Alto', 2, 0)
        visits = base_visits + risk_visit_add
        
        # dias_internado: Exponencial
        hospital_days = self.np_random.exponential(scale=1.0, size=n).astype(int)
        
        # tipo_seguro
        insurance_types = ['Público', 'Privado', 'Particular']
        insurance = self.np_random.choice(insurance_types, size=n, p=[0.6, 0.3, 0.1])
        
        # costo_total_usd: Pareto (cola larga)
        # shape=3 -> Pareto distribution
        costs = (self.np_random.pareto(a=3, size=n) + 1) * 500
        # Ajustar costo por días internado y visitas
        costs += (hospital_days * 1000) + (visits * 100)
        
        # satisfaccion: Inversamente proporcional a días internado y costo
        # Base 5, restamos puntos por eventos negativos
        sat = 5 - (hospital_days * 0.1) - (np.log1p(costs) * 0.1) + self.np_random.normal(0, 0.5, size=n)
        satisfaction = np.clip(np.round(sat), 1, 5).astype(int)
        
        return pd.DataFrame({
            'visitas_año': visits,
            'dias_internado': hospital_days,
            'tipo_seguro': insurance,
            'costo_total_usd': np.round(costs, 2),
            'satisfaccion': satisfaction
        })

    def generate(self) -> pd.DataFrame:
        """Orchestrate the generation of the full dataset."""
        df_demo = self._generate_demographics()
        df_bio = self._generate_biometrics(df_demo)
        df_labs = self._generate_labs(df_demo, df_bio)
        
        # Merge temporal para calcular dependencias de diagnóstico
        df_partial = pd.concat([df_demo, df_bio, df_labs], axis=1)
        
        df_lifestyle = self._generate_lifestyle_diagnosis(df_partial)
        
        # Merge con estilo de vida para calcular finanzas (por riesgo cardio)
        df_partial_2 = pd.concat([df_partial, df_lifestyle], axis=1)
        
        df_admin = self._generate_admin_finance(df_partial_2)
        
        # Dataset final
        final_df = pd.concat([df_partial_2, df_admin], axis=1)
        return final_df

if __name__ == "__main__":
    generator = HealcareDataGenerator(n_rows=2000)
    df = generator.generate()
    print(df.head())
    print(df.describe())

    df.to_csv("healthcare_synthetic_data.csv", index=False)
    