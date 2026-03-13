# State of the Art in Synthetic Data Generation
There are many studies and methodologies in this area. Academia and industry have evolved from simple statistical sampling to deep learning models. The main approaches studied are:

- Statistical Models and Copulas: Gaussian copulas are used to model multivariate dependencies across columns. This helps preserve realistic relationships, such as higher age being associated with higher income or health risk.

- Generative Adversarial Networks (GANs): Research such as CTGAN (Conditional Tabular GAN) and TVAE is considered state of the art for generating tabular data that preserves distributions and correlations without copying original records.

- Established libraries: Studies based on the MIT SDV (Synthetic Data Vault) library explain how to evaluate mathematically whether synthetic data is realistic.

## Example scenario: Synthetic data generation for a patient dataset
The generated dataset contains **34 columns** covering demographic, visit, biometric, clinical, and administrative dimensions, allowing stress tests in healthcare systems and data analysis without compromising privacy (HIPAA/GDPR).

### Data Dictionary and Statistical Logic

#### 1. Demographic and Visit Data (Base Identification)
| Column | Type | Distribution / Logic | Description |
| :--- | :--- | :--- | :--- |
| `patient_id` | String | UUID v4 | Globally unique and non-repeating identifier. |
| `visit_id` | String | UUID v4 | Unique identifier for each medical visit. |
| `visit_number` | Int | Sequential count | Visit order within the same patient. |
| `visit_date` | Date | Uniform over year | Synthetic date assigned within the year window. |
| `visit_type` | Cat | Multinomial | Visit category (Routine, Follow-up, Urgent). |
| `specialty` | Cat | Multinomial | Clinical specialty assigned for the visit. |
| `age` | Int | **Gamma** ($\alpha=5, \beta=10$) | Models an adult population with few extreme elderly values (18-95). |
| `gender` | Cat | Bernoulli ($p=0.51$) | Realistic probability (51% female, 49% male). |
| `blood_type` | Cat | Multinomial | Distribution based on real population prevalence. |
| `marital_status` | Cat | Multinomial | Probabilistically conditioned on `age`. |
| `annual_income_usd` | Float | **Log-Normal** | Captures realistic salary skew (right tail). |

#### 2. Biometrics and Vital Signs (Strong Dependencies)
| Column | Type | Distribution / Logic | Description |
| :--- | :--- | :--- | :--- |
| `height_cm` | Float | **Normal** ($\mu_{m}=175, \mu_{f}=162$) | Differentiated by gender. |
| `weight_kg` | Float | Normal (height-related) | Based on height with Gaussian white noise. |
| `bmi` | Float | **Deterministic Formula** | Medical formula: $Weight / (Height/100)^2$. |
| `systolic_bp` | Int | Regression + Noise | $100 + (0.5 \times Age) + (1.2 \times BMI) + \epsilon$. |
| `diastolic_bp` | Int | Proportional | $0.65 \times Systolic + \epsilon$. |
| `heart_rate` | Int | **Normal** ($\mu=75, \sigma=12$) | Resting heart beats per minute. |

#### 3. Laboratory Markers (Clinical Complexity)
| Column | Type | Distribution / Logic | Description |
| :--- | :--- | :--- | :--- |
| `fasting_glucose` | Float | **Bimodal (Mixture)** | Two peaks: healthy (90 mg/dL) vs diabetic (150 mg/dL). |
| `total_cholesterol` | Float | Normal | Increases with `age` and `bmi`. |
| `hdl_cholesterol` | Float | Normal | "Good" cholesterol fraction. |
| `triglycerides` | Float | **Log-Normal** | Low values are common; critical spikes are rare. |
| `ldl_cholesterol` | Float | **Friedewald Formula** | $Total Cholesterol - HDL - (Triglycerides / 5)$. |
| `hemoglobin` | Float | Normal | Physiological ranges differentiated by gender. |
| `creatinine` | Float | Normal | Kidney health indicator. |
| `alt_enzyme` | Int | **Exponential** | Low normal levels with abrupt jumps in pathology. |

#### 4. Diagnosis and Lifestyle
| Column | Type | Distribution / Logic | Description |
| :--- | :--- | :--- | :--- |
| `smoker` | Bool | Bernoulli ($p=0.20$) | Smoking prevalence. |
| `weekly_exercise_hours` | Int | **Poisson** ($\lambda=2$) | Weekly physical activity hours count. |
| `diabetic` | Bool | Conditional Logic | `True` if `fasting_glucose` > 126 mg/dL. |
| `hypertensive` | Bool | Conditional Logic | `True` if `systolic_bp` > 140 mmHg. |
| `cardio_risk` | Cat | Logic Tree | Classification (Low/Medium/High) using multiple factors. |

#### 5. Management and Finance (Administrative)
| Column | Type | Distribution / Logic | Description |
| :--- | :--- | :--- | :--- |
| `hospitalized_days` | Int | **Exponential** | Short stays are frequent, long stays are rare. |
| `insurance_type` | Cat | Multinomial | Public, private, or self-pay. |
| `cost_total_usd` | Float | **Pareto (80/20)** | Long-tail distribution for medical costs. |
| `satisfaction` | Int | Multinomial (1-5) | Inversely proportional to `hospitalized_days`. |