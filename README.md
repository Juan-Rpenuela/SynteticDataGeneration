# Estado del arte con la generación de datos sintéticos
Hay muchísimos estudios y metodologías sobre esto. La academia y la industria han evolucionado desde el simple muestreo estadístico hasta modelos de Deep Learning. Los enfoques principales estudiados son:

- Modelos Estadísticos y Cópulas: Se usan Cópulas Gaussianas para modelar la dependencia multivariada entre múltiples columnas. Esto asegura que si la "Edad" sube, el "Salario" o el "Riesgo de Salud" suba de manera correlacionada.

- Redes Generativas Antagónicas (GANs): Estudios como CTGAN (Conditional Tabular GAN) o TVAE son el estado del arte para generar datos tabulares que conservan las distribuciones y correlaciones reales sin copiar los datos originales.

- Librerías establecidas: Estudios basados en la librería SDV (Synthetic Data Vault) del MIT detallan cómo evaluar matemáticamente si un dato "parece real".

## Escenario de ejemplo: Generación de datos sintéticos para un dataset de pacientes
 El dataset generado consta de **30 columnas** que cubren dimensiones demográficas, biométricas, clínicas y administrativas, permitiendo realizar pruebas de estrés en sistemas de salud y análisis de datos sin comprometer la privacidad (HIPAA/GDPR).

### 🛠️ Diccionario de Datos y Lógica Estadística

#### 1. Datos Demográficos (Identificación Base)
| Columna | Tipo | Distribución / Lógica | Descripción |
| :--- | :--- | :--- | :--- |
| `patient_id` | String | UUID v4 | Identificador único universal irrepetible. |
| `edad` | Int | **Gamma** ($\alpha=5, \beta=10$) | Modela una población adulta con pocos ancianos extremos (18-95). |
| `genero` | Cat | Bernoulli ($p=0.51$) | Probabilidad realista (51% Femenino, 49% Masculino). |
| `grupo_sanguineo` | Cat | Multinomial | Distribución basada en prevalencia poblacional real. |
| `estado_civil` | Cat | Multinomial | Condicionado probabilísticamente a la `edad`. |
| `ingreso_anual` | Float | **Log-Normal** | Refleja la asimetría salarial real (cola a la derecha). |

#### 2. Biometría y Signos Vitales (Dependencias Fuertes)
| Columna | Tipo | Distribución / Lógica | Descripción |
| :--- | :--- | :--- | :--- |
| `altura_cm` | Float | **Normal** ($\mu_{h}=175, \mu_{m}=162$) | Diferenciada por género. |
| `peso_kg` | Float | Normal (Relación Altura) | Basado en la altura + ruido blanco gaussiano. |
| `bmi` | Float | **Fórmula Determinista** | Cálculo médico: $Peso / (Altura/100)^2$. |
| `presion_sistolica` | Int | Regresión + Ruido | $100 + (0.5 \times Edad) + (1.2 \times BMI) + \epsilon$. |
| `presion_diastolica` | Int | Proporcional | $0.65 \times Sistolica + \epsilon$. |
| `frecuencia_card` | Int | **Normal** ($\mu=75, \sigma=12$) | Latidos por minuto en reposo. |



#### 3. Marcadores de Laboratorio (Complejidad Clínica)
| Columna | Tipo | Distribución / Lógica | Descripción |
| :--- | :--- | :--- | :--- |
| `glucosa_ayunas` | Float | **Bimodal (Mixture)** | Dos picos: Sanos (90 mg/dL) vs Diabéticos (150 mg/dL). |
| `colesterol_tot` | Float | Normal | Incrementa según `edad` y `bmi`. |
| `hdl_colesterol` | Float | Normal | Fracción de colesterol "bueno". |
| `trigliceridos` | Float | **Log-Normal** | Valores bajos comunes, pocos casos de picos críticos. |
| `ldl_colesterol` | Float | **Fórmula de Friedewald** | $Col.Total - HDL - (Trigliceridos / 5)$. |
| `hemoglobina` | Float | Normal | Rangos fisiológicos diferenciados por género. |
| `creatinina` | Float | Normal | Indicador de salud renal. |
| `alt_enzima` | Int | **Exponencial** | Niveles bajos normales, saltos bruscos en patologías. |

#### 4. Diagnósticos y Estilo de Vida
| Columna | Tipo | Distribución / Lógica | Descripción |
| :--- | :--- | :--- | :--- |
| `fumador` | Bool | Bernoulli ($p=0.20$) | Prevalencia de tabaquismo. |
| `ejercicio_sem` | Int | **Poisson** ($\lambda=2$) | Conteo de horas de actividad física semanal. |
| `diabetico` | Bool | Lógica Condicional | `True` si `glucosa_ayunas` > 126 mg/dL. |
| `hipertenso` | Bool | Lógica Condicional | `True` si `presion_sistolica` > 140 mmHg. |
| `riesgo_cardio` | Cat | Árbol Lógico | Clasificación (Bajo/Medio/Alto) según multifactores. |

#### 5. Gestión y Finanzas (Administrativo)
| Columna | Tipo | Distribución / Lógica | Descripción |
| :--- | :--- | :--- | :--- |
| `visitas_año` | Int | **Poisson** ($\lambda=1.5$) | Frecuencia de uso del servicio médico. |
| `dias_internado` | Int | **Exponencial** | Estancias cortas frecuentes, largas muy raras. |
| `tipo_seguro` | Cat | Multinomial | Público, Privado o Particular. |
| `costo_total_usd` | Float | **Pareto (80/20)** | Distribución de "cola larga" para costos médicos. |
| `satisfaccion` | Int | Multinomial (1-5) | Inversamente proporcional a `dias_internado`. |