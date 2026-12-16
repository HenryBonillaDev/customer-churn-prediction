# Predicción de abandono de clientes (churn) · Telco

**Proyecto Integrador ACA N° 1 — Aprendizaje Automático & Redes Neuronales**
Especialización en Inteligencia Artificial · Escuela de Ingeniería · CUN · Docente: Hamilton Rivera Flor
Pilar temático: **Tema 2 — CRM & Retención**

Comparación de tres modelos de clasificación (Regresión Logística, LightGBM y red neuronal MLP) para anticipar el abandono de clientes de una operadora de telecomunicaciones, a partir de la integración de cinco tablas del modelo de datos *IBM Telco Customer Churn (11.1.3+)*. Los modelos se despliegan en una aplicación Streamlit para simular escenarios de retención y priorizar campañas.

| Entregable | Ubicación |
|---|---|
| Notebook reproducible | `notebooks/ACA1_Churn_Telco.ipynb` |
| Aplicación Streamlit | `app.py`, `requirements.txt`, `src/`, `models/` |
| Póster académico | `poster/Poster_ACA1_Churn_Telco.pdf` |
| Guion del video de sustentación | `GUION_VIDEO.md` |

## Resultados (conjunto de prueba, n = 1.409)

| Modelo | ROC-AUC (IC 95 %) | PR-AUC | Precisión | Recall | F1 |
|---|---|---|---|---|---|
| Regresión Logística | 0,908 (0,892–0,925) | 0,778 | 0,648 | 0,791 | 0,712 |
| **LightGBM** | **0,915 (0,900–0,930)** | **0,802** | **0,690** | 0,754 | **0,720** |
| MLP (64-32) | 0,902 (0,886–0,919) | 0,755 | 0,661 | 0,759 | 0,707 |

Contactar al 20 % de clientes con mayor riesgo según LightGBM captura cerca del 60 % del abandono real (*lift* ≈ 3×).

## Estructura

```
├── app.py                      Aplicación Streamlit
├── requirements.txt            Dependencias de la aplicación
├── requirements-dev.txt        Dependencias adicionales del notebook
├── src/features.py             Integración, limpieza e ingeniería de características
├── data/
│   ├── raw/                    5 tablas fuente (xlsx)
│   └── processed/              Dataset integrado y predicciones de prueba
├── models/                     Pipelines entrenados (joblib), esquema y reporte de métricas
├── notebooks/                  Notebook del proyecto
├── assets/                     Figuras y capturas de la aplicación
└── poster/                     Póster (PDF), fuente HTML y script de generación
```

## Ejecución local

Requiere Python 3.11 o superior.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
streamlit run app.py
```

Para reentrenar los modelos, ejecute el notebook completo desde `notebooks/`; regenera `models/` y `data/processed/`.

## Despliegue en Streamlit Community Cloud

1. Publique este repositorio en GitHub.
2. En [share.streamlit.io](https://share.streamlit.io) cree una app apuntando a `app.py` (rama `main`) y seleccione Python 3.12 en *Advanced settings*.
3. Actualice los enlaces en `poster/config.json` y regenere el póster con `python poster/build_poster.py` (requiere Playwright con Chromium).

## Datos

IBM Cognos Analytics. (2019). *Telco Customer Churn (11.1.3+)* [Conjunto de datos]. IBM Sample Data Sets. Compañía ficticia con 7.043 clientes de California en el tercer trimestre.
