import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from src.features import ADDON_SERVICES, RAW_INPUTS

ROOT = Path(__file__).parent
MODEL_NAMES = ["Regresión Logística", "LightGBM", "MLP"]
COLORS = {"Regresión Logística": "#257de0", "LightGBM": "#f47230", "MLP": "#00b894"}
COLOR_SCALE = alt.Scale(domain=MODEL_NAMES, range=list(COLORS.values()))

st.set_page_config(page_title="Churn Telco · Simulador de retención", page_icon="📉", layout="wide")


@st.cache_resource
def load_models():
    report = json.loads((ROOT / "models/report.json").read_text(encoding="utf-8"))
    return {n: joblib.load(ROOT / "models" / f"{f}.joblib") for n, f in report["model_files"].items()}


@st.cache_data
def load_artifacts():
    schema = json.loads((ROOT / "models/schema.json").read_text(encoding="utf-8"))
    report = json.loads((ROOT / "models/report.json").read_text(encoding="utf-8"))
    data = pd.read_csv(ROOT / "data/processed/telco_integrado.csv")
    test = pd.read_csv(ROOT / "data/processed/test_predicciones.csv")
    zips = (data.groupby("zip_code")
            .agg(city=("city", "first"), latitude=("latitude", "first"),
                 longitude=("longitude", "first"), population=("population", "first"))
            .sort_values("city"))
    return schema, report, data, test, zips


models = load_models()
schema, report, data, test, zips = load_artifacts()
thresholds = report["thresholds"]
BEST = report["best_model"]

LABELS = {
    "Yes": "Sí", "No": "No", "Female": "Femenino", "Male": "Masculino",
    "Month-to-Month": "Mes a mes", "One Year": "Un año", "Two Year": "Dos años",
    "Bank Withdrawal": "Débito bancario", "Credit Card": "Tarjeta de crédito", "Mailed Check": "Cheque por correo",
    "Fiber Optic": "Fibra óptica", "Cable": "Cable", "DSL": "DSL", "Sin internet": "Sin internet",
}
fmt = lambda v: LABELS.get(v, v)
SERVICE_LABELS = {
    "online_security": "Seguridad en línea", "online_backup": "Respaldo en línea",
    "device_protection_plan": "Protección de dispositivos", "premium_tech_support": "Soporte técnico premium",
    "streaming_tv": "Streaming TV", "streaming_movies": "Streaming películas",
    "streaming_music": "Streaming música", "unlimited_data": "Datos ilimitados",
}


def predict(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({n: m.predict_proba(df[RAW_INPUTS])[:, 1] for n, m in models.items()}, index=df.index)


def risk_level(p: float, thr: float) -> str:
    if p >= thr:
        return "Alto"
    return "Medio" if p >= thr * 0.6 else "Bajo"


def load_customer():
    cid = st.session_state.get("customer_pick")
    if not cid or cid == "—":
        return
    row = data.loc[data["customer_id"] == cid].iloc[0]
    for col in RAW_INPUTS:
        if col in ("latitude", "longitude", "population"):
            continue
        val = row[col]
        st.session_state[col] = val.item() if hasattr(val, "item") else val
    st.session_state["zip_code"] = int(row["zip_code"])
    st.session_state["auto_totals"] = False
    sync_ui()


def sync_ui():
    ss = st.session_state
    ss["paperless_billing_toggle"] = ss["paperless_billing"] == "Yes"
    ss["internet_type_ui"] = ss["internet_type"]
    for svc in ADDON_SERVICES:
        ss[f"{svc}_ui"] = ss[svc] == "Yes"


def defaults():
    base = data.loc[data["customer_id"] == data["customer_id"].iloc[0]].iloc[0]
    for col in RAW_INPUTS:
        if col in ("latitude", "longitude", "population") or col in st.session_state:
            continue
        val = base[col]
        st.session_state[col] = val.item() if hasattr(val, "item") else val
    st.session_state.setdefault("zip_code", int(base["zip_code"]))
    st.session_state.setdefault("auto_totals", True)
    if "internet_type_ui" not in st.session_state:
        sync_ui()


defaults()

st.title("Predicción de abandono de clientes · Telco")
st.caption("ACA 1 · Aprendizaje Automático & Redes Neuronales · Especialización en IA (CUN) — "
           "Regresión Logística, LightGBM y Red Neuronal MLP entrenados sobre la integración de 5 tablas IBM Telco Customer Churn.")

tab_sim, tab_cmp, tab_batch, tab_data = st.tabs(["Simulador", "Comparativa de modelos", "Scoring por lotes", "Datos"])

# ------------------------------------------------------------------ Simulador
with tab_sim:
    test_ids = test.sort_values(f"p_{BEST}", ascending=False)["customer_id"].tolist()
    c0, c1 = st.columns([2, 3])
    c0.selectbox("Cargar un cliente del conjunto de prueba (ordenados por riesgo)", ["—"] + test_ids,
                 key="customer_pick", on_change=load_customer)
    c1.markdown("<div style='height:1.9rem'></div>", unsafe_allow_html=True)
    c1.caption("Seleccione un cliente para precargar su perfil o edite libremente cualquier campo.")

    col_in, col_out = st.columns([1.15, 1], gap="large")

    with col_in:
        with st.expander("Perfil del cliente", expanded=True):
            a, b, c = st.columns(3)
            a.selectbox("Género", schema["categorical"]["gender"], format_func=fmt, key="gender")
            b.slider("Edad", 19, 80, key="age")
            c.selectbox("Casado(a)", ["No", "Yes"], format_func=fmt, key="married")
            a, b, c = st.columns(3)
            a.selectbox("Dependientes", ["No", "Yes"], format_func=fmt, key="dependents")
            b.number_input("N.º de dependientes", 0, 9, key="number_of_dependents",
                           disabled=st.session_state["dependents"] == "No")
            c.selectbox("Código postal", zips.index.tolist(), key="zip_code",
                        format_func=lambda z: f"{z} · {zips.loc[z, 'city']}")

        with st.expander("Relación comercial", expanded=True):
            a, b, c = st.columns(3)
            a.slider("Antigüedad (meses)", 1, 72, key="tenure_in_months")
            b.selectbox("Contrato", schema["categorical"]["contract"], format_func=fmt, key="contract")
            c.selectbox("Oferta vigente", schema["categorical"]["offer"], key="offer")
            a, b, c = st.columns(3)
            a.selectbox("Refirió a un amigo", ["No", "Yes"], format_func=fmt, key="referred_a_friend")
            b.number_input("N.º de referidos", 0, 11, key="number_of_referrals")
            c.selectbox("Método de pago", schema["categorical"]["payment_method"], format_func=fmt, key="payment_method")
            st.toggle("Facturación electrónica", key="paperless_billing_toggle")

        with st.expander("Servicios contratados", expanded=True):
            a, b, c = st.columns(3)
            a.selectbox("Telefonía", ["No", "Yes"], format_func=fmt, key="phone_service")
            phone = st.session_state["phone_service"] == "Yes"
            b.selectbox("Líneas múltiples", ["No", "Yes"], format_func=fmt, key="multiple_lines", disabled=not phone)
            c.number_input("Larga distancia prom. (USD/mes)", 0.0, 50.0, step=1.0, key="avg_monthly_long_distance_charges",
                           disabled=not phone)
            a, b, c = st.columns(3)
            a.selectbox("Internet", ["No", "Yes"], format_func=fmt, key="internet_service")
            web = st.session_state["internet_service"] == "Yes"
            types = ["Cable", "DSL", "Fiber Optic"] if web else ["Sin internet"]
            if st.session_state["internet_type_ui"] not in types:
                st.session_state["internet_type_ui"] = types[-1]
            b.selectbox("Tipo de internet", types, format_func=fmt, key="internet_type_ui")
            c.number_input("Descarga prom. (GB/mes)", 0, 85, key="avg_monthly_gb_download", disabled=not web)
            cols = st.columns(4)
            for i, svc in enumerate(ADDON_SERVICES):
                cols[i % 4].checkbox(SERVICE_LABELS[svc], key=f"{svc}_ui", disabled=not web)

        with st.expander("Facturación", expanded=True):
            a, b = st.columns(2)
            a.slider("Cargo mensual (USD)", 18.0, 119.0, step=0.05, key="monthly_charge")
            b.toggle("Calcular totales a partir del cargo y la antigüedad", key="auto_totals")
            auto = st.session_state["auto_totals"]
            a, b, c = st.columns(3)
            a.number_input("Cargos totales (USD)", 0.0, 10000.0, key="total_charges", disabled=auto)
            b.number_input("Larga distancia total (USD)", 0.0, 4000.0, key="total_long_distance_charges", disabled=auto)
            c.number_input("Ingreso total (USD)", 0.0, 13000.0, key="total_revenue", disabled=auto)
            a, b = st.columns(2)
            a.number_input("Reembolsos totales (USD)", 0.0, 50.0, key="total_refunds")
            b.number_input("Cargos por datos extra (USD)", 0, 150, key="total_extra_data_charges")

    ss = st.session_state
    z = zips.loc[ss["zip_code"]]
    customer = {c: ss[c] for c in RAW_INPUTS if c in ss}
    customer.update(latitude=z["latitude"], longitude=z["longitude"], population=z["population"],
                    paperless_billing="Yes" if ss["paperless_billing_toggle"] else "No",
                    internet_type=ss["internet_type_ui"] if web else "Sin internet")
    for svc in ADDON_SERVICES:
        customer[svc] = "Yes" if (web and ss[f"{svc}_ui"]) else "No"
    if not web:
        customer["avg_monthly_gb_download"] = 0
    if not phone:
        customer.update(multiple_lines="No", avg_monthly_long_distance_charges=0.0)
    if ss["dependents"] == "No":
        customer["number_of_dependents"] = 0
    if auto:
        t = customer["tenure_in_months"]
        customer["total_charges"] = round(customer["monthly_charge"] * t, 2)
        customer["total_long_distance_charges"] = round(customer["avg_monthly_long_distance_charges"] * t, 2)
        customer["total_revenue"] = round(customer["total_charges"] + customer["total_long_distance_charges"]
                                          + customer["total_extra_data_charges"] - customer["total_refunds"], 2)

    X = pd.DataFrame([customer])[RAW_INPUTS]
    probs = predict(X).iloc[0]

    with col_out:
        st.subheader("Probabilidad de abandono")
        cols = st.columns(3)
        for col, name in zip(cols, MODEL_NAMES):
            lvl = risk_level(probs[name], thresholds[name])
            col.metric(name + (" ★" if name == BEST else ""), f"{probs[name]:.1%}", f"Riesgo {lvl.lower()}",
                       delta_color={"Alto": "inverse", "Medio": "off", "Bajo": "normal"}[lvl])

        chart_df = pd.DataFrame({"Modelo": MODEL_NAMES, "Probabilidad": [probs[n] for n in MODEL_NAMES],
                                 "Umbral": [thresholds[n] for n in MODEL_NAMES]})
        bars = alt.Chart(chart_df).mark_bar(cornerRadiusEnd=4, height=22).encode(
            x=alt.X("Probabilidad:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title=None)),
            y=alt.Y("Modelo:N", sort=MODEL_NAMES, title=None),
            color=alt.Color("Modelo:N", scale=COLOR_SCALE, legend=None),
            tooltip=[alt.Tooltip("Modelo:N"), alt.Tooltip("Probabilidad:Q", format=".1%"), alt.Tooltip("Umbral:Q", format=".2f")])
        ticks = alt.Chart(chart_df).mark_tick(color="#191919", thickness=2, size=30).encode(
            x="Umbral:Q", y=alt.Y("Modelo:N", sort=MODEL_NAMES), tooltip=[alt.Tooltip("Umbral:Q", format=".2f")])
        st.altair_chart((bars + ticks).properties(height=150), width="stretch")
        st.caption("La marca negra indica el umbral de decisión de cada modelo (maximiza F1 en validación cruzada).")

        votes = sum(probs[n] >= thresholds[n] for n in MODEL_NAMES)
        msg = f"**{votes} de 3 modelos** clasifican al cliente como probable desertor."
        (st.error if votes >= 2 else st.warning if votes == 1 else st.success)(msg)

        st.subheader("Palancas de retención")
        st.caption(f"Efecto estimado por {BEST} al modificar una condición del cliente, manteniendo el resto constante.")
        scenarios = {"Situación actual": {}}
        if customer["contract"] == "Month-to-Month":
            scenarios["Migrar a contrato de un año"] = {"contract": "One Year"}
        if customer["contract"] != "Two Year":
            scenarios["Migrar a contrato de dos años"] = {"contract": "Two Year"}
        if web and customer["premium_tech_support"] == "No":
            scenarios["Agregar soporte técnico premium"] = {"premium_tech_support": "Yes"}
        if web and customer["online_security"] == "No":
            scenarios["Agregar seguridad en línea"] = {"online_security": "Yes"}
        scenarios["Descuento del 15 % en el cargo mensual"] = {"monthly_charge": customer["monthly_charge"] * 0.85}
        if customer["number_of_referrals"] < 2:
            scenarios["Lograr dos referidos"] = {"number_of_referrals": 2, "referred_a_friend": "Yes"}
        rows = []
        for label, change in scenarios.items():
            p = models[BEST].predict_proba(X.assign(**change))[:, 1][0]
            rows.append({"Escenario": label, "Probabilidad": p, "Cambio (pp)": (p - probs[BEST]) * 100})
        lever = pd.DataFrame(rows)
        st.dataframe(lever, hide_index=True, width="stretch",
                     column_config={"Probabilidad": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                                    "Cambio (pp)": st.column_config.NumberColumn(format="%+.1f")})

# ------------------------------------------------------------ Comparativa
with tab_cmp:
    m = pd.DataFrame(report["metrics"]).T.loc[MODEL_NAMES]
    ci = pd.DataFrame(report["auc_ci95"]).T.loc[MODEL_NAMES]
    m.insert(2, "IC95% AUC", [f"{a:.3f} – {b:.3f}" for a, b in ci.values])
    m.insert(0, "AUC CV (5-fold)", pd.Series(report["cv_auc"]))
    st.subheader("Métricas sobre el conjunto de prueba")
    st.caption(f"Entrenamiento: {report['n_train']:,} clientes · Prueba: {report['n_test']:,} clientes · "
               f"Matriz de diseño: {report['n_features']} columnas.")
    num_cols = [c for c in m.columns if c != "IC95% AUC"]
    st.dataframe(m.style.format({c: "{:.3f}" for c in num_cols})
                 .highlight_max(subset=["AUC CV (5-fold)", "ROC-AUC", "PR-AUC", "Accuracy", "Precision", "Recall", "F1"], color="#d8e8fa")
                 .highlight_min(subset=["Brier"], color="#d8e8fa"), width="stretch")

    curves_roc, curves_pr = [], []
    for n in MODEL_NAMES:
        fpr, tpr, _ = roc_curve(test["churn"], test[f"p_{n}"])
        curves_roc.append(pd.DataFrame({"FPR": fpr, "TPR": tpr, "Modelo": n}))
        pr, rc, _ = precision_recall_curve(test["churn"], test[f"p_{n}"])
        curves_pr.append(pd.DataFrame({"Recall": rc, "Precisión": pr, "Modelo": n}))
    roc_df, pr_df = pd.concat(curves_roc), pd.concat(curves_pr)

    sel = alt.selection_point(fields=["Modelo"], bind="legend")
    a, b = st.columns(2)
    roc = alt.Chart(roc_df).mark_line(strokeWidth=2).encode(
        x=alt.X("FPR:Q", title="Tasa de falsos positivos"), y=alt.Y("TPR:Q", title="Tasa de verdaderos positivos"),
        color=alt.Color("Modelo:N", scale=COLOR_SCALE, legend=alt.Legend(orient="bottom", title=None)),
        opacity=alt.condition(sel, alt.value(1), alt.value(0.15)),
        tooltip=["Modelo", alt.Tooltip("FPR:Q", format=".2f"), alt.Tooltip("TPR:Q", format=".2f")]).add_params(sel)
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="#999").encode(x="x", y="y")
    a.markdown("**Curva ROC**")
    a.altair_chart((diag + roc).properties(height=340), width="stretch")
    pr = alt.Chart(pr_df).mark_line(strokeWidth=2).encode(
        x=alt.X("Recall:Q"), y=alt.Y("Precisión:Q", scale=alt.Scale(domain=[0.2, 1])),
        color=alt.Color("Modelo:N", scale=COLOR_SCALE, legend=alt.Legend(orient="bottom", title=None)),
        opacity=alt.condition(sel, alt.value(1), alt.value(0.15)),
        tooltip=["Modelo", alt.Tooltip("Recall:Q", format=".2f"), alt.Tooltip("Precisión:Q", format=".2f")]).add_params(sel)
    b.markdown("**Curva Precisión–Recall**")
    b.altair_chart(pr.properties(height=340), width="stretch")

    st.subheader("Matriz de confusión con umbral ajustable")
    a, b = st.columns([1, 2])
    model_cm = a.radio("Modelo", MODEL_NAMES, index=MODEL_NAMES.index(BEST))
    thr = a.slider("Umbral de decisión", 0.05, 0.95, float(round(thresholds[model_cm], 2)), 0.01, key=f"thr_{model_cm}")
    pred = (test[f"p_{model_cm}"] >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(test["churn"], pred).ravel()
    a.metric("Precisión", f"{tp / max(tp + fp, 1):.1%}")
    a.metric("Recall", f"{tp / max(tp + fn, 1):.1%}")
    a.metric("Clientes a contactar", f"{tp + fp:,} ({(tp + fp) / len(test):.0%})")
    cm_df = pd.DataFrame({"Real": ["Permanece", "Permanece", "Abandona", "Abandona"],
                          "Predicción": ["Permanece", "Abandona", "Permanece", "Abandona"],
                          "n": [tn, fp, fn, tp]})
    base = alt.Chart(cm_df).encode(x=alt.X("Predicción:N", sort=["Permanece", "Abandona"]),
                                   y=alt.Y("Real:N", sort=["Permanece", "Abandona"]))
    heat = base.mark_rect(cornerRadius=4).encode(
        color=alt.Color("n:Q", scale=alt.Scale(range=["#f5f9fe", COLORS[model_cm]]), legend=None), tooltip=["Real", "Predicción", "n"])
    text = base.mark_text(fontSize=22, fontWeight="bold").encode(
        text="n:Q", color=alt.condition(alt.datum.n > cm_df["n"].max() * 0.5, alt.value("white"), alt.value("#191919")))
    b.altair_chart((heat + text).properties(height=300), width="stretch")

    st.subheader("Valor de negocio")
    a, b = st.columns([2, 1])
    gains = []
    for n in MODEL_NAMES:
        y = test.sort_values(f"p_{n}", ascending=False)["churn"].to_numpy()
        frac = np.arange(1, len(y) + 1) / len(y)
        gains.append(pd.DataFrame({"Contactados": frac, "Churn capturado": np.cumsum(y) / y.sum(), "Modelo": n}).iloc[::7])
    gains = pd.concat(gains)
    g = alt.Chart(gains).mark_line(strokeWidth=2).encode(
        x=alt.X("Contactados:Q", axis=alt.Axis(format="%"), title="Fracción de clientes contactados"),
        y=alt.Y("Churn capturado:Q", axis=alt.Axis(format="%")),
        color=alt.Color("Modelo:N", scale=COLOR_SCALE, legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Modelo", alt.Tooltip("Contactados:Q", format=".0%"), alt.Tooltip("Churn capturado:Q", format=".1%")])
    rand = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="#999").encode(x="x", y="y")
    a.markdown("**Curva de ganancia acumulada**")
    a.altair_chart((rand + g).properties(height=300), width="stretch")
    bus = pd.DataFrame(report["business"]).T.loc[MODEL_NAMES]
    b.markdown("**Campaña simulada**")
    b.dataframe(bus.style.format({"churn capturado top 20%": "{:.1%}", "lift top 20%": "{:.2f}x",
                                  "beneficio máximo (USD)": "${:,.0f}", "% base a contactar": "{:.1%}"}),
                width="stretch")
    ca = report["campaign_assumptions"]
    b.caption(f"Supuestos: costo por contacto USD {ca['cost']}, éxito de retención {ca['success']:.0%}, "
              f"valor retenido = {ca['months']} meses de cargo mensual.")

    st.subheader("Importancia por permutación")
    imp = pd.DataFrame(report["permutation_importance"]).T.reset_index(names="Variable").melt(
        "Variable", var_name="Modelo", value_name="Caída de AUC")
    order = pd.DataFrame(report["permutation_importance"]).T.mean(axis=1).sort_values(ascending=False).index.tolist()
    st.altair_chart(alt.Chart(imp).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("Variable:N", sort=order, title=None), yOffset=alt.YOffset("Modelo:N", sort=MODEL_NAMES),
        x=alt.X("Caída de AUC:Q", title="Caída media de ROC-AUC al permutar"),
        color=alt.Color("Modelo:N", scale=COLOR_SCALE, legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Variable", "Modelo", alt.Tooltip("Caída de AUC:Q", format=".4f")]).properties(height=520),
        width="stretch")

# --------------------------------------------------------------- Lotes
with tab_batch:
    st.subheader("Puntuación de una cartera de clientes")
    st.caption("Cargue un CSV con las columnas de la plantilla. Se calcula la probabilidad de abandono con los tres modelos "
               "y se prioriza la cartera según el modelo seleccionado.")
    template = test[["customer_id", *RAW_INPUTS]].head(20)
    a, b, c = st.columns([2, 1, 1])
    file = a.file_uploader("Archivo CSV", type="csv")
    b.download_button("Descargar plantilla", template.to_csv(index=False).encode("utf-8"), "plantilla_clientes.csv", "text/csv")
    use_sample = c.toggle("Usar conjunto de prueba", value=file is None)

    batch = pd.read_csv(file) if file is not None and not use_sample else test[["customer_id", *RAW_INPUTS]].copy()
    missing = [c for c in RAW_INPUTS if c not in batch.columns]
    if missing:
        st.error(f"Faltan columnas: {', '.join(missing)}")
    else:
        rank_model = st.radio("Priorizar con", MODEL_NAMES, index=MODEL_NAMES.index(BEST), horizontal=True)
        scores = predict(batch)
        out = pd.concat([batch[["customer_id"]] if "customer_id" in batch else pd.DataFrame(index=batch.index),
                         batch[["contract", "tenure_in_months", "monthly_charge"]],
                         scores.add_prefix("p_")], axis=1)
        out["riesgo"] = [risk_level(p, thresholds[rank_model]) for p in scores[rank_model]]
        out = out.sort_values(f"p_{rank_model}", ascending=False)
        out["contract"] = out["contract"].map(fmt)
        out = out.rename(columns={"customer_id": "Cliente", "contract": "Contrato", "tenure_in_months": "Antigüedad (meses)",
                                  "monthly_charge": "Cargo mensual (USD)", "riesgo": "Riesgo"})
        k = len(out) if len(out) <= 10 else st.slider("Capacidad de la campaña (clientes a contactar)", 10, len(out), min(200, len(out)), 10)
        a, b, c = st.columns(3)
        a.metric("Clientes evaluados", f"{len(out):,}")
        b.metric("Riesgo alto", f"{(out['Riesgo'] == 'Alto').sum():,}")
        c.metric("Ingreso mensual en riesgo (top k)", f"${out.head(k)['Cargo mensual (USD)'].sum():,.0f}")
        st.dataframe(out.head(k), hide_index=True, width="stretch",
                     column_config={f"p_{n}": st.column_config.ProgressColumn(n, format="percent", min_value=0, max_value=1)
                                    for n in MODEL_NAMES})
        st.download_button("Descargar resultados", out.to_csv(index=False).encode("utf-8"), "scoring_churn.csv", "text/csv")

# ---------------------------------------------------------------- Datos
with tab_data:
    st.subheader("Dataset integrado")
    a, b, c, d = st.columns(4)
    a.metric("Clientes", f"{len(data):,}")
    b.metric("Tasa de churn", f"{data['churn'].mean():.1%}")
    c.metric("Fuentes integradas", "5 tablas")
    d.metric("Códigos postales", f"{data['zip_code'].nunique():,}")

    dim = st.selectbox("Analizar tasa de churn por", ["contract", "internet_type", "offer", "payment_method",
                                                      "number_of_referrals", "tenure_in_months"],
                       format_func=lambda c: {"contract": "Tipo de contrato", "internet_type": "Tipo de internet",
                                              "offer": "Oferta", "payment_method": "Método de pago",
                                              "number_of_referrals": "N.º de referidos",
                                              "tenure_in_months": "Antigüedad (meses, agrupada)"}[c])
    src = data.copy()
    if dim == "tenure_in_months":
        src[dim] = pd.cut(src[dim], [0, 6, 12, 24, 48, 72], labels=["0–6", "7–12", "13–24", "25–48", "49–72"]).astype(str)
    if dim == "number_of_referrals":
        src[dim] = src[dim].clip(upper=5).astype(str).replace("5", "5+")
    agg = src.groupby(dim).agg(tasa=("churn", "mean"), clientes=("churn", "size")).reset_index()
    agg[dim] = agg[dim].map(lambda v: fmt(v) if isinstance(v, str) else v)
    st.altair_chart(alt.Chart(agg).mark_bar(cornerRadiusEnd=4, color="#257de0", size=48).encode(
        x=alt.X(f"{dim}:N", title=None, sort=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("tasa:Q", axis=alt.Axis(format="%"), title="Tasa de churn"),
        tooltip=[alt.Tooltip(f"{dim}:N", title="Grupo"), alt.Tooltip("tasa:Q", format=".1%", title="Tasa"),
                 alt.Tooltip("clientes:Q", title="Clientes")]).properties(height=320), width="stretch")

    st.markdown("**Muestra del dataset integrado** (sin variables con fuga de información)")
    st.dataframe(data.head(200), hide_index=True, width="stretch")
