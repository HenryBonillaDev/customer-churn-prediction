import ast
import base64
import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import qrcode
import qrcode.image.svg
from PIL import Image
from sklearn.metrics import roc_curve

HERE = Path(__file__).parent
ROOT = HERE.parent
cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
rep = json.loads((ROOT / "models/report.json").read_text(encoding="utf-8"))
test = pd.read_csv(ROOT / "data/processed/test_predicciones.csv")
NAMES = ["Regresión Logística", "LightGBM", "MLP"]
COLORS = {"Regresión Logística": "#257de0", "LightGBM": "#f47230", "MLP": "#00b894"}

plt.rcParams.update({"font.family": "Fira Sans", "font.size": 13, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#999999", "axes.grid": True,
                     "grid.color": "#e6e6e6", "axes.titleweight": "bold", "axes.titlesize": 15})


def fig_uri(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def img_uri(path, crop_h=None):
    im = Image.open(path).convert("RGB")
    if crop_h:
        im = im.crop((0, 0, im.width, min(crop_h, im.height)))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def qr_svg(url):
    img = qrcode.make(url, image_factory=qrcode.image.svg.SvgPathImage, box_size=10, border=1)
    return img.to_string(encoding="unicode")


m = pd.DataFrame(rep["metrics"]).T.loc[NAMES]

fig, ax = plt.subplots(figsize=(6.2, 4.6))
for n in NAMES:
    fpr, tpr, _ = roc_curve(test["churn"], test[f"p_{n}"])
    ax.plot(fpr, tpr, color=COLORS[n], lw=2.4, label=f"{n}  AUC {m.loc[n, 'ROC-AUC']:.3f}")
ax.plot([0, 1], [0, 1], ls="--", color="#999", lw=1)
ax.set_xlabel("Tasa de falsos positivos"); ax.set_ylabel("Tasa de verdaderos positivos")
ax.set_title("Curva ROC · conjunto de prueba", loc="left")
ax.legend(frameon=False, loc="lower right", fontsize=12)
roc_png = fig_uri(fig)

fig, ax = plt.subplots(figsize=(6.2, 4.6))
cols = ["ROC-AUC", "PR-AUC", "Precision", "Recall", "F1"]
x = np.arange(len(cols)); w = 0.26
for i, n in enumerate(NAMES):
    ax.bar(x + (i - 1) * w, m.loc[n, cols], w - 0.03, color=COLORS[n], label=n)
ax.set_xticks(x, cols); ax.set_ylim(0.5, 1.0); ax.grid(axis="x", visible=False)
ax.set_title("Métricas en prueba", loc="left")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=12)
bars_png = fig_uri(fig)

fig, ax = plt.subplots(figsize=(6.2, 3.5))
for n in NAMES:
    y = test.sort_values(f"p_{n}", ascending=False)["churn"].to_numpy()
    ax.plot(np.arange(1, len(y) + 1) / len(y), np.cumsum(y) / y.sum(), color=COLORS[n], lw=2.4, label=n)
ax.plot([0, 1], [0, 1], ls="--", color="#999", lw=1, label="Aleatorio")
ax.axvline(0.2, color="#666", ls=":", lw=1.2)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_xlabel("Clientes contactados (ordenados por riesgo)"); ax.set_ylabel("Churn capturado")
ax.set_title("Curva de ganancia acumulada", loc="left")
ax.legend(frameon=False, loc="lower right", fontsize=12)
gain_png = fig_uri(fig)

imp = pd.DataFrame(rep["permutation_importance"]).T[NAMES]
top = imp.mean(axis=1).sort_values(ascending=False).head(6)
labels = {"tenure_in_months": "Antigüedad", "contract": "Tipo de contrato", "number_of_referrals": "N.º de referidos",
          "monthly_charge": "Cargo mensual", "total_charges": "Cargos totales", "dependents": "Dependientes",
          "total_revenue": "Ingreso total", "referred_a_friend": "Refirió a un amigo", "age": "Edad",
          "number_of_dependents": "N.º dependientes", "married": "Estado civil", "payment_method": "Método de pago"}
drivers = "".join(f"<li><span>{labels.get(k, k)}</span><b style='width:{v / top.max() * 100:.0f}%'></b></li>" for k, v in top.items())

best = rep["best_model"]
bus = rep["business"][best]
ci = rep["auc_ci95"]
rows = "".join(
    f"<tr class='{'best' if n == best else ''}'><td><i style='background:{COLORS[n]}'></i>{n}</td>"
    f"<td>{m.loc[n, 'ROC-AUC']:.3f}<small>{ci[n]['IC95% inf']:.3f}–{ci[n]['IC95% sup']:.3f}</small></td>"
    f"<td>{m.loc[n, 'PR-AUC']:.3f}</td><td>{m.loc[n, 'Precision']:.3f}</td><td>{m.loc[n, 'Recall']:.3f}</td>"
    f"<td>{m.loc[n, 'F1']:.3f}</td><td>{m.loc[n, 'Brier']:.3f}</td></tr>" for n in NAMES)

bp = rep["best_params"]
mlp_layers = bp["MLP"]["model__hidden_layer_sizes"]
mlp_layers = " → ".join(str(v) for v in (mlp_layers if isinstance(mlp_layers, (list, tuple)) else ast.literal_eval(mlp_layers)))

links = "".join(
    f"<div class='link'><div class='qr'>{qr_svg(url)}</div><div><b>{label}</b><span>{url}</span></div></div>"
    for label, url in cfg["links"].items())
team = "".join(f"<li>{n}</li>" for n in cfg["integrantes"])

shot_sim = img_uri(ROOT / "assets/app_simulador.png")
shot_cmp = img_uri(ROOT / "assets/app_comparativa.png", crop_h=1840)

html = f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><title>Póster ACA 1 · Churn Telco</title>
<style>
@page {{ size: 594mm 841mm; margin: 0; }}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
:root {{ --ink:#191919; --ink2:#555; --line:#e2e2e2; --blue:#257de0; --orange:#f47230; --aqua:#00b894; --navy:#10233f; --soft:#f4f7fb; }}
body {{ width:594mm; height:841mm; font-family:'Fira Sans',sans-serif; color:var(--ink); font-size:23px; line-height:1.38; background:white; position:relative; }}
header {{ background:var(--navy); color:white; padding:58px 70px 46px; display:grid; grid-template-columns:1fr 520px; gap:50px; }}
.kicker {{ font-family:'DM Sans'; letter-spacing:.14em; text-transform:uppercase; font-size:21px; color:#9fc3ef; font-weight:600; }}
h1 {{ font-family:'DM Sans'; font-size:64px; line-height:1.06; font-weight:700; margin:14px 0 16px; letter-spacing:-.01em; }}
h1 em {{ font-style:normal; color:#ffb48a; }}
.sub {{ font-size:27px; color:#d5e2f3; max-width:1500px; }}
.team {{ border-left:3px solid #ffb48a; padding-left:30px; align-self:center; font-size:22px; color:#d5e2f3; }}
.team h4 {{ color:white; font-size:20px; letter-spacing:.1em; text-transform:uppercase; margin-bottom:8px; }}
.team ul {{ list-style:none; margin-bottom:18px; }} .team li {{ color:white; font-size:24px; font-weight:500; }}
.flow {{ display:grid; grid-template-columns:repeat(5,1fr); gap:0; margin:38px 70px 0; }}
.step {{ position:relative; background:var(--soft); padding:22px 26px 22px 52px; clip-path:polygon(0 0,calc(100% - 30px) 0,100% 50%,calc(100% - 30px) 100%,0 100%,30px 50%); margin-right:-14px; }}
.step:first-child {{ clip-path:polygon(0 0,calc(100% - 30px) 0,100% 50%,calc(100% - 30px) 100%,0 100%); padding-left:30px; }}
.step b {{ display:block; font-family:'DM Sans'; font-size:25px; color:var(--navy); }}
.step span {{ font-size:19px; color:var(--ink2); display:block; line-height:1.3; margin-top:4px; }}
.step .n {{ font-family:'DM Sans'; font-weight:700; color:var(--blue); font-size:19px; letter-spacing:.08em; }}
main {{ display:grid; grid-template-columns:1fr 1.06fr 1fr; gap:50px; padding:38px 70px 0; }}
section {{ margin-bottom:34px; }}
h2 {{ font-family:'DM Sans'; font-size:33px; color:var(--navy); margin-bottom:14px; display:flex; align-items:center; gap:14px; }}
h2::before {{ content:''; width:10px; height:32px; background:var(--orange); border-radius:2px; }}
p + p {{ margin-top:10px; }}
.q {{ background:var(--soft); border-left:5px solid var(--blue); padding:18px 22px; margin-top:14px; font-style:italic; color:#233; font-size:22px; }}
ul.b {{ padding-left:26px; }} ul.b li {{ margin:6px 0; }} ul.b li::marker {{ color:var(--orange); }}
.kpis {{ display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin:14px 0 6px; }}
.kpi {{ background:var(--soft); border-radius:10px; padding:16px 18px; }}
.kpi b {{ font-family:'DM Sans'; font-size:42px; color:var(--navy); display:block; line-height:1.05; }}
.kpi span {{ font-size:18px; color:var(--ink2); }}
.models {{ display:grid; gap:14px; }}
.model {{ border:1.5px solid var(--line); border-radius:12px; padding:16px 20px 16px 24px; position:relative; }}
.model::before {{ content:''; position:absolute; left:0; top:12px; bottom:12px; width:6px; border-radius:0 4px 4px 0; background:var(--c); }}
.model b {{ font-family:'DM Sans'; font-size:26px; }} .model .tag {{ font-size:17px; color:var(--ink2); margin-left:10px; text-transform:uppercase; letter-spacing:.08em; }}
.model p {{ font-size:20px; margin-top:4px; }} .model code {{ font-family:'DejaVu Sans Mono'; font-size:16px; color:#334; background:#f2f2f2; padding:1px 6px; border-radius:4px; }}
table {{ width:100%; border-collapse:collapse; font-size:19px; margin-top:6px; }}
th {{ text-align:right; font-weight:600; color:var(--ink2); padding:8px 6px; border-bottom:2px solid var(--navy); font-size:17px; }}
th:first-child, td:first-child {{ text-align:left; }}
td {{ text-align:right; padding:10px 6px; border-bottom:1px solid var(--line); font-variant-numeric:tabular-nums; }}
td small {{ display:block; font-size:14px; color:var(--ink2); }}
td i {{ display:inline-block; width:14px; height:14px; border-radius:3px; margin-right:8px; vertical-align:-1px; }}
tr.best td {{ background:#fff3ec; font-weight:600; }}
.charts {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:14px; }}
img.full {{ width:100%; display:block; }}
.shot {{ border:1.5px solid var(--line); border-radius:10px; overflow:hidden; box-shadow:0 6px 20px rgba(16,35,63,.08); }}
.cap {{ font-size:17px; color:var(--ink2); margin:6px 0 16px; }}
.drivers {{ list-style:none; }} .drivers li {{ display:grid; grid-template-columns:230px 1fr; align-items:center; gap:12px; margin:7px 0; font-size:20px; }}
.drivers b {{ height:18px; background:var(--orange); border-radius:0 4px 4px 0; display:block; }}
.concl li {{ margin:9px 0; font-size:21.5px; }}
.links {{ display:grid; grid-template-columns:repeat(3,1fr); gap:14px; }}
.link {{ display:flex; flex-direction:column; align-items:center; text-align:center; gap:10px; background:var(--soft); border-radius:12px; padding:16px 12px; }}
.link .qr svg {{ width:150px; height:150px; display:block; background:white; }}
.link b {{ font-family:'DM Sans'; font-size:20px; display:block; color:var(--navy); }} .link span {{ font-size:14px; color:var(--ink2); word-break:break-all; }}
footer {{ position:absolute; bottom:0; left:0; right:0; padding:20px 70px; border-top:1px solid var(--line); font-size:16px; color:var(--ink2); display:flex; justify-content:space-between; }}
svg text {{ font-family:'Fira Sans'; }}
</style></head><body>
<header>
  <div>
    <div class="kicker">Proyecto Integrador ACA N° 1 · Aprendizaje Automático &amp; Redes Neuronales · Tema 2: CRM &amp; Retención</div>
    <h1>Predicción de abandono de clientes en telecomunicaciones:<br><em>3 modelos comparados</em> y simulador de retención</h1>
    <div class="sub">Integración de 5 fuentes del modelo IBM Telco Customer Churn · Regresión Logística, LightGBM y red neuronal MLP · Despliegue interactivo en Streamlit</div>
  </div>
  <div class="team">
    <h4>Integrantes</h4><ul>{team}</ul>
    <h4>Docente</h4><ul><li>{cfg['docente']}</li></ul>
    <div>Especialización en Inteligencia Artificial · Escuela de Ingeniería · CUN</div>
  </div>
</header>

<div class="flow">
  <div class="step"><span class="n">PASO 1</span><b>Integración &amp; EDA</b><span>5 tablas · 7.043 clientes · llaves validadas 1:1 y m:1</span></div>
  <div class="step"><span class="n">PASO 2</span><b>Limpieza &amp; features</b><span>Nulos estructurales · control de fuga · 6 variables derivadas</span></div>
  <div class="step"><span class="n">PASO 3</span><b>Modelado (3 ML)</b><span>RandomizedSearchCV · CV estratificada 5-fold · AUC</span></div>
  <div class="step"><span class="n">PASO 4</span><b>Métricas &amp; evaluación</b><span>Umbral F1 OOF · bootstrap IC95 % · lectura de negocio</span></div>
  <div class="step"><span class="n">PASO 5</span><b>App Streamlit</b><span>Simulador · palancas de retención · scoring por lotes</span></div>
</div>

<main>
<div>
  <section>
    <h2>Situación problema</h2>
    <p>Una operadora con <b>7.043 clientes</b> de telefonía e internet en California perdió el <b>26,5 %</b> de su base en un trimestre; la competencia es el principal motivo declarado. Con presupuesto de retención limitado, la empresa necesita priorizar a quién contactar.</p>
    <div class="q">¿Qué tan bien anticipan el abandono un modelo lineal, un ensamble de árboles y una red neuronal a partir del CRM integrado, y cuál equilibra mejor desempeño, interpretabilidad y valor comercial?</div>
  </section>
  <section>
    <h2>Objetivo</h2>
    <p>Construir y comparar tres clasificadores de <i>churn</i> sobre datos multi-tabla y desplegarlos en una aplicación interactiva que permita simular escenarios de retención y priorizar campañas.</p>
  </section>
  <section>
    <h2>Arquitectura de datos</h2>
    <svg viewBox="0 0 680 430" width="100%">
      <defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="#8a97a8"/></marker></defs>
      <g stroke="#8a97a8" stroke-width="2.5" fill="none">
        <line x1="340" y1="215" x2="140" y2="78"/><line x1="340" y1="215" x2="540" y2="78"/>
        <line x1="340" y1="215" x2="140" y2="352"/>
      </g>
      <g font-size="15" fill="#555" text-anchor="middle">
        <text x="200" y="160" text-anchor="end">1:1 · Customer ID</text><text x="480" y="160" text-anchor="start">1:1 · Customer ID</text>
        <text x="200" y="285" text-anchor="end">1:1 · Customer ID</text><text x="339" y="344" fill="#c25a22">m:1 · Zip Code</text>
      </g>
      <rect x="225" y="165" width="230" height="100" rx="12" fill="#10233f"/>
      <text x="340" y="205" fill="white" font-size="25" font-weight="700" text-anchor="middle">services</text>
      <text x="340" y="233" fill="#c9d8ec" font-size="16" text-anchor="middle">hechos · 28 variables</text>
      <text x="340" y="252" fill="#c9d8ec" font-size="16" text-anchor="middle">contrato, servicios, cargos</text>
      <g font-size="21" font-weight="700" fill="#10233f" text-anchor="middle">
        <rect x="20" y="30" width="240" height="88" rx="12" fill="#eaf2fd" stroke="#257de0" stroke-width="2"/><text x="140" y="68">demographics</text>
        <rect x="420" y="30" width="240" height="88" rx="12" fill="#eaf2fd" stroke="#257de0" stroke-width="2"/><text x="540" y="68">status</text>
        <rect x="20" y="312" width="240" height="88" rx="12" fill="#eaf2fd" stroke="#257de0" stroke-width="2"/><text x="140" y="350">location</text>
        <rect x="420" y="312" width="240" height="88" rx="12" fill="#fff3ec" stroke="#f47230" stroke-width="2"/><text x="540" y="350">population</text>
      </g>
      <g font-size="15" fill="#555" text-anchor="middle">
        <text x="140" y="94">edad, estado civil, dependientes</text><text x="540" y="94">variable objetivo churn</text>
        <text x="140" y="376">código postal, coordenadas</text><text x="540" y="376">1.671 códigos postales</text>
      </g>
      <path d="M260 356 L 418 356" stroke="#f47230" stroke-width="2.5" stroke-dasharray="7 5" marker-end="url(#a)"/>
    </svg>
    <p class="cap">Esquema en estrella: 7.043 × 46 tras la integración, sin pérdida de registros.</p>
  </section>
  <section>
    <h2>Calidad y preparación de datos</h2>
    <ul class="b">
      <li><b>Nulos estructurales</b> (55 % <code>offer</code>, 22 % <code>internet_type</code>) recodificados como categoría explícita.</li>
      <li><b>Fuga de información controlada:</b> se excluyen 7 campos post-evento; <i>Satisfaction Score</i> separa perfectamente las clases.</li>
      <li><b>Ingeniería de características:</b> servicios adicionales, cargo por servicio, cargo promedio histórico, riesgo temprano (mes a mes y ≤ 12 meses), ingreso mensual promedio, log-población.</li>
      <li><b>Pipeline único</b> (features → imputación → escalado / one-hot): 35 variables → 69 columnas; idéntico en entrenamiento e inferencia.</li>
      <li>Partición estratificada 80/20: 5.634 entrenamiento · 1.409 prueba.</li>
    </ul>
  </section>
  <section>
    <h2>Factores de abandono</h2>
    <ul class="drivers">{drivers}</ul>
    <p class="cap">Importancia por permutación (caída media de AUC, promedio de los 3 modelos).</p>
  </section>
</div>

<div>
  <section>
    <h2>Modelos de Machine Learning</h2>
    <div class="models">
      <div class="model" style="--c:#257de0"><b>Regresión Logística</b><span class="tag">Lineal clásico</span>
        <p>Línea base interpretable; regularización elastic-net y ponderación de clases. <code>C={bp['Regresión Logística']['model__C']:.2f}</code> <code>l1_ratio={bp['Regresión Logística']['model__l1_ratio']}</code></p></div>
      <div class="model" style="--c:#f47230"><b>LightGBM</b><span class="tag">Ensamble · boosting</span>
        <p>Árboles secuenciales que capturan interacciones no lineales (contrato × antigüedad × servicio). <code>{bp['LightGBM']['model__n_estimators']} árboles</code> <code>{bp['LightGBM']['model__num_leaves']} hojas</code> <code>lr={bp['LightGBM']['model__learning_rate']:.3f}</code></p></div>
      <div class="model" style="--c:#00b894"><b>Red neuronal MLP</b><span class="tag">Deep learning tabular</span>
        <p>69 entradas → {mlp_layers} → 1 (sigmoide); ReLU, Adam, L2 y early stopping. <code>α={bp['MLP']['model__alpha']:.4f}</code> <code>batch={bp['MLP']['model__batch_size']}</code></p></div>
    </div>
    <p class="cap" style="margin-top:10px">Hiperparámetros por RandomizedSearchCV (5-fold, ROC-AUC); umbral de decisión optimizado para F1 con predicciones out-of-fold.</p>
  </section>
  <section>
    <h2>Comparativa de evaluación</h2>
    <table><tr><th>Modelo</th><th>ROC-AUC (IC95%)</th><th>PR-AUC</th><th>Precisión</th><th>Recall</th><th>F1</th><th>Brier</th></tr>{rows}</table>
    <div class="charts"><img class="full" src="{roc_png}"><img class="full" src="{bars_png}"></div>
    <p class="cap"><b>{best}</b> lidera en AUC, PR-AUC, precisión y F1, y supera a la regresión logística en el 97 % de 1.000 remuestreos bootstrap; la MLP ofrece las probabilidades mejor calibradas (menor Brier).</p>
  </section>
  <section>
    <h2>Valor de negocio</h2>
    <div class="kpis">
      <div class="kpi"><b>{bus['churn capturado top 20%']:.0%}</b><span>del churn capturado contactando al 20 % de mayor riesgo</span></div>
      <div class="kpi"><b>{bus['lift top 20%']:.1f}×</b><span>lift frente a una selección aleatoria</span></div>
      <div class="kpi"><b>${bus['beneficio máximo (USD)'] / 1000:.0f} mil</b><span>beneficio neto simulado (1.409 clientes)</span></div>
    </div>
    <img class="full" src="{gain_png}">
    <p class="cap">Supuestos: USD 50 por contacto, 30 % de éxito, valor retenido = 12 meses de cargo.</p>
  </section>
</div>

<div>
  <section>
    <h2>Aplicación Streamlit</h2>
    <div class="shot"><img class="full" src="{shot_sim}"></div>
    <p class="cap">Simulador: probabilidad por modelo frente a su umbral, consenso y palancas de retención (p. ej. migrar a contrato anual reduce el riesgo de este cliente de 67 % a 9 %).</p>
    <div class="shot"><img class="full" src="{shot_cmp}"></div>
    <p class="cap">Comparativa interactiva: métricas, curvas ROC/PR, matriz de confusión con umbral ajustable y scoring por lotes con descarga.</p>
  </section>
  <section class="concl">
    <h2>Conclusiones</h2>
    <ul class="b">
      <li><b>LightGBM es el modelo recomendado</b> (AUC {m.loc[best, 'ROC-AUC']:.3f}); la ventaja sobre la regresión logística es pequeña pero consistente.</li>
      <li>La <b>regresión logística</b> queda a menos de 0,01 de AUC y es la opción más explicable para el área comercial.</li>
      <li>La <b>MLP</b> no supera a los modelos clásicos con ~5.600 registros tabulares, pero produce probabilidades mejor calibradas.</li>
      <li>El perfil crítico: cliente nuevo, contrato mes a mes, sin referidos y tarifa alta frente a los servicios recibidos.</li>
      <li>Acciones: migración temprana a contratos anuales, programa de referidos y revisión de la propuesta de valor de fibra óptica.</li>
    </ul>
  </section>
  <section>
    <h2>Enlaces</h2>
    <div class="links">{links}</div>
  </section>
</div>
</main>
<footer><span>Datos: IBM Cognos Analytics. (2019). <i>Telco Customer Churn (11.1.3+)</i> [Conjunto de datos]. IBM Sample Data Sets.</span><span>Python · pandas · scikit-learn · LightGBM · Streamlit</span></footer>
</body></html>"""

out_html = HERE / "poster.html"
out_html.write_text(html, encoding="utf-8")

from pathlib import Path
from playwright.sync_api import sync_playwright

CHROME = "/usr/bin/google-chrome"
with sync_playwright() as p:
    b = p.chromium.launch(**({"executable_path": CHROME} if Path(CHROME).exists() else {}))
    pg = b.new_page()
    pg.goto(out_html.resolve().as_uri(), wait_until="networkidle")
    pg.wait_for_timeout(800)
    overflow = pg.evaluate("document.documentElement.scrollHeight - document.body.getBoundingClientRect().height")
    pg.pdf(path=str(HERE / "Poster_ACA1_Churn_Telco.pdf"), prefer_css_page_size=True, print_background=True)
    pg.set_viewport_size({"width": 2245, "height": 3179})
    pg.screenshot(path=str(HERE / "poster_preview.png"), full_page=True)
    print("altura contenido vs página (px):", pg.evaluate("document.querySelector('main').getBoundingClientRect().bottom"), "/ 3179")
    b.close()
