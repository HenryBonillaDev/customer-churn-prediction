# Guion · Video de sustentación (≈ 4 min 30 s)

| Tiempo | Pantalla | Narración |
|---|---|---|
| 0:00 – 0:25 | Póster (encabezado) | Presentación del equipo y del proyecto: predicción de abandono de clientes en una operadora de telecomunicaciones, Tema 2 CRM & Retención. |
| 0:25 – 1:00 | Póster · situación problema | La empresa perdió el 26,5 % de sus 7.043 clientes en un trimestre y el principal motivo es la competencia. Como no puede ofrecer incentivos a todos, necesita saber a quién contactar primero. Pregunta orientadora. |
| 1:00 – 1:40 | Notebook · integración y calidad | Integración de cinco tablas en esquema estrella con validación de cardinalidad. Nulos estructurales recodificados. Exclusión de siete variables con fuga de información; ejemplo: *Satisfaction Score* separa perfectamente las clases. Seis variables derivadas dentro del pipeline. |
| 1:40 – 2:30 | Notebook · modelado y métricas | Tres familias: regresión logística (interpretable), LightGBM (interacciones no lineales) y MLP 64-32 (red neuronal). Búsqueda aleatoria con validación cruzada de 5 pliegues y umbral F1 con predicciones *out-of-fold*. Tabla de resultados: LightGBM AUC 0,915, mejor en PR-AUC, precisión y F1; ventaja consistente en el *bootstrap*. La MLP tiene el menor Brier. |
| 2:30 – 2:55 | Notebook · negocio | Curva de ganancia: el 20 % de mayor riesgo concentra cerca del 60 % del abandono. Beneficio simulado de la campaña y supuestos. |
| 2:55 – 4:05 | App Streamlit en vivo | **Simulador:** cargar un cliente de riesgo medio (p. ej. 3797-FKOGQ), leer las tres probabilidades frente a sus umbrales y el consenso. Cambiar el contrato a un año y mostrar la caída del riesgo; revisar la tabla de palancas. **Comparativa:** mover el umbral de la matriz de confusión y explicar el balance precisión/recall. **Lotes:** priorizar la cartera, ajustar la capacidad de la campaña y descargar el resultado. |
| 4:05 – 4:30 | Póster · conclusiones | LightGBM como modelo recomendado, regresión logística como alternativa explicable, la MLP no supera a los clásicos en datos tabulares de este tamaño. Acciones: migración temprana a contratos anuales, programa de referidos y revisión de la oferta de fibra óptica. Cierre con los enlaces. |

**Recomendaciones de grabación:** resolución 1080p, zoom del navegador al 90 % para que la app quepa completa, ventana del notebook con las salidas ya ejecutadas y cronómetro visible para respetar el rango de 3 a 5 minutos.
