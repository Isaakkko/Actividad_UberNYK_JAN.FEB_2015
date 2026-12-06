# Actividad_UberNYK_JAN.FEB_2015

**MobilityIQ | Segmentación y predicción de perfiles operativos de Uber (Nueva York, enero-febrero 2015)**

Se realiza un análisis exploratorio, un preprocesamiento automatizado mediante un pipeline orientado a objetos (POO) y modelos de clustering (K-Means y jerárquico) para el descubrimiento de patrones en la actividad operativa de las bases de despacho de Uber, con el fin de darles una interpretación y valor estratégico. *MobilityIQ* es una empresa ficticia de consultoría usada como caso de estudio.

Componentes principales del proyecto:

**Pipeline POO:** Arquitectura modular y reutilizable para la exploración, limpieza, transformación, modelado y persistencia, integrada en `main.py`.

**Análisis Exploratorio (EDA):** Estadísticas descriptivas y visualizaciones para comprender las distribuciones de los 354 registros del dataset.

**Minería de Datos y Modelado:** Comparación de 216 configuraciones de clustering para identificar perfiles operativos y asignar nuevas observaciones a ellos mediante un modelo persistido.

#### **Comprensión del negocio**

El objetivo central de esta fase es traducir la necesidad de entender la operación diaria de una plataforma de movilidad urbana en metas concretas de Minería de Datos y en un plan de trabajo.

**1.Determinar los objetivos del negocio:**

- **Problema a resolver:** Las plataformas de movilidad generan información diaria sobre vehículos activos y viajes realizados, pero analizar estos registros individualmente dificulta identificar patrones y diferencias en el comportamiento operativo.

- **Objetivo general:** Identificar perfiles de actividad operativa en las bases de despacho de Uber para contribuir a la planificación de recursos y a la toma de decisiones.

- **Preguntas del negocio:**

  1. ¿Qué patrones operativos existen entre las bases de despacho?
  2. ¿Qué relación existe entre los vehículos activos y los viajes realizados?
  3. ¿Cuáles bases presentan mayores niveles de viajes por vehículo activo?
  4. ¿Existen diferencias operativas entre días laborales y fines de semana?
  5. ¿Es posible identificar perfiles operativos y asignar nuevas observaciones a estos?
  6. ¿Cómo pueden aprovecharse los resultados para mejorar la planificación de recursos?

- **Cómo medir el éxito:** El proyecto es exitoso si permite identificar perfiles operativos diferenciados e interpretables y generar recomendaciones fundamentadas en los datos.

**2.Valoración de la Situación:**

- **Datos disponibles:** 354 registros y 4 variables de 6 bases de despacho. No hay categorías previamente definidas, por lo que se propone aprendizaje no supervisado.

- **Recursos:** Python, Pandas, NumPy, Scikit-learn y herramientas de visualización; PyCharm como entorno de desarrollo y GitHub para el control de versiones.

- **Alcance y limitaciones:** Se limita a las seis bases durante enero y febrero de 2015. No incluye información de conductores o pasajeros, ingresos, costos, rutas ni pronósticos de series temporales. Los resultados no se pueden generalizar directamente a la operación actual de Uber.

**3.Determinar los Objetivos de Data Mining:**

**Clustering:** Desarrollar un modelo de clusterización mediante un pipeline automatizado basado en POO, que permita identificar, evaluar y predecir la pertenencia de nuevas observaciones a diferentes perfiles operativos. Se evalúan con Silhouette, Davies-Bouldin y Calinski-Harabasz.

**4.Realizar el Plan del Proyecto:**

- **Comprensión de los datos:** Descripción, exploración y verificación de calidad.
- **Preparación de los datos:** Limpieza, transformación, selección de características y escalamiento.
- **Modelado:** Aplicación y comparación de K-Means y clusterización jerárquica.
- **Evaluación:** Análisis de métricas e interpretación de los conglomerados.
- **Implementación:** Integración del pipeline, predicción y documentación.

**5.Costo-Beneficio:**

- **Costos:** Principalmente tiempo de desarrollo y recursos computacionales. Se usan herramientas de código abierto.

- **Beneficios:** Comprensión de los patrones operativos, automatización del procesamiento e información útil para la planificación de recursos.

**6.Riesgos y planes de contingencia:**

- **Riesgo 1: Cantidad limitada de datos**

**Plan de Contingencia:** Seleccionar técnicas adecuadas al tamaño del dataset.

- **Riesgo 2: Diferencias de escala y alta correlación entre variables**

**Plan de Contingencia:** Evaluar métodos de escalamiento y analizar la selección e ingeniería de características.

- **Riesgo 3: Conglomerados poco diferenciados**

**Plan de Contingencia:** Comparar algoritmos y configuraciones.

- **Riesgo 4: Pérdida de datos originales**

**Plan de Contingencia:** Separar los datos originales (`DATA/RAW`) de los procesados (`DATA/PROCESSED`).

#### **Comprensión de los Datos**

**1.Recolectar los Datos Iniciales:** Archivo `CL_Uber-Jan-Feb-FOIL.csv`, proporcionado como parte del proyecto académico de Minería de Datos II, con registros históricos de la actividad operativa de Uber en Nueva York.

Formato y ubicación: Archivo CSV ubicado en `DATA/RAW/`, que luego de la limpieza correspondiente genera `DATA/PROCESSED/Uber_Procesado.csv`.

**2.Descripción de los Datos:** 354 filas y 4 columnas (8 columnas tras el procesamiento). Cada registro es la actividad diaria de una base de despacho. Periodo: enero y febrero de 2015 (59 días), con 59 registros por cada una de las 6 bases (B02512, B02598, B02617, B02682, B02764 y B02765).

**1. dispatching_base_number (Texto / Categórico):** Identificador de la base de despacho.

**2. date (Fecha):** Fecha del registro operativo.

**3. active_vehicles (Numérico):** Cantidad de vehículos activos.

**4. trips (Numérico):** Cantidad de viajes realizados.

**3.Exploración de los Datos (EDA):**

- **Estadísticas:**

| Indicador | Vehículos activos | Viajes |
| --- | --- | --- |
| Media | 1.307,44 | 11.667,32 |
| Mediana | 1.077 | 9.601 |
| Mínimo | 112 | 629 |
| Máximo | 4.395 | 45.858 |
| Atípicos (RIC) | 55 (15,54 %) | 35 (9,89 %) |

- **Hallazgos:**

  **Correlación:** La correlación de Pearson entre vehículos y viajes es de 0,9805, una relación lineal positiva muy fuerte, sin demostrar causalidad.

  **Distribuciones:** Presentan asimetría hacia valores altos.

  **Bases:** B02764 destaca por su volumen y B02512 por su menor escala.

  **Periodos:** Febrero muestra un promedio de viajes superior al de enero y los fines de semana una mayor razón de viajes por vehículo. Son patrones descriptivos y no demuestran estacionalidad anual.

**4.Verificar la Calidad de los Datos:**

Los 354 registros no presentan nulos, duplicados exactos ni combinaciones repetidas de base y fecha. No se detectaron fechas inválidas, cantidades negativas, no enteras o vehículos activos iguales a cero. Los valores atípicos se conservaron porque pueden representar operaciones legítimas de gran volumen.

#### **Preparación de los Datos**

**1.Seleccionar y limpiar:** Se conservaron los 354 registros. La clase `Preprocesamiento` normaliza espacios y códigos de base, verifica columnas obligatorias y valida cantidades y fechas. No fue necesario imputar valores ni eliminar registros.

**2.Construir variables:**

- **trips_per_vehicle:** Viajes divididos entre vehículos activos.
- **day_of_week:** Día de la semana.
- **is_weekend:** 1 para sábado o domingo; 0 en otro caso.
- **month:** Mes en formato año-mes.

**3.Formatear:** La fecha se convirtió a tipo temporal (formato ISO) y el resultado se guardó en `DATA/PROCESSED/Uber_Procesado.csv`, en unidades originales.

**4.Escalamiento y partición:** División 80/20 estratificada por base y con semilla 42 (283 registros de entrenamiento y 71 de prueba). Se compararon `StandardScaler` y `RobustScaler`, ajustando cada uno exclusivamente con el conjunto de entrenamiento.

#### **Modelado**

**1.Escenarios de variables:**

- **A:** `active_vehicles`, `trips`
- **B:** `active_vehicles`, `trips_per_vehicle`
- **C:** `trips`, `trips_per_vehicle`

**2.Algoritmos:** K-Means y clusterización jerárquica aglomerativa (distancia euclidiana). Se evaluaron 54 configuraciones de K-Means y 162 jerárquicas (enlaces Ward, complete y average), con K entre 2 y 10, usando silueta, Davies-Bouldin, Calinski-Harabasz, método del codo y dendrogramas.

**3.Modelo seleccionado:** K-Means, escenario A, `RobustScaler` y K = 3. Aunque K = 2 maximiza la silueta, tres grupos distinguen operaciones pequeñas e intermedias, conservan al menos 46 registros por grupo y son compatibles con el método del codo. K-Means además permite asignar nuevas observaciones mediante centroides, algo que el método jerárquico utilizado no ofrece de forma nativa.

#### **Evaluación**

| Métrica | Entrenamiento | Prueba |
| --- | --- | --- |
| Registros | 283 | 71 |
| Silueta | 0,7237 | 0,6880 |
| Davies-Bouldin | 0,3148 | 0,3665 |
| Calinski-Harabasz | 2.246,13 | 466,47 |

Las métricas son internas y no representan exactitud supervisada.

**Perfiles operativos obtenidos (promedios en entrenamiento):**

| Perfil | Vehículos medios | Viajes medios | Viajes por vehículo | Bases predominantes |
| --- | --- | --- | --- | --- |
| Operación focalizada | 296 | 2.301 | 7,46 | B02512, B02765 |
| Operación dinámica | 1.192 | 11.002 | 9,19 | B02598, B02617, B02682 |
| Operación intensiva | 3.743 | 33.171 | 8,82 | B02764 |

**Respuestas a las preguntas del negocio:**

- **Patrones entre bases:** Los perfiles agrupan jornadas, no bases como categorías fijas.
- **Vehículos y viajes:** Relación positiva muy fuerte (r = 0,9805).
- **Viajes por vehículo:** B02682 (9,16), B02598 (9,13) y B02617 (9,02) lideran; B02512 (7,07) tiene el menor promedio.
- **Fines de semana vs. días laborables:** 9,4 frente a 8,2 viajes por vehículo, con menos vehículos activos y más viajes en fines de semana.
- **Perfiles y nuevas observaciones:** Sí es posible, con el modelo persistido.
- **Planificación de recursos:** Adaptar el seguimiento y la capacidad a cada perfil y revisar la disponibilidad de vehículos en fines de semana. Estas propuestas requieren validación con datos adicionales.

#### **Implementación**

El prototipo reproducible usa las clases `EDA`, `Preprocesamiento`, `PreparacionModelado`, `KMeans`, `ClusteringJerarquico` y `ModeloFinal`. `main.py` integra validación, transformación, entrenamiento del modelo seleccionado, evaluación, predicción y persistencia en `MODELOS/modelo_final.joblib`. La experimentación jerárquica permanece en los notebooks.

Ejemplo de predicción:

| Vehículos activos | Viajes | Perfil asignado |
| --- | --- | --- |
| 300 | 2.300 | Operación focalizada |
| 1.200 | 11.000 | Operación dinámica |
| 3.700 | 33.000 | Operación intensiva |

**Estructura del repositorio:**

| Directorio | Función |
| --- | --- |
| `CLASES/` | Clases de Python (arquitectura POO) |
| `CLUSTERING/` | Notebooks de análisis y modelado (01 a 06 y `MobilityIQ.ipynb`) |
| `CRISP-DM/` | Informe original con las seis fases |
| `DATA/RAW/` | Dataset original |
| `DATA/PROCESSED/` | Datos limpios y transformados |
| `EXPOSICION/` | Material de presentación |
| `MODELOS/` | Modelo y escalador persistidos |
| `main.py` | Ejecución automatizada del pipeline |
| `requirements.txt` | Dependencias |

**Instalación y uso (Windows):**

```bash
git clone https://github.com/Isaakkko/Actividad_UberNYK_JAN.FEB_2015.git
cd Actividad_UberNYK_JAN.FEB_2015
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```
