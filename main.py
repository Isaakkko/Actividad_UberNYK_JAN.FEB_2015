"""MobilityIQ | Pipeline operativo reproducible."""
from pathlib import Path
import joblib
import pandas as pd

from CLASES.EDA import EDA
from CLASES.Preprocesamiento import Preprocesamiento
from CLASES.PreparacionModelado import PreparacionModelado
from CLASES.KMeans import KMeans
from CLASES.ModeloFinal import ModeloFinal

RAIZ = Path(__file__).resolve().parent
RAW = RAIZ / 'DATA/RAW/CL_Uber-Jan-Feb-FOIL.csv'
PROCESADO = RAIZ / 'DATA/PROCESSED/Uber_Procesado.csv'
MODELO = RAIZ / 'MODELOS/modelo_final.joblib'
CLAVE = ('A', 'RobustScaler', 3)
SEMILLA = 42


def seccion(titulo):
    print(f'\n{"=" * 65}\n{titulo}\n{"=" * 65}')


def main():
    seccion('MobilityIQ | 1. Exploración y calidad de datos')
    eda = EDA(RAW)
    eda.cargar_datos()
    print(eda.resumen_calidad())
    print(eda.validar_fechas())
    print(eda.validar_consistencia())
    print(eda.describir_datos())

    seccion('2. Preprocesamiento')
    pre = Preprocesamiento(RAW)
    pre.ejecutar_pipeline(PROCESADO)

    seccion('3. Preparación para el modelado')
    prep = PreparacionModelado(PROCESADO)
    prep.cargar_datos()
    print(prep.dividir_datos(test_size=0.2, random_state=SEMILLA))
    prep.preparar_escenario(*CLAVE[:2])
    print(prep.resumen_configuraciones().to_string(index=False))

    seccion('4. Entrenamiento del modelo seleccionado')
    km = KMeans(prep.configuraciones, random_state=SEMILLA)
    km.ejecutar_pipeline([CLAVE[2]])
    final = ModeloFinal(km, prep, CLAVE)
    print('Configuración:', CLAVE)
    print(final.perfiles('entrenamiento'))

    seccion('5. Evaluación y perfiles de prueba')
    print(final.evaluar().to_string(index=False))
    print(final.perfiles('prueba'))
    print(final.distribucion_bases('prueba'))

    seccion('6. Predicción de perfiles operativos')
    ejemplos = pd.DataFrame({'active_vehicles': [300, 1200, 3700],
                             'trips': [2300, 11000, 33000]})
    predicciones = final.predecir(ejemplos)
    print(predicciones.to_string(index=False))

    seccion('7. Persistencia y comprobación')
    ruta = final.guardar(MODELO)
    recuperado = joblib.load(ruta)
    if not predicciones.equals(ModeloFinal.predecir_guardado(recuperado, ejemplos)):
        raise RuntimeError('Las predicciones recuperadas no coinciden.')
    print(f'Modelo guardado y verificado: {ruta}')
    print('Pipeline MobilityIQ completado correctamente.')
    return final


if __name__ == '__main__':
    main()
