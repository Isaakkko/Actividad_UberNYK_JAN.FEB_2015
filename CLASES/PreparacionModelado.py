from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split


class PreparacionModelado:
    """Selección de características y escalamiento sin fuga de información."""

    ESCENARIOS = {
        'A': ['active_vehicles', 'trips'],
        'B': ['active_vehicles', 'trips_per_vehicle'],
        'C': ['trips', 'trips_per_vehicle'],
    }
    ESCALADORES = {'StandardScaler': StandardScaler, 'RobustScaler': RobustScaler}

    def __init__(self, ruta_csv):
        self.ruta_csv = Path(ruta_csv)
        self.df = None
        self.entrenamiento = None
        self.prueba = None
        self.configuraciones = {}

    def cargar_datos(self):
        self.df = pd.read_csv(self.ruta_csv, parse_dates=['date'])
        columnas = ['dispatching_base_number', 'date', 'active_vehicles', 'trips', 'trips_per_vehicle']
        faltantes = set(columnas) - set(self.df.columns)
        if faltantes:
            raise ValueError(f'Columnas faltantes: {sorted(faltantes)}')
        if self.df.empty or self.df[columnas].isna().any().any():
            raise ValueError('Dataset vacío o con valores faltantes.')
        for c in columnas[2:]:
            self.df[c] = pd.to_numeric(self.df[c], errors='raise')
        if not np.isfinite(self.df[columnas[2:]].to_numpy()).all():
            raise ValueError('Características no finitas.')
        if self.df.duplicated(columnas[:2]).any():
            raise ValueError('Duplicidades base-fecha.')
        self.entrenamiento = self.prueba = None
        self.configuraciones = {}
        return self.df.head()

    def analizar_caracteristicas(self):
        return self.df[['active_vehicles', 'trips', 'trips_per_vehicle']].describe().T

    def correlaciones(self):
        return self.df[['active_vehicles', 'trips', 'trips_per_vehicle']].corr()

    def dividir_datos(self, test_size=0.2, random_state=42):
        # Misma partición para todas las configuraciones; conservar representación de bases.
        self.entrenamiento, self.prueba = train_test_split(
            self.df, test_size=test_size, random_state=random_state,
            stratify=self.df['dispatching_base_number'])
        self.configuraciones = {}
        return pd.DataFrame({'entrenamiento': self.entrenamiento['dispatching_base_number'].value_counts(),
                             'prueba': self.prueba['dispatching_base_number'].value_counts()})

    def preparar_escenario(self, escenario, escalador):
        if self.entrenamiento is None:
            raise ValueError('Primero divida los datos.')
        columnas = self.ESCENARIOS[escenario]
        scaler = self.ESCALADORES[escalador]()
        # Ajustar únicamente con entrenamiento; transformar prueba sin reajustar.
        X_train = pd.DataFrame(scaler.fit_transform(self.entrenamiento[columnas]),
                               columns=columnas, index=self.entrenamiento.index)
        X_test = pd.DataFrame(scaler.transform(self.prueba[columnas]),
                              columns=columnas, index=self.prueba.index)
        resultado = {'columnas': columnas.copy(), 'escalador': scaler,
                     'X_train': X_train, 'X_test': X_test}
        self.configuraciones[(escenario, escalador)] = resultado
        return resultado

    def preparar_todos(self):
        for escenario in self.ESCENARIOS:
            for escalador in self.ESCALADORES:
                self.preparar_escenario(escenario, escalador)
        return self.configuraciones

    def resumen_configuraciones(self):
        filas = []
        for (escenario, escalador), datos in self.configuraciones.items():
            train, test = datos['X_train'], datos['X_test']
            filas.append({'escenario': escenario, 'escalador': escalador,
                          'variables': ', '.join(datos['columnas']),
                          'filas_train': len(train), 'filas_test': len(test),
                          'valores_finitos': bool(np.isfinite(train.to_numpy()).all() and np.isfinite(test.to_numpy()).all())})
        return pd.DataFrame(filas)

    def ejecutar_pipeline(self, test_size=0.2, random_state=42):
        self.cargar_datos()
        self.dividir_datos(test_size, random_state)
        return self.preparar_todos()
