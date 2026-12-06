from pathlib import Path
import pandas as pd
import numpy as np


class Preprocesamiento:
    """Preparación de datos operativos de MobilityIQ."""

    BASE = 'dispatching_base_number'
    COLUMNAS = [BASE, 'date', 'active_vehicles', 'trips']
    DIAS = ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo']

    def __init__(self, ruta_csv):
        self.ruta_csv = Path(ruta_csv)
        self.df = None
        self.registros_originales = 0

    def cargar_datos(self):
        self.df = pd.read_csv(self.ruta_csv)
        self.registros_originales = len(self.df)
        return self.df.head()

    def validar_columnas(self):
        if self.df is None:
            raise ValueError('Primero debe cargar los datos.')
        faltantes = set(self.COLUMNAS) - set(self.df.columns)
        if faltantes:
            raise ValueError(f'Columnas faltantes: {sorted(faltantes)}')
        if self.df.empty:
            raise ValueError('El dataset está vacío.')
        self.df = self.df[self.COLUMNAS].copy()

    def limpiar_datos(self):
        # Normalizar espacios y códigos; no imputar información operativa.
        self.df[self.BASE] = self.df[self.BASE].astype('string').str.strip().str.upper()
        self.df['date'] = self.df['date'].astype('string').str.strip()
        antes = len(self.df)
        self.df = self.df.drop_duplicates().reset_index(drop=True)
        print(f'Duplicados exactos eliminados: {antes - len(self.df)}')

    def convertir_tipos(self):
        self.df['date'] = pd.to_datetime(self.df['date'], format='%m/%d/%Y', errors='coerce')
        for columna in ['active_vehicles', 'trips']:
            self.df[columna] = pd.to_numeric(self.df[columna], errors='coerce')
        # Detectar errores antes de convertir a enteros o calcular indicadores.
        self._validar_datos_base()
        for columna in ['active_vehicles', 'trips']:
            self.df[columna] = self.df[columna].astype('int64')

    def _validar_datos_base(self):
        datos = self.df
        if datos[self.COLUMNAS].isna().any().any():
            raise ValueError('Existen nulos o conversiones inválidas; revisar antes de continuar.')
        if not datos[self.BASE].str.fullmatch(r'B\d{5}', na=False).all():
            raise ValueError('Existen códigos de base inválidos.')
        for columna in ['active_vehicles', 'trips']:
            valores = datos[columna]
            if not np.isfinite(valores).all() or (valores < 0).any() or (valores % 1 != 0).any():
                raise ValueError(f'Valores inválidos en {columna}.')
        if (datos['active_vehicles'] == 0).any():
            raise ValueError('Vehículos activos iguales a cero: revisar antes de calcular la razón.')
        if datos.duplicated([self.BASE, 'date']).any():
            raise ValueError('Existen duplicidades base-fecha; revisar los registros.')

    def generar_caracteristicas(self):
        self.df['trips_per_vehicle'] = self.df['trips'] / self.df['active_vehicles']
        self.df['day_of_week'] = self.df['date'].dt.dayofweek.map(dict(enumerate(self.DIAS)))
        self.df['is_weekend'] = (self.df['date'].dt.dayofweek >= 5).astype('int64')
        self.df['month'] = self.df['date'].dt.strftime('%Y-%m')
        return self.df.head()

    def validar_resultado(self):
        self._validar_datos_base()
        if self.df.isna().any().any() or not np.isfinite(self.df['trips_per_vehicle']).all():
            raise ValueError('El resultado contiene valores inválidos.')
        print(f'Registros originales: {self.registros_originales}')
        print(f'Registros procesados: {len(self.df)}')
        print(f'Columnas: {self.df.shape[1]}')
        print('Validación completada correctamente.')
        return pd.DataFrame({'tipo': self.df.dtypes.astype(str), 'nulos': self.df.isna().sum()})

    def guardar_dataset(self, ruta_salida):
        ruta = Path(ruta_salida)
        if ruta.resolve() == self.ruta_csv.resolve():
            raise ValueError('No se permite sobrescribir el dataset original.')
        self.validar_resultado()
        ruta.parent.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(ruta, index=False, date_format='%Y-%m-%d')
        print(f'Dataset guardado en: {ruta}')

    def ejecutar_pipeline(self, ruta_salida=None):
        self.cargar_datos()
        self.validar_columnas()
        self.limpiar_datos()
        self.convertir_tipos()
        self.generar_caracteristicas()
        if ruta_salida is not None:
            self.guardar_dataset(ruta_salida)
        else:
            self.validar_resultado()
        return self.df.copy()
