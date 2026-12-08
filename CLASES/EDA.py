"""MobilityIQ: exploración de datos operativos de Uber."""
import pandas as pd
import plotly.express as px


class EDA:
    COLORES = ['#10253F', '#168F7B', '#64748B', '#39D6B2', '#4169A1', '#D69E36']
    BASE = 'dispatching_base_number'
    NUMERICAS = ['active_vehicles', 'trips']
    DIAS = ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo']

    def __init__(self, ruta_csv):
        self.ruta_csv = ruta_csv
        self.df = None

    # ---------- CARGA Y UTILIDADES ----------
    def cargar_datos(self):
        datos = pd.read_csv(self.ruta_csv)
        faltantes = set([self.BASE, 'date', *self.NUMERICAS]) - set(datos.columns)
        if faltantes:
            raise ValueError(f'Columnas faltantes: {sorted(faltantes)}')
        self.df = datos
        print(f'Filas: {len(datos)} | Columnas: {datos.shape[1]}')
        return datos.head()

    def _datos(self):
        if self.df is None:
            raise ValueError('Primero ejecute cargar_datos().')
        return self.df

    def _numericas(self, variables=None):
        return self._datos().select_dtypes(include='number').columns.tolist() if variables is None else variables

    def _categoricas(self, variables=None):
        return [c for c in self._datos().select_dtypes(include=['object', 'string', 'category']).columns if c != 'date'] if variables is None else variables

    def _fechas(self):
        return pd.to_datetime(self._datos()['date'], format='%m/%d/%Y', errors='coerce')

    def _auxiliar(self):
        # Copia temporal: las características exploratorias no modifican self.df.
        datos = self._datos().copy()
        datos['date'] = self._fechas()
        for c in self.NUMERICAS:
            datos[c] = pd.to_numeric(datos[c], errors='coerce')
        datos['trips_per_vehicle'] = datos['trips'].where(datos['trips'] >= 0) / datos['active_vehicles'].where(datos['active_vehicles'] > 0)
        datos['day_of_week'] = datos['date'].dt.dayofweek.map(dict(enumerate(self.DIAS)))
        datos['is_weekend'] = datos['date'].dt.dayofweek.map({i: 'Fin de semana' if i >= 5 else 'Entre semana' for i in range(7)})
        datos['month'] = datos['date'].dt.strftime('%Y-%m')
        return datos

    def _mostrar(self, fig):
        fig.update_layout(template='plotly_white', title_font_color=self.COLORES[0])
        fig.show()
        return fig

    # ---------- CALIDAD Y ESTADÍSTICAS ----------
    def resumen_calidad(self): #Función para identificar valores nulos y contabilizar los valores unicos
        df = self._datos()
        print(f'Filas duplicadas: {df.duplicated().sum()}')
        return pd.DataFrame({'tipo': df.dtypes.astype(str), 'nulos': df.isna().sum(), #Identifica los nulos isna().sum()
                             '% nulos': (df.isna().mean()*100).round(2), 'unicos': df.nunique()}) #nunique() valores unicos

    def validar_fechas(self): #Funcion para identificar si existen valores nulos o faltantes con respecto a las fechas
        fechas = self._fechas()
        esperadas = pd.date_range('2015-01-01', '2015-02-28')
        print(f'Fechas nulas o inválidas: {fechas.isna().sum()}')
        print(f'Fechas válidas fuera del periodo: {(fechas.notna() & ~fechas.isin(esperadas)).sum()}') #Revisa cada fila y devuelve True si la fecha no es nula
        print(f'Periodo observado: {fechas.min()} a {fechas.max()}')
        datos = self._datos().assign(fecha_validada=fechas)
        filas = []
        for base, grupo in datos.groupby(self.BASE):
            observadas = pd.DatetimeIndex(grupo['fecha_validada'].dropna().unique())
            faltan = esperadas.difference(observadas)
            filas.append({'base': base, 'dias_observados': len(observadas), 'dias_faltantes': len(faltan),
                          'fechas_faltantes': ', '.join(faltan.strftime('%Y-%m-%d'))})
        return pd.DataFrame(filas)

    def validar_consistencia(self):#Funcion para revisar que no existan datos duplicados, ausentes o incosnistentes en el df
        df = self._datos()
        fechas = self._fechas()
        claves = df.assign(date=fechas).loc[fechas.notna() & df[self.BASE].notna()]
        print(f'Duplicidades adicionales base-fecha: {claves.duplicated([self.BASE, "date"]).sum()}')
        codigos_invalidos = (~df[self.BASE].astype("string").str.fullmatch(r"B\d{5}", na=False)).sum()

        print(f"Códigos de base inválidos o nulos: {codigos_invalidos}")
        filas = []
        for c in self.NUMERICAS:
            s = pd.to_numeric(df[c], errors='coerce')
            filas.append({'variable': c, 'no_numericos': (s.isna() & df[c].notna()).sum(),
                          'negativos': (s < 0).sum(), 'ceros': (s == 0).sum(),
                          'no_enteros': (s.notna() & (s % 1 != 0)).sum()})
        return pd.DataFrame(filas)

    def describir_datos(self):#Funcion que muestra un resumen estadisticos de las variables numericas
        return self._datos()[self._numericas()].describe().round(2)

    def describir_categoricas(self, variables=None):#Funcion que muestra un resumen de la distribución de las variables categoricas
        return self._datos()[self._categoricas(variables)].describe()

    def detectar_outliers(self, variables=None):#Funcion que muestra los valores atipicos del df
        filas = []
        for c in self._numericas(variables):
            s = self._datos()[c].dropna()
            q1, q3 = s.quantile([.25, .75])
            ric = q3-q1
            inferior, superior = q1-1.5*ric, q3+1.5*ric
            n = ((s < inferior) | (s > superior)).sum()
            filas.append({'variable': c, 'Q1': q1, 'Q3': q3, 'RIC': ric,
                          'limite_inferior': inferior, 'limite_superior': superior,
                          'outliers': n, '% outliers': 100*n/len(s) if len(s) else 0})
        return pd.DataFrame(filas).round(2)

    def correlaciones_fuertes(self, umbral=0.5, variables=None):
        matriz = self._datos()[self._numericas(variables)].corr()
        filas = []
        for i, a in enumerate(matriz.columns):
            for b in matriz.columns[i+1:]:
                r = matriz.loc[a, b]
                if abs(r) >= umbral:
                    filas.append({'variable_1': a, 'variable_2': b, 'pearson': r})
        return pd.DataFrame(filas, columns=['variable_1', 'variable_2', 'pearson']).round(4)

    # ---------- GRÁFICOS GENERALES ----------
    def graficar_distribucion_numericas(self, variables=None):
        for c in self._numericas(variables):
            self._mostrar(px.histogram(self._datos(), x=c, nbins=30, marginal='box',
                          title=f'Distribución de {c}', color_discrete_sequence=self.COLORES))

    def graficar_comparacion_numericas(self, variables=None):
        # Ejes separados para evitar comparar magnitudes de distinta escala.
        for c in self._numericas(variables):
            self._mostrar(px.box(self._datos(), y=c, points='outliers', title=f'Diagrama de caja: {c}',
                                 color_discrete_sequence=self.COLORES))

    def graficar_frecuencia_categoricas(self, variables=None):
        for c in self._categoricas(variables):
            tabla = self._datos()[c].value_counts().rename_axis(c).reset_index(name='cantidad')
            self._mostrar(px.bar(tabla, x=c, y='cantidad', text='cantidad', title=f'Registros por {c}',
                                 color_discrete_sequence=self.COLORES))

    def graficar_matriz_correlacion(self, variables=None):
        matriz = self._datos()[self._numericas(variables)].corr()
        self._mostrar(px.imshow(matriz, text_auto='.2f', zmin=-1, zmax=1,
                     color_continuous_scale=['#10253F', '#F8FAFC', '#168F7B'], title='Matriz de correlación de Pearson'))

    # ---------- ANÁLISIS OPERATIVO DE UBER ----------
    def graficar_relacion_vehiculos_viajes(self):
        self._mostrar(px.scatter(self._auxiliar(), x='active_vehicles', y='trips', color=self.BASE,
                     hover_data=['date', 'trips_per_vehicle'], color_discrete_sequence=self.COLORES,
                     title='Vehículos activos y viajes por base de despacho'))

    def analizar_bases_despacho(self):
        tabla = self._auxiliar().groupby(self.BASE).agg(registros=('trips', 'size'),
                 viajes_totales=('trips', 'sum'), viajes_promedio=('trips', 'mean'),
                 vehiculos_promedio=('active_vehicles', 'mean'),
                 viajes_por_vehiculo_promedio=('trips_per_vehicle', 'mean')).reset_index()
        for c in ['viajes_promedio', 'vehiculos_promedio']:
            self._mostrar(px.bar(tabla, x=self.BASE, y=c, color=self.BASE,
                         color_discrete_sequence=self.COLORES, title=f'{c.replace("_", " ").capitalize()} por base'))
        return tabla.round(2)

    def graficar_evolucion_temporal(self):
        datos = self._auxiliar().dropna(subset=['date']).sort_values('date')
        for c in self.NUMERICAS:
            self._mostrar(px.line(datos, x='date', y=c, color=self.BASE,
                         color_discrete_sequence=self.COLORES, title=f'Evolución diaria: {c}'))

    def analizar_viajes_por_vehiculo(self):
        datos = self._auxiliar()
        self._mostrar(px.box(datos, x=self.BASE, y='trips_per_vehicle', color=self.BASE,
                     color_discrete_sequence=self.COLORES, title='Viajes por vehículo activo según base'))
        return datos.groupby(self.BASE)['trips_per_vehicle'].describe().round(2)

    def _analizar_periodo(self, columna, titulo, orden=None):
        datos = self._auxiliar()
        tabla = datos.groupby(columna)[['active_vehicles', 'trips', 'trips_per_vehicle']].mean()
        if orden is not None:
            tabla = tabla.reindex(orden)
        for c in tabla.columns:
            self._mostrar(px.bar(tabla.reset_index(), x=columna, y=c,
                         color_discrete_sequence=self.COLORES, title=f'{titulo}: promedio de {c}'))
        return tabla.round(2)

    def analizar_dias_semana(self):
        return self._analizar_periodo('day_of_week', 'Actividad por día de la semana', self.DIAS)

    def analizar_fines_semana(self):
        return self._analizar_periodo('is_weekend', 'Actividad entre semana y fin de semana', ['Entre semana', 'Fin de semana'])

    def analizar_meses(self):
        # Promedios diarios por base, para comparar meses de distinta duración.
        return self._analizar_periodo('month', 'Actividad mensual')
