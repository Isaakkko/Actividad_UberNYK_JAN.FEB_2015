from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


class ModeloFinal:
    """Reutiliza un K-Means entrenado y su escalador, sin reajustarlos."""

    def __init__(self, km, prep, clave=('A', 'RobustScaler', 3)):
        self.clave = clave
        self.modelo = km.modelos[clave]
        self.datos = prep.configuraciones[clave[:2]]
        self.columnas = self.datos['columnas']
        self.escalador = self.datos['escalador']
        self.prep = prep
        # Etiquetas semánticas ordenadas por viajes promedio del entrenamiento.
        perfil = km.perfil(clave, prep.entrenamiento).sort_values('trips')
        self.nombres = dict(zip(perfil.index, ['Operación focalizada', 'Operación dinámica', 'Operación intensiva']))

    def asignar(self, particion='prueba'):
        if particion not in ('entrenamiento', 'prueba'):
            raise ValueError('Partición inválida.')
        X = self.datos['X_train' if particion == 'entrenamiento' else 'X_test']
        tabla = getattr(self.prep, particion).loc[X.index].copy()
        tabla['cluster'] = self.modelo.predict(X)
        tabla['perfil'] = tabla['cluster'].map(self.nombres)
        return tabla

    def evaluar(self):
        filas = []
        for nombre, clave in [('entrenamiento', 'X_train'), ('prueba', 'X_test')]:
            X = self.datos[clave]
            y = self.modelo.predict(X)
            n = len(np.unique(y))
            valido = 2 <= n < len(X)
            filas.append(dict(particion=nombre, registros=len(X), clusters=n,
                silueta=silhouette_score(X,y) if valido else np.nan,
                davies_bouldin=davies_bouldin_score(X,y) if valido else np.nan,
                calinski_harabasz=calinski_harabasz_score(X,y) if valido else np.nan))
        return pd.DataFrame(filas)

    def perfiles(self, particion='prueba'):
        tabla = self.asignar(particion)
        grupo = tabla.groupby(['cluster','perfil'])
        resultado = grupo[['active_vehicles','trips','trips_per_vehicle']].mean()
        resultado.insert(0,'registros',grupo.size())
        return resultado.sort_values('trips')

    def distribucion_bases(self, particion='prueba'):
        tabla = self.asignar(particion)
        return pd.crosstab(tabla['dispatching_base_number'], tabla['perfil'], margins=True)

    def graficar_perfiles(self, particion='prueba'):
        import plotly.express as px
        tabla = self.asignar(particion)
        fig = px.scatter(tabla, x='active_vehicles', y='trips', color='perfil',
                         category_orders={'perfil': list(self.nombres.values())},
                         color_discrete_map={'Operación focalizada': '#4169A1',
                                             'Operación dinámica': '#D69E36',
                                             'Operación intensiva': '#168F7B'},
                         hover_data=['dispatching_base_number', 'cluster', 'trips_per_vehicle'],
                         labels={'active_vehicles': 'Vehículos activos', 'trips': 'Viajes diarios', 'perfil': 'Perfil operativo'},
                         title=f'MobilityIQ | Perfiles operativos ({particion})', template='plotly_white')
        fig.show()
        return fig

    def predecir(self, observaciones):
        return self.predecir_guardado(self.artefacto(), observaciones)

    def artefacto(self):
        return dict(modelo=self.modelo, escalador=self.escalador, columnas=self.columnas,
                    nombres=self.nombres, configuracion=self.clave)

    @staticmethod
    def predecir_guardado(artefacto, observaciones):
        tabla = pd.DataFrame(observaciones).copy()
        for c in ['active_vehicles','trips']:
            tabla[c] = pd.to_numeric(tabla[c], errors='raise')
            v = tabla[c].to_numpy()
            if not np.isfinite(v).all() or (v < 0).any() or (v % 1 != 0).any():
                raise ValueError(f'Valores inválidos en {c}.')
        if tabla.empty or (tabla['active_vehicles'] <= 0).any():
            raise ValueError('Se requieren observaciones y vehículos activos positivos.')
        tabla['trips_per_vehicle'] = tabla['trips'] / tabla['active_vehicles']
        columnas = artefacto['columnas']
        X = pd.DataFrame(artefacto['escalador'].transform(tabla[columnas]), columns=columnas, index=tabla.index)
        tabla['cluster'] = artefacto['modelo'].predict(X)
        tabla['perfil'] = tabla['cluster'].map(artefacto['nombres'])
        return tabla

    def guardar(self, ruta):
        ruta = Path(ruta)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.artefacto(), ruta)
        return ruta
