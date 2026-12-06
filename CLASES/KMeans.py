import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans as SKKMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


class KMeans:
    """Comparación reproducible de configuraciones de K-Means."""

    def __init__(self, configuraciones, random_state=42):
        self.configuraciones = configuraciones
        self.random_state = random_state
        self.modelos = {}
        self.resultados = pd.DataFrame()

    def evaluar_modelos(self, valores_k=range(2, 11)):
        filas = []
        self.modelos = {}
        for (escenario, escalador), datos in self.configuraciones.items():
            X = datos['X_train']
            for k in valores_k:
                modelo = SKKMeans(n_clusters=k, n_init=20, random_state=self.random_state)
                etiquetas = modelo.fit_predict(X)
                tamanos = pd.Series(etiquetas).value_counts()
                if len(tamanos) != k:
                    raise ValueError(f'No se obtuvieron {k} grupos en {escenario}, {escalador}.')
                self.modelos[(escenario, escalador, k)] = modelo
                filas.append(dict(escenario=escenario, escalador=escalador, k=k,
                                  inercia=modelo.inertia_, silueta=silhouette_score(X, etiquetas),
                                  davies_bouldin=davies_bouldin_score(X, etiquetas),
                                  calinski_harabasz=calinski_harabasz_score(X, etiquetas),
                                  cluster_minimo=int(tamanos.min())))
        self.resultados = pd.DataFrame(filas)
        return self.resultados.copy()

    def ranking(self):
        return self.resultados.sort_values(['silueta', 'davies_bouldin'], ascending=[False, True]).reset_index(drop=True)

    def mejores_por_configuracion(self):
        return self.ranking().drop_duplicates(['escenario', 'escalador']).reset_index(drop=True)

    def graficar_metricas(self):
        for (escenario, escalador), tabla in self.resultados.groupby(['escenario', 'escalador']):
            tabla = tabla.sort_values('k')
            for metrica, titulo in [('inercia', 'Método del codo'), ('silueta', 'Coeficiente de silueta')]:
                fig, ax = plt.subplots(figsize=(7, 3.5))
                ax.plot(tabla['k'], tabla[metrica], marker='o', color='#168F7B')
                ax.set(title=f'{titulo} | {escenario} - {escalador}', xlabel='Número de clústeres (K)', ylabel=metrica)
                ax.set_xticks(tabla['k'])
                ax.grid(alpha=.2)
                fig.tight_layout()
                plt.show()
                plt.close(fig)

    def perfil(self, clave, entrenamiento):
        modelo = self.modelos[clave]
        X = self.configuraciones[clave[:2]]['X_train']
        datos = entrenamiento.loc[X.index].copy()
        datos['cluster'] = modelo.labels_
        columnas = ['active_vehicles', 'trips', 'trips_per_vehicle']
        perfil = datos.groupby('cluster')[columnas].mean()
        perfil.insert(0, 'registros', datos.groupby('cluster').size())
        return perfil

    def centroides(self, clave):
        datos = self.configuraciones[clave[:2]]
        centros = datos['escalador'].inverse_transform(self.modelos[clave].cluster_centers_)
        return pd.DataFrame(centros, columns=datos['columnas']).rename_axis('cluster')

    def graficar_clusters(self, clave):
        datos = self.configuraciones[clave[:2]]
        X = datos['X_train']
        modelo = self.modelos[clave]
        fig, ax = plt.subplots(figsize=(7, 5))
        puntos = ax.scatter(X.iloc[:, 0], X.iloc[:, 1], c=modelo.labels_, cmap='tab10', alpha=.75)
        centros = modelo.cluster_centers_
        ax.scatter(centros[:, 0], centros[:, 1], marker='X', s=150, c='#10253F', edgecolors='white', label='Centroides')
        ax.set(xlabel=X.columns[0] + ' (escalada)', ylabel=X.columns[1] + ' (escalada)', title=f'K-Means | {clave[0]} - {clave[1]} | K={clave[2]}')
        ax.legend(*puntos.legend_elements(), title='Clúster', loc='best')
        fig.tight_layout()
        plt.show()
        plt.close(fig)

    def ejecutar_pipeline(self, valores_k=range(2, 11)):
        self.evaluar_modelos(valores_k)
        return self.ranking()
