import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, cut_tree
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


class ClusteringJerarquico:
    """Clustering aglomerativo sobre las configuraciones de entrenamiento."""

    def __init__(self, configuraciones):
        self.configuraciones = configuraciones
        self.arboles = {}
        self.etiquetas = {}
        self.resultados = pd.DataFrame()

    def evaluar_modelos(self, valores_k=range(2, 11), enlaces=('ward', 'complete', 'average')):
        self.arboles, self.etiquetas = {}, {}
        filas = []
        valores_k = tuple(valores_k)
        for (escenario, escalador), datos in self.configuraciones.items():
            X = datos['X_train']
            for enlace in enlaces:
                Z = linkage(X.to_numpy(), method=enlace, metric='euclidean')
                self.arboles[(escenario, escalador, enlace)] = Z
                for k in valores_k:
                    if not 2 <= k < len(X):
                        raise ValueError('K debe estar entre 2 y n-1.')
                    labels = cut_tree(Z, n_clusters=k).ravel()
                    tamanos = pd.Series(labels).value_counts()
                    self.etiquetas[(escenario, escalador, enlace, k)] = labels
                    filas.append(dict(escenario=escenario, escalador=escalador, enlace=enlace, k=k,
                                      silueta=silhouette_score(X, labels),
                                      davies_bouldin=davies_bouldin_score(X, labels),
                                      calinski_harabasz=calinski_harabasz_score(X, labels),
                                      cluster_minimo=int(tamanos.min())))
        self.resultados = pd.DataFrame(filas)
        return self.resultados.copy()

    def ranking(self):
        return self.resultados.sort_values(['silueta', 'davies_bouldin'], ascending=[False, True]).reset_index(drop=True)

    def mejores_por_configuracion(self):
        return self.ranking().drop_duplicates(['escenario', 'escalador']).reset_index(drop=True)

    def graficar_metricas(self):
        for (escenario, escalador), tabla in self.resultados.groupby(['escenario', 'escalador']):
            fig, ax = plt.subplots(figsize=(8, 4))
            for enlace, grupo in tabla.groupby('enlace'):
                grupo = grupo.sort_values('k')
                ax.plot(grupo.k, grupo.silueta, marker='o', label=enlace)
            ax.set(title=f'Silueta | {escenario} - {escalador}', xlabel='Número de clústeres', ylabel='Silueta')
            ax.set_xticks(sorted(tabla.k.unique()))
            ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); plt.show(); plt.close(fig)

    def graficar_dendrograma(self, clave):
        Z = self.arboles[clave[:3]]
        fig, ax = plt.subplots(figsize=(10, 5))
        dendrogram(Z, truncate_mode='lastp', p=25, show_leaf_counts=True, ax=ax)
        ax.set(title=f'Dendrograma | {clave[0]} - {clave[1]} - {clave[2]}', xlabel='Ramas (conteo de observaciones)', ylabel='Distancia de enlace')
        fig.tight_layout(); plt.show(); plt.close(fig)

    def _datos_etiquetados(self, clave, entrenamiento):
        X = self.configuraciones[clave[:2]]['X_train']
        datos = entrenamiento.loc[X.index].copy()
        datos['cluster'] = self.etiquetas[clave]
        return datos

    def perfil(self, clave, entrenamiento):
        datos = self._datos_etiquetados(clave, entrenamiento)
        grupo = datos.groupby('cluster')
        perfil = grupo[['active_vehicles', 'trips', 'trips_per_vehicle']].mean()
        perfil.insert(0, 'registros', grupo.size())
        return perfil

    def distribucion_bases(self, clave, entrenamiento):
        datos = self._datos_etiquetados(clave, entrenamiento)
        return pd.crosstab(datos['dispatching_base_number'], datos['cluster'], margins=True)

    def graficar_clusters(self, clave):
        X = self.configuraciones[clave[:2]]['X_train']
        labels = self.etiquetas[clave]
        fig, ax = plt.subplots(figsize=(7, 5))
        puntos = ax.scatter(X.iloc[:, 0], X.iloc[:, 1], c=labels, cmap='tab10', alpha=.75)
        ax.legend(*puntos.legend_elements(), title='Clúster')
        ax.set(title=f'Jerárquico | {clave[0]} - {clave[1]} - {clave[2]} | K={clave[3]}', xlabel=X.columns[0]+' (escalada)', ylabel=X.columns[1]+' (escalada)')
        fig.tight_layout(); plt.show(); plt.close(fig)

    def ejecutar_pipeline(self, valores_k=range(2, 11), enlaces=('ward', 'complete', 'average')):
        self.evaluar_modelos(valores_k, enlaces)
        return self.ranking()
