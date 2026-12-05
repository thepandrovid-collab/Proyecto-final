
import numpy as np

COLOR_NODO = "#1e5ac8"
COLOR_INICIO = "#009a3c"
COLOR_RUTA = "#d22828"


class DibujoMapa:


    def __init__(self, ejes, instancia):
        self.ejes, self.instancia = ejes, instancia
        ejes.clear()
        ejes.set_aspect("equal", adjustable="datalim")
        ejes.grid(True, alpha=0.2)
        x, y = instancia.coordenadas.T
        (self.linea_ruta,) = ejes.plot([], [], color=COLOR_RUTA, linewidth=1.8, zorder=2)
        ejes.scatter(x, y, s=28, color=COLOR_NODO, zorder=3)
        self.punto_inicio = ejes.scatter([], [], s=110, color=COLOR_INICIO, zorder=4)
        for etiqueta, xi, yi in zip(instancia.etiquetas, x, y):
            ejes.annotate(etiqueta, (xi, yi), xytext=(4, 4), textcoords="offset points",
                          fontsize=7, color="#3c3c3c", zorder=6)
        ejes.margins(0.06)
        self._titulo_base = f"{instancia.nombre} - {instancia.tamano} ciudades"
        ejes.set_title(self._titulo_base)

    def poner_inicio(self, indice: int | None) -> None:
        if indice is None or indice < 0:
            self.punto_inicio.set_offsets(np.empty((0, 2)))
        else:
            self.punto_inicio.set_offsets(self.instancia.coordenadas[[indice]])

    def poner_ruta(self, ruta: np.ndarray) -> None:
        cerrada = self.instancia.coordenadas[np.append(ruta, ruta[0])]
        self.linea_ruta.set_data(cerrada[:, 0], cerrada[:, 1])
        self.ejes.set_title(f"{self._titulo_base} | Longitud total: {self.instancia.longitud_ruta(ruta):.2f}")


class DibujoConvergencia:
    

    def __init__(self, ejes, titulo: str = "Convergencia del ACO"):
        self.ejes = ejes
        ejes.clear()
        ejes.set_title(titulo)
        ejes.set_xlabel("Iteración")
        ejes.set_ylabel("Costo de la mejor ruta")
        ejes.grid(True, alpha=0.3)
        (self.linea,) = ejes.plot([], [], color=COLOR_RUTA, linewidth=2)
        self.texto = ejes.text(0.98, 0.95, "", transform=ejes.transAxes, ha="right", va="top")

    def actualizar(self, historial) -> None:
        h = np.asarray(historial, dtype=float)
        if h.size == 0:
            self.linea.set_data([], [])
            self.texto.set_text("")
            return
        self.linea.set_data(np.arange(1, h.size + 1), h)
        self.texto.set_text(f"Mejor: {h[-1]:.2f}")
        self.ejes.relim()
        self.ejes.autoscale_view()
