
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from cargador import InstanciaTsp


@dataclass(frozen=True)
class ParametrosAco:
   
    hormigas: int = 50
    iteraciones: int = 300
    alfa: float = 1.0
    beta: float = 3.0
    rho: float = 0.1
    nodo_inicial: int = -1
    semilla: int | None = None
    usar_dos_opt: bool = False

    def __post_init__(self):
        if self.hormigas < 1:
            raise ValueError("El número de hormigas debe ser >= 1")
        if self.iteraciones < 1:
            raise ValueError("Las iteraciones deben ser >= 1")
        if self.alfa < 0 or self.beta < 0:
            raise ValueError("alfa y beta deben ser >= 0")
        if not 0 < self.rho <= 1:
            raise ValueError("rho debe estar en (0, 1]")


@dataclass
class ResultadoAco:
    
    mejor_ruta: np.ndarray
    mejor_longitud: float
    historial_mejor: np.ndarray
    historial_iteracion: np.ndarray
    iteracion_hallazgo: int
    nodo_inicial: int
    segundos: float
    parametros: ParametrosAco


# Firma: (iteracion, mejor_de_la_iteracion, mejor_global, mejor_ruta_global)
Escuchador = Callable[[int, float, float, np.ndarray], None]


class ColoniaHormigas:
    def __init__(self, instancia: InstanciaTsp, parametros: ParametrosAco):
        self.instancia = instancia
        self.parametros = parametros
        self._cancelado = threading.Event()

    def cancelar(self) -> None:
        self._cancelado.set()

    def ejecutar(self, al_terminar_iteracion: Escuchador | None = None) -> ResultadoAco:
        inicio_reloj = time.perf_counter()
        p, d = self.parametros, self.instancia.distancias
        n = self.instancia.tamano
        azar = np.random.default_rng(p.semilla)
        nodo_inicial = p.nodo_inicial if 0 <= p.nodo_inicial < n else int(azar.integers(n))

        # Heurística eta^beta precalculada (la diagonal vale 0: una hormiga no se queda en su ciudad)
        eta = 1.0 / np.maximum(d, 1e-12)
        np.fill_diagonal(eta, 0.0)
        eta_beta = eta ** p.beta

        feromona_max = 1.0 / (p.rho * self._longitud_vecino_mas_cercano(nodo_inicial))
        feromona_min = feromona_max / (2.0 * n)
        feromona = np.full((n, n), feromona_max)

        mejor_ruta, mejor_longitud, iteracion_hallazgo = None, np.inf, 0
        historial_mejor, historial_iteracion = [], []

        for iteracion in range(1, p.iteraciones + 1):
            # atractivo[i, j] = feromona^alfa * eta^beta
            atractivo = feromona * eta_beta if p.alfa == 1.0 else np.power(feromona, p.alfa) * eta_beta
            np.fill_diagonal(atractivo, 0.0)

            rutas = self._construir_rutas(atractivo, nodo_inicial, azar)
            longitudes = d[rutas, np.roll(rutas, -1, axis=1)].sum(axis=1)
            k = int(np.argmin(longitudes))
            ruta_iteracion, longitud_iteracion = rutas[k], float(longitudes[k])
            if p.usar_dos_opt:
                ruta_iteracion = _dos_opt(ruta_iteracion, d)
                longitud_iteracion = float(d[ruta_iteracion, np.roll(ruta_iteracion, -1)].sum())

            if longitud_iteracion < mejor_longitud:
                mejor_longitud, mejor_ruta = longitud_iteracion, ruta_iteracion.copy()
                iteracion_hallazgo = iteracion
                feromona_max = 1.0 / (p.rho * mejor_longitud)
                feromona_min = feromona_max / (2.0 * n)

            feromona *= 1.0 - p.rho                                       # evaporación
            _depositar(feromona, ruta_iteracion, 1.0 / longitud_iteracion)  # refuerzo: mejor de la iteración
            _depositar(feromona, mejor_ruta, 1.0 / mejor_longitud)          # refuerzo: mejor global
            np.clip(feromona, feromona_min, feromona_max, out=feromona)     # límites MAX-MIN

            historial_mejor.append(mejor_longitud)
            historial_iteracion.append(longitud_iteracion)
            if al_terminar_iteracion is not None:
                al_terminar_iteracion(iteracion, longitud_iteracion, mejor_longitud, mejor_ruta)
            if self._cancelado.is_set():
                break

        return ResultadoAco(mejor_ruta, mejor_longitud, np.array(historial_mejor), np.array(historial_iteracion),
                            iteracion_hallazgo, nodo_inicial, time.perf_counter() - inicio_reloj, p)

    def _construir_rutas(self, atractivo: np.ndarray, nodo_inicial: int, azar: np.random.Generator) -> np.ndarray:
        
        m, n = self.parametros.hormigas, atractivo.shape[0]
        rutas = np.empty((m, n), dtype=np.intp)
        rutas[:, 0] = nodo_inicial
        disponibles = np.ones((m, n), dtype=bool)
        disponibles[:, nodo_inicial] = False
        filas = np.arange(m)
        actual = np.full(m, nodo_inicial, dtype=np.intp)
        for paso in range(1, n):
            acumulado = np.cumsum(atractivo[actual] * disponibles, axis=1)
            umbral = azar.random(m) * acumulado[:, -1]
            # Primer índice cuyo acumulado alcanza el umbral = resultado de la ruleta
            siguiente = np.minimum((acumulado < umbral[:, None]).sum(axis=1), n - 1)
            invalidas = ~disponibles[filas, siguiente]          # respaldo numérico (p. ej. suma = 0)
            if invalidas.any():
                siguiente[invalidas] = disponibles[invalidas].argmax(axis=1)
            rutas[:, paso] = siguiente
            disponibles[filas, siguiente] = False
            actual = siguiente
        return rutas

    def _longitud_vecino_mas_cercano(self, nodo_inicial: int) -> float:
       
        d, n = self.instancia.distancias, self.instancia.tamano
        visitada = np.zeros(n, dtype=bool)
        actual, total = nodo_inicial, 0.0
        visitada[actual] = True
        for _ in range(n - 1):
            candidatas = np.where(visitada, np.inf, d[actual])
            siguiente = int(candidatas.argmin())
            total += candidatas[siguiente]
            visitada[siguiente] = True
            actual = siguiente
        return max(total + d[actual, nodo_inicial], 1e-12)


def _depositar(feromona: np.ndarray, ruta: np.ndarray, cantidad: float) -> None:

    siguiente = np.roll(ruta, -1)
    feromona[ruta, siguiente] += cantidad
    feromona[siguiente, ruta] += cantidad


def _dos_opt(ruta: np.ndarray, d: np.ndarray) -> np.ndarray:
    
    ruta = ruta.copy()
    n = len(ruta)
    mejoro = True
    while mejoro:
        mejoro = False
        for i in range(n - 2):
            j = np.arange(i + 2, n - 1 if i == 0 else n)
            if j.size == 0:
                continue
            a, b = ruta[i], ruta[i + 1]
            c, e = ruta[j], ruta[(j + 1) % n]
            cambio = d[a, c] + d[b, e] - d[a, b] - d[c, e]
            k = int(np.argmin(cambio))
            if cambio[k] < -1e-10:
                fin = j[k]
                ruta[i + 1:fin + 1] = ruta[i + 1:fin + 1][::-1].copy()
                mejoro = True
    return ruta
