
import re
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np


class ErrorDatos(Exception):
    
    pass

class FilaCiudad(NamedTuple):
    id: int
    nombre: str | None
    x: float
    y: float


@dataclass(eq=False)
class InstanciaTsp:
    
    nombre: str
    ids: list[int]
    etiquetas: list[str]
    coordenadas: np.ndarray
    distancias: np.ndarray
    advertencias: list[str]

    @property
    def tamano(self) -> int:
        return len(self.etiquetas)

    def longitud_ruta(self, ruta: np.ndarray) -> float:
        
        return float(self.distancias[ruta, np.roll(ruta, -1)].sum())


def _construir_instancia(nombre: str, filas: list[FilaCiudad], advertencias: list[str]) -> InstanciaTsp:
    if len(filas) < 3:
        raise ErrorDatos("Se necesitan al menos 3 ciudades válidas.")
    coordenadas = np.array([[f.x, f.y] for f in filas], dtype=np.float64)
    if not np.isfinite(coordenadas).all():
        raise ErrorDatos("Hay coordenadas no finitas en el archivo.")
    # Matriz de distancias euclidianas simétrica, calculada de una sola vez con numpy
    diferencia = coordenadas[:, None, :] - coordenadas[None, :, :]
    distancias = np.sqrt((diferencia ** 2).sum(axis=2))
    etiquetas = [f.nombre if f.nombre else str(f.id) for f in filas]
    return InstanciaTsp(nombre, [f.id for f in filas], etiquetas, coordenadas, distancias, advertencias)


def _a_numero(texto: str) -> float | None:
    try:
        valor = float(texto)
    except ValueError:
        return None
    return valor if np.isfinite(valor) else None


def _es_entero(texto: str) -> bool:
    return re.fullmatch(r"-?\d{1,9}", texto) is not None


def _analizar_fila(tokens: list[str], id_por_defecto: int, estricto: bool) -> FilaCiudad | None:
    
    n = len(tokens)
    if n < 2 or (estricto and n < 3):
        return None
    id_ciudad, nombre = id_por_defecto, None
    if n == 2:
        x, y = _a_numero(tokens[0]), _a_numero(tokens[1])
    elif _es_entero(tokens[0]):
        id_ciudad = int(tokens[0])
        x, y = _a_numero(tokens[1]), _a_numero(tokens[2])
        if n > 3:
            nombre = " ".join(tokens[3:])
    else:
        x, y = _a_numero(tokens[-2]), _a_numero(tokens[-1])
        nombre = " ".join(tokens[:-2])
    if x is None or y is None:
        return None
    return FilaCiudad(id_ciudad, nombre, x, y)


def cargar_instancia(ruta_archivo) -> InstanciaTsp:
    
    ruta_archivo = Path(ruta_archivo)
    try:
        lineas = ruta_archivo.read_text(encoding="latin-1").splitlines()
    except OSError as error:
        raise ErrorDatos(f"No se pudo leer '{ruta_archivo}': {error}") from error

    nombre = ruta_archivo.stem
    declaradas = None
    en_seccion = seccion_vista = False
    filas: list[FilaCiudad] = []
    advertencias: list[str] = []
    ids_vistos: set[int] = set()

    for numero_linea, cruda in enumerate(lineas, start=1):
        linea = cruda.strip()
        if not linea:
            continue
        mayus = linea.upper()
        if mayus.startswith("EOF"):
            break
        if mayus.startswith("NODE_COORD_SECTION"):
            en_seccion = seccion_vista = True
            continue
        if mayus.endswith("SECTION"):
            if seccion_vista:
                break
            continue
        if not en_seccion and ":" in linea:
            clave, _, valor = linea.partition(":")
            clave, valor = clave.strip().upper(), valor.strip()
            if clave == "DIMENSION":
                try:
                    declaradas = int(valor)
                except ValueError:
                    raise ErrorDatos(f"DIMENSION inválida en la línea {numero_linea}: {valor}") from None
            elif clave == "NAME" and valor:
                nombre = valor
            continue
        fila = _analizar_fila(re.split(r"[\s,;]+", linea), len(filas) + 1, en_seccion)
        if fila is None:
            if en_seccion:
                raise ErrorDatos(f"Registro inválido o incompleto en la línea {numero_linea}: '{linea}'")
            advertencias.append(f"Línea {numero_linea} ignorada: {linea}")
            continue
        if fila.id in ids_vistos:
            advertencias.append(f"Id repetido ({fila.id}) en la línea {numero_linea}")
        ids_vistos.add(fila.id)
        filas.append(fila)

    if not filas:
        raise ErrorDatos("El archivo no contiene ciudades con coordenadas (x, y).")
    if declaradas and declaradas > 0 and declaradas != len(filas):
        raise ErrorDatos(f"DIMENSION declara {declaradas} ciudades pero se leyeron {len(filas)}: "
                         "faltan o sobran registros.")
    return _construir_instancia(nombre, filas, advertencias)

