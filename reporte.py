"""Genera en la carpeta de salida: CSV de convergencia, reporte TXT y gráficas PNG."""
import csv
import re
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from cargador import InstanciaTsp
from colonia import ResultadoAco
from graficos import DibujoConvergencia, DibujoMapa


def _guardar_figura(figura: Figure, ruta: Path) -> None:
    FigureCanvasAgg(figura)
    figura.savefig(ruta, dpi=110, bbox_inches="tight")


def exportar_todo(carpeta, instancia: InstanciaTsp, resultado: ResultadoAco) -> Path:
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    base = re.sub(r"[^A-Za-z0-9_-]", "_", instancia.nombre)

    # 1) CSV: iteración, mejor costo global hasta ese punto, mejor costo de la iteración
    with open(carpeta / f"convergencia_{base}.csv", "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo, lineterminator="\n")
        escritor.writerow(["iteracion", "mejor_costo_global", "mejor_costo_iteracion"])
        for i, (mejor, de_iteracion) in enumerate(zip(resultado.historial_mejor, resultado.historial_iteracion), 1):
            escritor.writerow([i, f"{mejor:.6f}", f"{de_iteracion:.6f}"])

    # 2) Reporte TXT con la mejor ruta encontrada
    p = resultado.parametros
    etiquetas = [instancia.etiquetas[c] for c in resultado.mejor_ruta]
    lineas = [
        "REPORTE ACO - PROBLEMA DEL VIAJERO (TSP)",
        f"Dataset: {instancia.nombre} ({instancia.tamano} ciudades)",
        f"Nodo inicial: {instancia.etiquetas[resultado.nodo_inicial]}" + (" (aleatorio)" if p.nodo_inicial < 0 else ""),
        f"Parametros: hormigas={p.hormigas}, iteraciones={p.iteraciones}, alfa={p.alfa:.2f}, beta={p.beta:.2f}, "
        f"rho={p.rho:.2f}, 2-opt={p.usar_dos_opt}, semilla={p.semilla}",
        f"Longitud de la mejor ruta: {resultado.mejor_longitud:.4f}",
        f"Encontrada en la iteracion: {resultado.iteracion_hallazgo} de {len(resultado.historial_mejor)}",
        f"Tiempo de ejecucion: {resultado.segundos:.2f} s",
        "Ruta: " + " -> ".join(etiquetas + [etiquetas[0]]),
    ] + [f"Aviso de datos: {aviso}" for aviso in instancia.advertencias]
    (carpeta / f"reporte_{base}.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")

    # 3) Gráfica de convergencia y mapa de la ruta (PNG)
    figura = Figure(figsize=(9, 5.5))
    DibujoConvergencia(figura.add_subplot(111), f"Convergencia ACO - {instancia.nombre}").actualizar(resultado.historial_mejor)
    _guardar_figura(figura, carpeta / f"convergencia_{base}.png")

    figura = Figure(figsize=(9, 7))
    mapa = DibujoMapa(figura.add_subplot(111), instancia)
    mapa.poner_inicio(resultado.nodo_inicial)
    mapa.poner_ruta(resultado.mejor_ruta)
    _guardar_figura(figura, carpeta / f"mapa_{base}.png")
    return carpeta
