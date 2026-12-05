
import argparse
import secrets
import sys
from pathlib import Path


def ejecutar_consola(argumentos) -> int:
    from cargador import ErrorDatos, cargar_instancia
    from colonia import ColoniaHormigas, ParametrosAco
    from reporte import exportar_todo

    try:
        instancia = cargar_instancia(argumentos.archivo)
        parametros = ParametrosAco(argumentos.hormigas, argumentos.iteraciones, argumentos.alfa, argumentos.beta,
                                   argumentos.rho, argumentos.inicio, secrets.randbits(32), argumentos.dos_opt)
    except (ErrorDatos, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    paso = max(1, parametros.iteraciones // 10)
    resultado = ColoniaHormigas(instancia, parametros).ejecutar(
        lambda it, _mejor_it, mejor, _ruta: print(f"Iteración {it}: mejor = {mejor:.2f}") if it % paso == 0 else None)
    carpeta = exportar_todo(Path(__file__).resolve().parent / "salida", instancia, resultado)
    print(f"Mejor longitud: {resultado.mejor_longitud:.2f} (iteración {resultado.iteracion_hallazgo}, "
          f"{resultado.segundos:.2f} s). Reporte en {carpeta}")
    return 0


def principal() -> int:
    analizador = argparse.ArgumentParser(description="TSP con Colonia de Hormigas (ACO)")
    analizador.add_argument("archivo", nargs="?", help="dataset; si se omite se abre la interfaz gráfica")
    analizador.add_argument("--hormigas", type=int, default=50)
    analizador.add_argument("--iteraciones", type=int, default=300)
    analizador.add_argument("--alfa", type=float, default=1.0)
    analizador.add_argument("--beta", type=float, default=3.0)
    analizador.add_argument("--rho", type=float, default=0.1)
    analizador.add_argument("--inicio", type=int, default=-1, help="índice del nodo inicial (-1 = aleatorio)")
    analizador.add_argument("--dos-opt", action="store_true", help="refinar con 2-opt")
    argumentos = analizador.parse_args()
    if argumentos.archivo:
        return ejecutar_consola(argumentos)
    from interfaz import VentanaPrincipal
    VentanaPrincipal().mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(principal())
