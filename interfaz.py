
import math
import queue
import secrets
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageOps, ImageTk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from cargador import ErrorDatos, cargar_instancia
from colonia import ColoniaHormigas, ParametrosAco
from graficos import DibujoConvergencia
from reporte import exportar_todo

CARPETA_BASE = Path(__file__).resolve().parent
CARPETA_DATOS = CARPETA_BASE / "datos"
CARPETA_SALIDA = CARPETA_BASE / "salida"
CARPETA_IMAGENES = CARPETA_BASE / "imagenes"
RUTA_FONDO = CARPETA_IMAGENES / "fondo.jpg"   # fondo
RUTA_VAGON = CARPETA_IMAGENES / "metropunteado.png"   # imagen del vagón 
TAMANO_VAGON = 25        # largo del vagón en píxeles 
ESPACIO_VAGONES = 1      # píxeles entre un vagón y el siguiente 
PASO_ROTACION = 10        # los vagones giran en saltos de este ángulo, en grados
COLOR_RECUADRO = "white"      # fondo del recuadro de controles (parte inferior de la ventana)
COLOR_BORDE = "#b4b4b4"        # borde del recuadro
ATENUAR_FONDO = 0     # 0 = fondo original, 1 = blanco total (ayuda a leer las etiquetas)


class PanelMapa(tk.Canvas):
    
    COLOR_NODO = "#f2ff00"
    COLOR_INICIO = "#009a3c"
    COLOR_RUTA = "#d22828"
    COLOR_ETIQUETA = "#3c3c3c"
    COLOR_MARCADOR = "#ff9900"
    DURACION_ANIMACION = 6.0   # segundos que dura el recorrido completo

    def __init__(self, maestro):
        super().__init__(maestro, background="white", highlightthickness=0)
        self.instancia = None
        self.ruta = None
        self.indice_inicio = -1
        self.avance = None                  # None = ruta completa; número = aristas dibujadas (animación)
        self.escala = 1.0
        self.desplaz_x = self.desplaz_y = 0.0
        self.min_x = self.max_x = self.min_y = self.max_y = 0.0
        self.necesita_ajuste = True
        self.vista_manual = False           # True cuando el usuario ya hizo zoom o paneo
        self.px = self.py = np.empty(0)
        self.ids_nodos, self.ids_etiquetas = [], []
        self.id_ruta = self.id_marcador = self.id_info = None
        self.id_animacion = None
        self.inicio_animacion = 0.0
        self._ultimo_arrastre = None
        self.ids_vagones = []              
        self.vagones_visibles = 0
        self.giro_vagones = []             
        self.fotos_vagon = {}             
        self.id_fondo = None
        self._tam_fondo = None
        self._id_redimension = None
        self._cargar_imagenes()

        self.bind("<Configure>", self._al_cambiar_tamano)
        self.bind("<ButtonPress-1>", self._presionar)
        self.bind("<B1-Motion>", self._arrastrar)

# Zoom con rueda del mouse y desplazamiento del trackpad
        self.bind("<MouseWheel>", self._zoom_mac)
        self.bind("<Button-4>", lambda e: self._zoom(e.x, e.y, 1.15))
        self.bind("<Button-5>", lambda e: self._zoom(e.x, e.y, 1 / 1.15))
    # ------------------------------------------------------------------ imágenes (fondo y ruta)
    def _cargar_imagenes(self):
        
        self.imagen_fondo = None     # imagen original del fondo (PIL)
        self._foto_fondo = None      # versión escalada al tamaño del panel (hay que conservar la referencia)
        try:
            if RUTA_FONDO.is_file():
                fondo = Image.open(RUTA_FONDO).convert("RGB")
                if ATENUAR_FONDO > 0:
                    fondo = Image.blend(fondo, Image.new("RGB", fondo.size, "white"), ATENUAR_FONDO)
                self.imagen_fondo = fondo
            if RUTA_VAGON.is_file():
                vagon = Image.open(RUTA_VAGON).convert("RGBA")           # RGBA conserva la transparencia del PNG
                caja = vagon.getchannel("A").getbbox()
                if caja:
                    vagon = vagon.crop(caja)                             # quita el margen transparente: los vagones se pegan bien
                alto = max(1, round(TAMANO_VAGON * vagon.height / vagon.width))
                self._generar_giros(vagon.resize((TAMANO_VAGON, alto), Image.Resampling.LANCZOS))
        except (OSError, ValueError) as error:
            print(f"Aviso: no se pudo cargar una imagen de {CARPETA_IMAGENES}: {error}")

    def _generar_giros(self, vagon):
       
       
        pasos = math.ceil(90 / PASO_ROTACION)
        angulos = sorted({max(-90, min(90, k * PASO_ROTACION)) for k in range(-pasos, pasos + 1)})
        for espejo, base in ((False, vagon), (True, ImageOps.mirror(vagon))):
            for angulo in angulos:
                giro = base.rotate(angulo, resample=Image.Resampling.BICUBIC, expand=True)
                self.fotos_vagon[(espejo, angulo)] = ImageTk.PhotoImage(giro)

    def _actualizar_fondo(self):
        
        ancho, alto = self.winfo_width(), self.winfo_height()
        if self.imagen_fondo is None or self.id_fondo is None or ancho < 10 or alto < 10:
            return
        if (ancho, alto) == self._tam_fondo:
            return
        self._foto_fondo = ImageTk.PhotoImage(ImageOps.fit(self.imagen_fondo, (ancho, alto),
                                                           Image.Resampling.BILINEAR))
        self.itemconfigure(self.id_fondo, image=self._foto_fondo, state="normal")
        self._tam_fondo = (ancho, alto)

    # ------------------------------------------------------------------ datos que se muestran
    def establecer_instancia(self, instancia):
        self.detener_animacion()
        self.delete("all")
        self.instancia, self.ruta, self.indice_inicio, self.avance = instancia, None, -1, None
        self.ids_vagones, self.vagones_visibles, self.giro_vagones, self._tam_fondo = [], 0, [], None
        self.id_fondo = self.create_image(0, 0, anchor="nw", state="hidden")   # primero: queda debajo de todo
        c = instancia.coordenadas
        self.min_x, self.max_x = float(c[:, 0].min()), float(c[:, 0].max())
        self.min_y, self.max_y = float(c[:, 1].min()), float(c[:, 1].max())
        # Los elementos se crean una sola vez (la ruta primero, para que quede debajo de los puntos)
        self.id_ruta = self.create_line(0, 0, 0, 0, fill=self.COLOR_RUTA, width=2, state="hidden")
        self.ids_nodos = [self.create_oval(0, 0, 0, 0, fill=self.COLOR_NODO, outline="")
                          for _ in range(instancia.tamano)]
        self.ids_etiquetas = [self.create_text(0, 0, text=e, anchor="sw", fill=self.COLOR_ETIQUETA,
                                               font=("Arial", 8)) for e in instancia.etiquetas]
        self.id_marcador = self.create_oval(0, 0, 0, 0, fill=self.COLOR_MARCADOR, outline="", state="hidden")
        self.id_info = self.create_text(10, 16, anchor="w", font=("Arial", 11, "bold"))
        self.necesita_ajuste = True
        self.vista_manual = False
        self._ajustar_vista()
        self._actualizar_fondo()
        self._actualizar_info()
        self._reposicionar()

    def establecer_ruta(self, ruta):
        self.ruta, self.avance = ruta, None
        self._actualizar_info()
        self._reposicionar_ruta()

    def establecer_inicio(self, indice):
        self.indice_inicio = indice
        for i, id_nodo in enumerate(self.ids_nodos):
            self.itemconfigure(id_nodo, fill=self.COLOR_INICIO if i == indice else self.COLOR_NODO)
        self._reposicionar()

    def restablecer_vista(self):
        self.necesita_ajuste = True
        self.vista_manual = False
        self._ajustar_vista()
        self._reposicionar()

    def _actualizar_info(self):
        if self.instancia is None:
            return
        texto = f"{self.instancia.nombre} - {self.instancia.tamano} ciudades"
        if self.ruta is not None:
            texto += f" | Longitud total: {self.instancia.longitud_ruta(self.ruta):.2f}"
        self.itemconfigure(self.id_info, text=texto)

    # ------------------------------------------------------------------ vista, zoom y paneo
    def _ajustar_vista(self):
        
        ancho, alto, margen = self.winfo_width(), self.winfo_height(), 40
        if self.instancia is None or ancho <= 2 * margen or alto <= 2 * margen:
            return
        rango_x = max(self.max_x - self.min_x, 1e-9)
        rango_y = max(self.max_y - self.min_y, 1e-9)
        self.escala = min((ancho - 2 * margen) / rango_x, (alto - 2 * margen) / rango_y)
        self.desplaz_x = margen + ((ancho - 2 * margen) - rango_x * self.escala) / 2
        self.desplaz_y = margen + ((alto - 2 * margen) - rango_y * self.escala) / 2
        self.necesita_ajuste = False

    def _al_cambiar_tamano(self, _evento):
        if self.instancia is not None and (self.necesita_ajuste or not self.vista_manual):
            self._ajustar_vista()       # mientras no se haya movido la vista, el mapa se mantiene centrado
            self._reposicionar()
        if self._id_redimension is not None:           # espera a que termine el cambio de tamaño
            self.after_cancel(self._id_redimension)
        self._id_redimension = self.after(120, self._actualizar_fondo)

    def _zoom(self, x, y, factor):
      
        if self.instancia is None:
            return
        mundo_x = (x - self.desplaz_x) / self.escala + self.min_x
        mundo_y = self.max_y - (y - self.desplaz_y) / self.escala
        self.escala *= factor
        self.desplaz_x = x - (mundo_x - self.min_x) * self.escala
        self.desplaz_y = y - (self.max_y - mundo_y) * self.escala
        self.necesita_ajuste = False
        self.vista_manual = True
        self._reposicionar()
    
    def _zoom_mac(self, evento):
    
        if self.instancia is None:
            return

        factor = 1.0 + (evento.delta / 1200)

        factor = max(0.90, min(1.10, factor))

        self._zoom(evento.x, evento.y, factor)
    
    def _presionar(self, evento):
        self._ultimo_arrastre = (evento.x, evento.y)

    def _arrastrar(self, evento):
        if self.instancia is None or self._ultimo_arrastre is None:
            return
        self.desplaz_x += evento.x - self._ultimo_arrastre[0]
        self.desplaz_y += evento.y - self._ultimo_arrastre[1]
        self._ultimo_arrastre = (evento.x, evento.y)
        self.necesita_ajuste = False
        self.vista_manual = True
        self._reposicionar()

    # ------------------------------------------------------------------ dibujo (solo se mueven elementos)
    def _reposicionar(self):
        
        if self.instancia is None:
            return
        c = self.instancia.coordenadas
        self.px = self.desplaz_x + (c[:, 0] - self.min_x) * self.escala
        self.py = self.desplaz_y + (self.max_y - c[:, 1]) * self.escala
        for i, (x, y) in enumerate(zip(self.px.tolist(), self.py.tolist())):
            r = 7 if i == self.indice_inicio else 4
            self.coords(self.ids_nodos[i], x - r, y - r, x + r, y + r)
            self.coords(self.ids_etiquetas[i], x + 6, y - 6)
        self._reposicionar_ruta()

    def _reposicionar_ruta(self):
        if self.ruta is None:
            self.itemconfigure(self.id_ruta, state="hidden")
            self.itemconfigure(self.id_marcador, state="hidden")
            self._ocultar_vagones(0)
            return
        n = len(self.ruta)
        indices = np.append(self.ruta, self.ruta[0])
        xs, ys = self.px[indices], self.py[indices]
        if self.avance is None:
            self.itemconfigure(self.id_marcador, state="hidden")
        else:
            k = min(int(self.avance), n)
            fraccion = self.avance - k
            xs, ys = xs[:k + 1], ys[:k + 1]
            if k < n:                                  # tramo parcial de la arista en curso
                xs = np.append(xs, self.px[indices[k]] + (self.px[indices[k + 1]] - self.px[indices[k]]) * fraccion)
                ys = np.append(ys, self.py[indices[k]] + (self.py[indices[k + 1]] - self.py[indices[k]]) * fraccion)
            if self.fotos_vagon:                       # con vagones, la cabeza del tren ya marca el avance
                self.itemconfigure(self.id_marcador, state="hidden")
            else:
                self.coords(self.id_marcador, xs[-1] - 6, ys[-1] - 6, xs[-1] + 6, ys[-1] + 6)
                self.itemconfigure(self.id_marcador, state="normal")
        if self.fotos_vagon:                          # tren de vagones sobre la ruta
            self._colocar_vagones(xs, ys)
            return
        if len(xs) < 2:
            xs, ys = np.append(xs, xs), np.append(ys, ys)
        self.coords(self.id_ruta, *np.column_stack([xs, ys]).ravel().tolist())
        self.itemconfigure(self.id_ruta, state="normal")

    def _colocar_vagones(self, xs, ys):
        
        if len(xs) < 2:
            self._ocultar_vagones(0)
            return
        dx, dy = np.diff(xs), np.diff(ys)
        longitudes = np.hypot(dx, dy)
        acumulado = np.concatenate(([0.0], np.cumsum(longitudes)))
        total = acumulado[-1]
        largo = float(TAMANO_VAGON)

        def punto(distancia):                          # posición sobre el recorrido a esa distancia del inicio
            i = np.clip(np.searchsorted(acumulado, distancia, side="right") - 1, 0, len(longitudes) - 1)
            t = (distancia - acumulado[i]) / np.maximum(longitudes[i], 1e-9)
            return xs[i] + dx[i] * t, ys[i] + dy[i] * t

        inicios = np.arange(0.0, total, largo + ESPACIO_VAGONES)      # dónde empieza cada vagón
        if inicios.size == 0:
            self._ocultar_vagones(0)
            return
        fines = np.minimum(inicios + largo, total)
        x0, y0 = punto(inicios)
        x1, y1 = punto(fines)
        vx, vy = x1 - x0, y1 - y0
        cuerda = np.maximum(np.hypot(vx, vy), 1e-9)
        completo = (fines - inicios) >= largo - 1e-6
        # Un vagón completo se centra en su cuerda; el último (en la animación) conserva su cola en la ruta
        cx = np.where(completo, (x0 + x1) / 2, x0 + vx / cuerda * largo / 2)
        cy = np.where(completo, (y0 + y1) / 2, y0 + vy / cuerda * largo / 2)
        angulo = np.degrees(np.arctan2(-vy, vx))       # antihorario (el eje y de la pantalla crece hacia abajo)
        espejo = np.abs(angulo) > 90                   # hacia la izquierda: imagen en espejo
        angulo = np.where(angulo > 90, angulo - 180, np.where(angulo < -90, angulo + 180, angulo))
        angulo = np.clip(np.round(angulo / PASO_ROTACION) * PASO_ROTACION, -90, 90).astype(int)

        visibles = ((cx > -largo) & (cx < self.winfo_width() + largo)
                    & (cy > -largo) & (cy < self.winfo_height() + largo))
        cx, cy, espejo, angulo = cx[visibles].tolist(), cy[visibles].tolist(), espejo[visibles].tolist(), angulo[visibles].tolist()

        while len(self.ids_vagones) < len(cx):
            nuevo = self.create_image(0, 0, image=next(iter(self.fotos_vagon.values())), state="hidden")
            self.tag_lower(nuevo, self.ids_nodos[0])    # por debajo de los puntos y las etiquetas
            self.ids_vagones.append(nuevo)
            self.giro_vagones.append(None)
        for k, (x, y, esp, ang) in enumerate(zip(cx, cy, espejo, angulo)):
            self.coords(self.ids_vagones[k], x, y)
            giro = (esp, ang)
            if self.giro_vagones[k] != giro:            # solo cambia la imagen si el vagón giró
                self.itemconfigure(self.ids_vagones[k], image=self.fotos_vagon[giro])
                self.giro_vagones[k] = giro
            if k >= self.vagones_visibles:
                self.itemconfigure(self.ids_vagones[k], state="normal")
        self._ocultar_vagones(len(cx))

    def _ocultar_vagones(self, desde):
        for k in range(desde, self.vagones_visibles):
            self.itemconfigure(self.ids_vagones[k], state="hidden")
        self.vagones_visibles = desde

    # ------------------------------------------------------------------ animación del recorrido
    def iniciar_animacion(self):
        if self.ruta is None:
            return
        self.detener_animacion()
        self.inicio_animacion = time.perf_counter()
        self._paso_animacion()

    def _paso_animacion(self):
       
        n = len(self.ruta)
        avance = n * (time.perf_counter() - self.inicio_animacion) / self.DURACION_ANIMACION
        if avance >= n:
            self.avance, self.id_animacion = None, None
        else:
            self.avance = avance
            self.id_animacion = self.after(15, self._paso_animacion)
        self._reposicionar_ruta()

    def detener_animacion(self):
        if self.id_animacion is not None:
            self.after_cancel(self.id_animacion)
            self.id_animacion = None
            self.avance = None
            self._reposicionar_ruta()


class VentanaPrincipal(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Problema del viajero")
        self.geometry("1150x800")
        self.minsize(1000, 620)

        self.instancia = None
        self.colonia = None
        self.resultado = None
        self.cola = queue.Queue()          # mensajes del hilo del algoritmo hacia la interfaz
        self.historial_vivo = []
        self.rutas_archivos = {}           # nombre mostrado -> ruta del archivo

        self.var_archivo = tk.StringVar()
        self.var_inicio = tk.StringVar(value="Aleatorio")
        self.var_hormigas = tk.IntVar(value=50)
        self.var_iteraciones = tk.IntVar(value=300)
        self.var_alfa = tk.DoubleVar(value=1.0)
        self.var_beta = tk.DoubleVar(value=3.0)
        self.var_rho = tk.DoubleVar(value=0.1)
        self.var_dos_opt = tk.BooleanVar(value=False)
        self.var_estado = tk.StringVar(value="Seleccione un dataset.")

        ttk.Label(self, textvariable=self.var_estado, anchor="w", relief="sunken").pack(side="bottom", fill="x")
        self._construir_controles()
        self._construir_pestanas()
        self._buscar_datasets()
        self.protocol("WM_DELETE_WINDOW", self._cerrar)

    # ------------------------------------------------------------------ construcción de la interfaz
    def _construir_controles(self):
        
        recuadro = tk.Frame(self, bg=COLOR_RECUADRO, highlightbackground=COLOR_BORDE, highlightthickness=1)
        recuadro.pack(side="bottom", fill="x", padx=6, pady=4)     # se empaqueta antes que las pestañas: conserva su sitio

        def nueva_fila():
            fila = tk.Frame(recuadro, bg=COLOR_RECUADRO)
            fila.pack(pady=4)                                      # sin 'fill': la fila queda centrada horizontalmente
            return fila

        def etiqueta(fila, texto):
            tk.Label(fila, text=texto, bg=COLOR_RECUADRO).pack(side="left", padx=(14, 4))

        def poner(widget, derecha=0):
            widget.pack(side="left", padx=(0, derecha))
            return widget

        fila1, fila2, fila3 = nueva_fila(), nueva_fila(), nueva_fila()

        # Fila 1: dataset, abrir archivo, nodo inicial, hormigas e iteraciones
        etiqueta(fila1, "Dataset")
        self.caja_archivo = poner(ttk.Combobox(fila1, textvariable=self.var_archivo, state="readonly", width=18), 6)
        self.caja_archivo.bind("<<ComboboxSelected>>", lambda _e: self._cargar_seleccionado())
        self.btn_abrir = poner(ttk.Button(fila1, text="Abrir archivo...", command=self._examinar))
        etiqueta(fila1, "Nodo inicial")
        self.caja_inicio = poner(ttk.Combobox(fila1, textvariable=self.var_inicio, state="readonly", width=18,
                                              values=["Aleatorio"]))
        self.caja_inicio.bind("<<ComboboxSelected>>", lambda _e: self._cambiar_inicio())
        etiqueta(fila1, "Hormigas")
        poner(ttk.Spinbox(fila1, from_=1, to=2000, textvariable=self.var_hormigas, width=8))
        etiqueta(fila1, "Iteraciones")
        poner(ttk.Spinbox(fila1, from_=1, to=100000, increment=10, textvariable=self.var_iteraciones, width=8))

        # Fila 2: parámetros del algoritmo
        etiqueta(fila2, "alfa (feromona)")
        poner(ttk.Spinbox(fila2, from_=0, to=10, increment=0.1, format="%.2f", textvariable=self.var_alfa, width=8))
        etiqueta(fila2, "beta (heurística)")
        poner(ttk.Spinbox(fila2, from_=0, to=10, increment=0.1, format="%.2f", textvariable=self.var_beta, width=8))
        etiqueta(fila2, "rho (evaporación)")
        poner(ttk.Spinbox(fila2, from_=0.01, to=1, increment=0.01, format="%.2f", textvariable=self.var_rho, width=8))
        tk.Checkbutton(fila2, text="Refinar con 2-opt", variable=self.var_dos_opt, bg=COLOR_RECUADRO,
                       activebackground=COLOR_RECUADRO, highlightthickness=0).pack(side="left", padx=(24, 0))

        # Fila 3: botones
        self.btn_ejecutar = poner(ttk.Button(fila3, text="Ejecutar ACO", command=self._ejecutar), 8)
        self.btn_detener = poner(ttk.Button(fila3, text="Detener", command=self._detener, state="disabled"), 8)
        self.btn_animar = poner(ttk.Button(fila3, text="Animar recorrido", command=self._animar, state="disabled"), 8)
        self.btn_vista = poner(ttk.Button(fila3, text="Restablecer vista", command=self._restablecer_vista))

    def _construir_pestanas(self):
       
        self.pestanas = ttk.Notebook(self)
        self.pestanas.pack(side="top", fill="both", expand=True, padx=6, pady=(6, 0))

        # Pestaña Mapa: navegación solo con el ratón (rueda = zoom, arrastrar = paneo)
        self.panel_mapa = PanelMapa(self.pestanas)
        self.pestanas.add(self.panel_mapa, text="Mapa")

        # Pestaña Convergencia: la gráfica se acomoda sola (layout "constrained") y queda centrada
        marco_conv = ttk.Frame(self.pestanas)
        self.figura_conv = Figure(figsize=(7, 5), layout="constrained")
        self.canvas_conv = FigureCanvasTkAgg(self.figura_conv, master=marco_conv)
        self.canvas_conv.get_tk_widget().pack(fill="both", expand=True)
        self.dibujo_conv = DibujoConvergencia(self.figura_conv.add_subplot(111))
        self.pestanas.add(marco_conv, text="Convergencia")

    def _restablecer_vista(self):
        self.panel_mapa.restablecer_vista()

    # ------------------------------------------------------------------ datasets
    def _buscar_datasets(self):
        if CARPETA_DATOS.is_dir():
            for archivo in sorted(CARPETA_DATOS.iterdir()):
                if archivo.is_file() and not archivo.name.startswith("."):
                    self.rutas_archivos[archivo.name] = archivo
        self.caja_archivo["values"] = list(self.rutas_archivos)
        if self.rutas_archivos:
            self.var_archivo.set(next(iter(self.rutas_archivos)))
            self._cargar_seleccionado()
        else:
            self.var_estado.set("No hay archivos en la carpeta datos/. Use 'Abrir archivo...'.")

    def _examinar(self):
        ruta = filedialog.askopenfilename(initialdir=CARPETA_DATOS, title="Seleccione un dataset")
        if ruta:
            nombre = Path(ruta).name
            self.rutas_archivos[nombre] = Path(ruta)
            self.caja_archivo["values"] = list(self.rutas_archivos)
            self.var_archivo.set(nombre)
            self._cargar_seleccionado()

    def _cargar_seleccionado(self):
        ruta = self.rutas_archivos.get(self.var_archivo.get())
        if ruta is None:
            return
        try:
            instancia = cargar_instancia(ruta)
        except ErrorDatos as error:
            messagebox.showerror("Error en los datos", str(error))
            return
        self.instancia, self.resultado = instancia, None
        self.panel_mapa.establecer_instancia(instancia)
        self.dibujo_conv.actualizar([])
        self.caja_inicio["values"] = ["Aleatorio"] + instancia.etiquetas
        self.var_inicio.set("Aleatorio")
        self.btn_animar.state(["disabled"])
        self.canvas_conv.draw_idle()
        avisos = f" ({len(instancia.advertencias)} avisos de datos)" if instancia.advertencias else ""
        self.var_estado.set(f"{instancia.nombre}: {instancia.tamano} ciudades cargadas{avisos}")

    def _cambiar_inicio(self):
        if self.instancia is not None:
            self.panel_mapa.establecer_inicio(self.caja_inicio.current() - 1)

    # ------------------------------------------------------------------ ejecución del algoritmo
    def _ejecutar(self):
        if self.instancia is None:
            messagebox.showinfo("Sin datos", "Primero cargue un dataset válido.")
            return
        try:
            parametros = ParametrosAco(
                hormigas=self.var_hormigas.get(), iteraciones=self.var_iteraciones.get(),
                alfa=self.var_alfa.get(), beta=self.var_beta.get(), rho=self.var_rho.get(),
                nodo_inicial=self.caja_inicio.current() - 1, semilla=secrets.randbits(32),
                usar_dos_opt=self.var_dos_opt.get())
        except (ValueError, tk.TclError) as error:
            messagebox.showwarning("Parámetros inválidos", str(error))
            return
        self.panel_mapa.detener_animacion()
        self.colonia = ColoniaHormigas(self.instancia, parametros)
        self.historial_vivo = []
        self.cola = queue.Queue()
        self._bloquear(True)
        threading.Thread(target=self._trabajo, args=(self.colonia, self.cola), daemon=True).start()
        self.after(100, self._sondear)

    @staticmethod
    def _trabajo(colonia, cola):
       
        try:
            resultado = colonia.ejecutar(
                lambda it, mejor_it, mejor, ruta: cola.put(("avance", it, mejor, ruta.copy())))
            cola.put(("fin", resultado))
        except Exception as error:  # se informa a la interfaz
            cola.put(("error", error))

    def _sondear(self):
       
        ultimo, fin = None, None
        try:
            while True:
                mensaje = self.cola.get_nowait()
                if mensaje[0] == "avance":
                    self.historial_vivo.append(mensaje[2])
                    ultimo = mensaje
                else:
                    fin = mensaje
        except queue.Empty:
            pass
        if ultimo is not None:
            self.dibujo_conv.actualizar(self.historial_vivo)
            self.canvas_conv.draw_idle()
            self.panel_mapa.establecer_ruta(ultimo[3])
            self.var_estado.set(f"Iteración {ultimo[1]}/{self.colonia.parametros.iteraciones} "
                                f"- mejor longitud: {ultimo[2]:.2f}")
        if fin is None:
            self.after(100, self._sondear)
        elif fin[0] == "error":
            self._bloquear(False)
            messagebox.showerror("Error", f"Falló la ejecución: {fin[1]}")
        else:
            self._terminar(fin[1])

    def _terminar(self, resultado):
        self.resultado = resultado
        self._bloquear(False)
        self.btn_animar.state(["!disabled"])
        self.panel_mapa.establecer_inicio(resultado.nodo_inicial)
        self.panel_mapa.establecer_ruta(resultado.mejor_ruta)
        self.dibujo_conv.actualizar(resultado.historial_mejor)
        self.canvas_conv.draw_idle()
        texto = (f"Listo. Mejor longitud: {resultado.mejor_longitud:.2f} (iteración {resultado.iteracion_hallazgo}, "
                 f"nodo inicial {self.instancia.etiquetas[resultado.nodo_inicial]}, {resultado.segundos:.2f} s).")
        try:
            exportar_todo(CARPETA_SALIDA, self.instancia, resultado)
            texto += " Reporte en la carpeta salida/"
        except OSError as error:
            messagebox.showerror("Error al guardar", f"No se pudo escribir el reporte: {error}")
        self.var_estado.set(texto)

    def _detener(self):
        if self.colonia is not None:
            self.colonia.cancelar()

    def _bloquear(self, ejecutando: bool):
        self.btn_ejecutar.state(["disabled" if ejecutando else "!disabled"])
        self.btn_detener.state(["!disabled" if ejecutando else "disabled"])
        self.btn_abrir.state(["disabled" if ejecutando else "!disabled"])
        self.caja_archivo.state(["disabled"] if ejecutando else ["!disabled", "readonly"])

    def _animar(self):
        if self.resultado is not None:
            self.pestanas.select(0)
            self.panel_mapa.iniciar_animacion()

    def _cerrar(self):
        self._detener()
        self.panel_mapa.detener_animacion()
        self.destroy()
