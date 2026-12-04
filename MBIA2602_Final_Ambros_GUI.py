import base64
import csv
import io
import json
import os
import re
import socket

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import threading
import time
import tkinter as tk
import unicodedata
import webbrowser
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from tkinter import filedialog, scrolledtext, ttk

import joblib
import nltk
import numpy as np
import tensorflow as tf
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
from PIL import Image, ImageTk
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import FunctionTransformer  # noqa: F401
from tensorflow.keras.utils import img_to_array, load_img


# --- Preprocesamiento global requerido por clasificador_texto.pkl ---
nltk.download("stopwords", quiet=True)
palabras_clave = {
    "no", "ni", "nunca", "cuando", "cuanto", "cuantos", "cuantas",
    "como", "donde", "que", "quien", "para", "ya", "antes", "hasta",
    "otro", "otros", "otra", "otras", "esta", "estan",
}
vacias = set(stopwords.words("spanish")) - palabras_clave
raiz = SnowballStemmer("spanish")


def quitar_acentos(s):
    return "".join(
        c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn"
    )


def preprocesar(textos):
    def limpiar_texto(s):
        s_norm = quitar_acentos(str(s).lower())
        return " ".join(
            raiz.stem(t)
            for t in re.findall(r"\b\w+\b", s_norm)
            if t not in vacias
        )

    return textos.map(limpiar_texto) if hasattr(textos, "map") else [limpiar_texto(s) for s in textos]


RESPUESTAS_INTENCION = {
    "saludo_inicial": "¡Hola! Bienvenido al asistente de Tool Room. Puedes consultar tu orden de trabajo o subir una imagen de la herramienta.",
    "consulta_estatus_produccion": "Tu orden se encuentra en proceso dentro de Tool Room. Si deseas identificar una herramienta/pieza, sube una imagen.",
    "consulta_fecha_entrega": "La fecha estimada de entrega depende de la prioridad de tu orden en Tool Room. Puedes adjuntar una foto si necesitas verificar una pieza.",
    "consulta_aprobacion_orden": "Validando estado de aprobación de tu orden de trabajo. También puedes adjuntar una imagen para asociarla a la solicitud.",
    "consulta_posicion_en_cola": "Tu orden está registrada en la cola de atención de Tool Room.",
    "solicitud_adelanto_entrega": "Se ha registrado tu solicitud de adelanto de entrega para revisión del supervisor de Tool Room.",
    "consulta_trabajo_terminado": "Verificando si el trabajo ya fue marcado como terminado en Tool Room.",
    "consulta_disponibilidad_sabado": "La disponibilidad en sábado está sujeta a programación de turno en Tool Room.",
    "consulta_costo_trabajo": "El costo del trabajo se calcula según materiales y horas máquina asignadas a la orden.",
    "consulta_informacion_restringida_terceros": "Por políticas de seguridad, la información detallada de órdenes de terceros está restringida.",
    "cierre_conversacion": "Hasta luego. Gracias por usar el asistente de Tool Room.",
    "fuera_de_dominio": "Esa consulta está fuera de mi alcance en Tool Room. Puedo ayudarte con el estatus de tu orden, fecha de entrega, posición en cola, aprobaciones, costo o disponibilidad en sábado.",
}

TARGET_SIZE = (224, 224)
UMBRAL_CONFIANZA = 0.60
UMBRAL_TEXTO = 0.45


def predecir_intencion(modelo_texto, mensaje):
    if hasattr(modelo_texto, "predict_proba"):
        probs = modelo_texto.predict_proba([mensaje])[0]
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        intencion = str(modelo_texto.classes_[idx])
        if conf < UMBRAL_TEXTO:
            return "fuera_de_dominio", conf
        return intencion, conf
    return str(modelo_texto.predict([mensaje])[0]), 1.0


class ToolRoomApp:
    def __init__(self, root):
        self.root = root
        self.url_web = None
        self.httpd = None
        self.model_lock = threading.Lock()
        self.root.title("Tool Room — Chatbot y Clasificador Visual (MBIA2602)")
        self.root.geometry("1120x700")
        self.root.minsize(940, 600)
        self.root.configure(bg="#F4F6F9")
        self.root.protocol("WM_DELETE_WINDOW", self._al_cerrar)

        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.ruta_texto = os.path.join(self.base_dir, "Modelos", "clasificador_texto.pkl")
        self.ruta_imagen = os.path.join(self.base_dir, "Modelos", "clasificador_imagenes.keras")
        self.ruta_imagenes = os.path.join(self.base_dir, "Datos", "Imagenes")
        self.ruta_csv = os.path.join(self.base_dir, "Datos", "CSV_Intenciones", "Intenciones.csv")

        self.modelo_texto = None
        self.modelo_img = None
        self.clases_imagenes = []
        self.modelos_listos = False
        self.ocupado = False
        self._anim_id = None
        self._anim_texto_base = ""
        self._anim_paso = 0
        self.interaccion = 1
        self.preview_photo = None

        self._configurar_estilos()
        self._construir_ui()
        self._cargar_info_proyecto()
        self._iniciar_animacion("Cargando modelos")

        threading.Thread(target=self._cargar_modelos, daemon=True).start()

    def _configurar_estilos(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#F4F6F9")
        style.configure("Card.TFrame", background="#FFFFFF", relief="flat")
        style.configure("Header.TLabel", background="#1E293B", foreground="#FFFFFF", font=("Segoe UI", 14, "bold"))
        style.configure("SubHeader.TLabel", background="#1E293B", foreground="#CBD5E1", font=("Segoe UI", 9))
        style.configure("Title.TLabel", background="#FFFFFF", foreground="#0F172A", font=("Segoe UI", 11, "bold"))
        style.configure("Body.TLabel", background="#FFFFFF", foreground="#334155", font=("Segoe UI", 9))
        style.configure("Accent.TButton", font=("Segoe UI", 9, "bold"), padding=6)
        style.configure("TNotebook", background="#F4F6F9")
        style.configure("TNotebook.Tab", font=("Segoe UI", 9, "bold"), padding=(12, 6))

    def _construir_ui(self):
        # Barra superior
        header = tk.Frame(self.root, bg="#1E293B", height=64)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        header_left = tk.Frame(header, bg="#1E293B")
        header_left.pack(side="left", padx=16, pady=10)
        ttk.Label(header_left, text="Tool Room — Asistente de Órdenes de Trabajo", style="Header.TLabel").pack(anchor="w")
        ttk.Label(
            header_left,
            text="Clasificación de intenciones (NLP) + Reconocimiento de herramientas (CNN)",
            style="SubHeader.TLabel",
        ).pack(anchor="w")

        header_right = tk.Frame(header, bg="#1E293B")
        header_right.pack(side="right", padx=16, pady=8)

        self.lbl_estado = tk.Label(
            header_right,
            text="Cargando modelos...",
            bg="#F59E0B",
            fg="#1E293B",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4,
        )
        self.lbl_estado.pack(anchor="e")

        self.progress_bar = ttk.Progressbar(
            header_right,
            mode="indeterminate",
            length=150,
        )
        self.progress_bar.pack(anchor="e", pady=(4, 0))

        self.btn_web = tk.Button(
            header,
            text="Iniciando Web...",
            command=lambda: self.url_web and webbrowser.open(self.url_web),
            bg="#2563EB",
            fg="#FFFFFF",
            activebackground="#1D4ED8",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4,
            cursor="hand2",
        )
        self.btn_web.pack(side="right", padx=(0, 8))

        # Contenedor principal dividido en 2 columnas
        main_pane = ttk.PanedWindow(self.root, orient="horizontal")
        main_pane.pack(fill="both", expand=True, padx=12, pady=12)

        # === PANEL IZQUIERDO: CHATBOT ===
        left_frame = tk.Frame(main_pane, bg="#FFFFFF", bd=1, relief="solid")
        main_pane.add(left_frame, weight=3)

        chat_top = tk.Frame(left_frame, bg="#FFFFFF")
        chat_top.pack(fill="x", padx=12, pady=(10, 4))
        ttk.Label(chat_top, text="Conversación", style="Title.TLabel").pack(side="left")
        self.lbl_interaccion = ttk.Label(chat_top, text="Interacción #1", style="Body.TLabel")
        self.lbl_interaccion.pack(side="right")

        self.chat_log = scrolledtext.ScrolledText(
            left_frame,
            wrap="word",
            state="disabled",
            font=("Segoe UI", 10),
            bg="#F8FAFC",
            fg="#0F172A",
            relief="flat",
            padx=10,
            pady=10,
        )
        self.chat_log.pack(fill="both", expand=True, padx=12, pady=6)
        self.chat_log.tag_config("user", foreground="#1D4ED8", font=("Segoe UI", 10, "bold"))
        self.chat_log.tag_config("bot", foreground="#0F766E", font=("Segoe UI", 10, "bold"))
        self.chat_log.tag_config("intent", foreground="#64748B", font=("Segoe UI", 8, "italic"))
        self.chat_log.tag_config("warn", foreground="#B45309", font=("Segoe UI", 9, "bold"))
        self.chat_log.tag_config("sys", foreground="#475569", font=("Segoe UI", 9))

        # Botones rápidos de ejemplo
        quick_frame = tk.Frame(left_frame, bg="#FFFFFF")
        quick_frame.pack(fill="x", padx=12, pady=(0, 6))
        ejemplos = [
            ("Saludo", "Hola, necesito ayuda con mi orden"),
            ("Estatus", "¿Cómo va el avance de producción de mi trabajo?"),
            ("Fecha entrega", "¿Cuándo está programada la entrega de mi pedido?"),
            ("Prueba Test", "haz prueba de imagen"),
            ("Salir", "gracias"),
        ]
        for etiqueta, texto in ejemplos:
            btn = ttk.Button(
                quick_frame,
                text=etiqueta,
                command=lambda t=texto: self._enviar_texto_rapido(t),
            )
            btn.pack(side="left", padx=(0, 6))

        # Entrada de mensaje + botones
        input_frame = tk.Frame(left_frame, bg="#FFFFFF")
        input_frame.pack(fill="x", padx=12, pady=(4, 12))

        self.entry_msg = ttk.Entry(input_frame, font=("Segoe UI", 10))
        self.entry_msg.pack(side="left", fill="x", expand=True, ipady=4)
        self.entry_msg.bind("<Return>", lambda _e: self.enviar_mensaje())

        self.btn_enviar = ttk.Button(
            input_frame,
            text="Enviar",
            style="Accent.TButton",
            command=self.enviar_mensaje,
            state="disabled",
        )
        self.btn_enviar.pack(side="left", padx=(8, 4))

        self.btn_subir = ttk.Button(
            input_frame,
            text="Clasificar Imagen...",
            command=self.seleccionar_y_clasificar,
            state="disabled",
        )
        self.btn_subir.pack(side="left")

        # === PANEL DERECHO: PESTAÑAS DEL PROYECTO ===
        right_frame = ttk.Frame(main_pane)
        main_pane.add(right_frame, weight=2)

        self.notebook = ttk.Notebook(right_frame)
        self.notebook.pack(fill="both", expand=True)

        self._construir_tab_imagen()
        self._construir_tab_evaluacion()
        self._construir_tab_proyecto()

    def _construir_tab_imagen(self):
        tab = tk.Frame(self.notebook, bg="#FFFFFF")
        self.notebook.add(tab, text="Clasificador Visual")

        btn_bar = tk.Frame(tab, bg="#FFFFFF")
        btn_bar.pack(fill="x", padx=12, pady=10)
        self.btn_tab_img = ttk.Button(
            btn_bar,
            text="Seleccionar Imagen(es)",
            style="Accent.TButton",
            command=self.seleccionar_y_clasificar,
            state="disabled",
        )
        self.btn_tab_img.pack(side="left")

        self.btn_demo_test = ttk.Button(
            btn_bar,
            text="Probar imagen de Test",
            command=self.probar_imagen_test,
            state="disabled",
        )
        self.btn_demo_test.pack(side="left", padx=(8, 0))

        # Área de vista previa
        self.lbl_preview = tk.Label(
            tab,
            text="Aquí se mostrará la imagen seleccionada\n(224×224 para el modelo)",
            bg="#F1F5F9",
            fg="#64748B",
            font=("Segoe UI", 9),
            width=36,
            height=13,
            relief="groove",
        )
        self.lbl_preview.pack(padx=12, pady=6, fill="x")

        self.lbl_resultado_img = tk.Label(
            tab,
            text="Sin imagen evaluada.",
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Segoe UI", 10, "bold"),
            wraplength=360,
            justify="left",
        )
        self.lbl_resultado_img.pack(padx=12, pady=(6, 8), anchor="w")

        # Contenedor de barras de probabilidad por clase
        self.probs_frame = tk.Frame(tab, bg="#FFFFFF")
        self.probs_frame.pack(fill="x", padx=12, pady=4)
        self.prob_bars = {}

    def _construir_tab_evaluacion(self):
        tab = tk.Frame(self.notebook, bg="#FFFFFF")
        self.notebook.add(tab, text="Evaluación (Test)")

        top = tk.Frame(tab, bg="#FFFFFF")
        top.pack(fill="x", padx=12, pady=10)
        ttk.Label(top, text="Evaluación masiva en Datos/Imagenes/Test", style="Title.TLabel").pack(anchor="w")

        self.btn_eval = ttk.Button(
            top,
            text="Ejecutar Prueba de Imagen (Test)",
            style="Accent.TButton",
            command=self.ejecutar_prueba_test,
            state="disabled",
        )
        self.btn_eval.pack(anchor="w", pady=(8, 0))

        self.txt_eval = scrolledtext.ScrolledText(
            tab,
            wrap="none",
            state="disabled",
            font=("Consolas", 9),
            bg="#0F172A",
            fg="#E2E8F0",
            padx=10,
            pady=10,
        )
        self.txt_eval.pack(fill="both", expand=True, padx=12, pady=(4, 12))

    def _construir_tab_proyecto(self):
        tab = tk.Frame(self.notebook, bg="#FFFFFF")
        self.notebook.add(tab, text="Info del Proyecto")

        self.txt_info = scrolledtext.ScrolledText(
            tab,
            wrap="word",
            state="disabled",
            font=("Segoe UI", 9),
            bg="#F8FAFC",
            fg="#1E293B",
            padx=12,
            pady=12,
        )
        self.txt_info.pack(fill="both", expand=True, padx=12, pady=12)

    # --- Carga inicial ---
    def _cargar_modelos(self):
        try:
            self.modelo_texto = joblib.load(self.ruta_texto)
            self.modelo_img = tf.keras.models.load_model(self.ruta_imagen)

            train_ds_temp = tf.keras.utils.image_dataset_from_directory(
                os.path.join(self.ruta_imagenes, "Train"),
                image_size=TARGET_SIZE,
                batch_size=16,
                verbose=0,
            )
            self.clases_imagenes = train_ds_temp.class_names
            # Warm-up del grafo de TensorFlow una sola vez para Desktop y Web
            self.modelo_img.predict(
                np.zeros((1, TARGET_SIZE[0], TARGET_SIZE[1], 3), dtype=np.float32),
                verbose=0,
            )
            self.root.after(0, self._al_cargar_modelos_ok)
        except Exception as exc:
            err = str(exc)
            self.root.after(0, lambda m=err: self._al_cargar_modelos_error(m))

    def _iniciar_animacion(self, texto_base):
        self._detener_animacion()
        self._anim_texto_base = texto_base
        self._anim_paso = 0
        self.lbl_estado.config(bg="#F59E0B", fg="#1E293B")
        self.progress_bar.pack(anchor="e", pady=(4, 0))
        self.progress_bar.start(12)
        self._tick_animacion()

    def _tick_animacion(self):
        puntos = "." * ((self._anim_paso % 3) + 1)
        self.lbl_estado.config(text=f"{self._anim_texto_base}{puntos}")
        self._anim_paso += 1
        self._anim_id = self.root.after(350, self._tick_animacion)

    def _detener_animacion(self):
        if self._anim_id is not None:
            self.root.after_cancel(self._anim_id)
            self._anim_id = None
        self.progress_bar.stop()
        self.progress_bar.pack_forget()

    def _set_ocupado(self, ocupado, mensaje="Procesando"):
        self.ocupado = ocupado
        estado_btns = "disabled" if (ocupado or not self.modelos_listos) else "normal"
        for btn in (self.btn_enviar, self.btn_subir, self.btn_tab_img, self.btn_demo_test, self.btn_eval):
            btn.config(state=estado_btns)

        if ocupado:
            self._iniciar_animacion(mensaje)
        else:
            self._detener_animacion()
            if self.modelos_listos:
                self.lbl_estado.config(text="Modelos listos", bg="#22C55E", fg="#FFFFFF")

    def _al_cargar_modelos_ok(self):
        self.modelos_listos = True
        self._set_ocupado(False)

        # Crear barras de probabilidad para cada clase
        for widget in self.probs_frame.winfo_children():
            widget.destroy()
        self.prob_bars.clear()

        for clase in self.clases_imagenes:
            fila = tk.Frame(self.probs_frame, bg="#FFFFFF")
            fila.pack(fill="x", pady=3)
            lbl = tk.Label(fila, text=clase, width=15, anchor="w", bg="#FFFFFF", fg="#334155", font=("Segoe UI", 9))
            lbl.pack(side="left")
            bar = ttk.Progressbar(fila, maximum=100, length=160)
            bar.pack(side="left", fill="x", expand=True, padx=6)
            pct = tk.Label(fila, text="0.0%", width=7, anchor="e", bg="#FFFFFF", fg="#475569", font=("Segoe UI", 9))
            pct.pack(side="right")
            self.prob_bars[clase] = (bar, pct)

        self._agregar_chat("Bot", "Modelos cargados correctamente. Escribe tu consulta o selecciona una imagen.", "bot")

    def _al_cargar_modelos_error(self, error_msg):
        self._detener_animacion()
        self.lbl_estado.config(text="Error al cargar", bg="#EF4444", fg="#FFFFFF")
        self._agregar_chat("Sistema", f"No se pudieron cargar los modelos: {error_msg}", "warn")

    def _cargar_info_proyecto(self):
        lineas = ["=== RESUMEN DEL PROYECTO MBIA2602 (Tool Room) ===\n"]

        # Modelos
        lineas.append("1. Modelos:")
        for nombre, ruta in [("Texto (NLP)", self.ruta_texto), ("Imágenes (CNN)", self.ruta_imagen)]:
            if os.path.isfile(ruta):
                mb = os.path.getsize(ruta) / (1024 * 1024)
                lineas.append(f"   • {nombre}: {os.path.basename(ruta)} ({mb:.2f} MB)")
            else:
                lineas.append(f"   • {nombre}: NO ENCONTRADO ({ruta})")

        # Intenciones CSV
        lineas.append("\n2. Dataset de Intenciones (Datos/CSV_Intenciones/Intenciones.csv):")
        if os.path.isfile(self.ruta_csv):
            with open(self.ruta_csv, encoding="utf-8-sig", newline="") as f:
                conteo = Counter(row["intencion"] for row in csv.DictReader(f) if row.get("intencion"))
            lineas.append(f"   Total de ejemplos: {sum(conteo.values())} | Clases: {len(conteo)}")
            for intencion, cant in conteo.items():
                lineas.append(f"   • {intencion}: {cant}")
        else:
            lineas.append("   No se encontró Intenciones.csv")

        # Imágenes
        lineas.append("\n3. Dataset de Imágenes (Datos/Imagenes):")
        for split in ("Train", "Val", "Test"):
            ruta_split = os.path.join(self.ruta_imagenes, split)
            if os.path.isdir(ruta_split):
                clases = sorted(d for d in os.listdir(ruta_split) if os.path.isdir(os.path.join(ruta_split, d)))
                detalle = ", ".join(
                    f"{c}: {len(os.listdir(os.path.join(ruta_split, c)))}" for c in clases
                )
                lineas.append(f"   • {split}: {detalle}")

        lineas.append(f"\n4. Parámetros de inferencia visual:")
        lineas.append(f"   • Tamaño de entrada: {TARGET_SIZE[0]}×{TARGET_SIZE[1]} px")
        lineas.append(f"   • Umbral de confianza mínimo: {int(UMBRAL_CONFIANZA * 100)}%")

        self.txt_info.config(state="normal")
        self.txt_info.delete("1.0", "end")
        self.txt_info.insert("end", "\n".join(lineas))
        self.txt_info.config(state="disabled")

    # --- Helpers de UI ---
    def _agregar_chat(self, emisor, texto, tag="sys"):
        self.chat_log.config(state="normal")
        if emisor:
            self.chat_log.insert("end", f"{emisor}: ", tag)
            self.chat_log.insert("end", f"{texto}\n")
        else:
            self.chat_log.insert("end", f"{texto}\n", tag)
        self.chat_log.see("end")
        self.chat_log.config(state="disabled")

    def _enviar_texto_rapido(self, texto):
        if not self.modelos_listos or self.ocupado:
            return
        self.entry_msg.delete(0, "end")
        self.entry_msg.insert(0, texto)
        self.enviar_mensaje()

    # --- Lógica del Chatbot ---
    def enviar_mensaje(self):
        if not self.modelos_listos or self.ocupado:
            return
        mensaje = self.entry_msg.get().strip()
        if not mensaje:
            return

        self.entry_msg.delete(0, "end")
        self._agregar_chat("Tú", mensaje, "user")

        if mensaje.lower() == "haz prueba de imagen":
            self.ejecutar_prueba_test()
            self._avanzar_interaccion()
            return

        self._set_ocupado(True, "Analizando consulta")

        def _worker():
            try:
                with self.model_lock:
                    intencion, conf = predecir_intencion(self.modelo_texto, mensaje)
                self.root.after(0, lambda i=intencion, c=conf: self._al_predecir_texto(i, c))
            except Exception as exc:
                err = str(exc)
                self.root.after(0, lambda m=err: self._al_error_texto(m))

        threading.Thread(target=_worker, daemon=True).start()

    def _al_predecir_texto(self, intencion, conf=1.0):
        self._set_ocupado(False)
        self._agregar_chat("", f"   [Intención detectada: {intencion} ({conf * 100:.1f}%)]", "intent")

        respuesta = RESPUESTAS_INTENCION.get(
            intencion,
            "He registrado tu consulta. Si deseas, puedes adjuntar una imagen de la herramienta.",
        )
        self._agregar_chat("Bot", respuesta, "bot")

        if intencion in ("salir", "cierre", "cierre_conversacion"):
            self._agregar_chat("Sistema", "Conversación finalizada. Puedes seguir consultando o cerrar la ventana.", "sys")
        else:
            self._agregar_chat("Sistema", "Usa 'Clasificar Imagen...' si deseas analizar una fotografía ahora.", "sys")

        self._avanzar_interaccion()

    def _al_error_texto(self, err):
        self._set_ocupado(False)
        self._agregar_chat("Sistema", f"Error al analizar el mensaje: {err}", "warn")

    def _avanzar_interaccion(self):
        self.interaccion += 1
        self.lbl_interaccion.config(text=f"Interacción #{self.interaccion}")

    # --- Clasificación de imágenes (asíncrona) ---
    def seleccionar_y_clasificar(self):
        if not self.modelos_listos or self.ocupado:
            return
        rutas = filedialog.askopenfilenames(
            title="Selecciona una o más imágenes",
            filetypes=[
                ("Imágenes", "*.jpg *.jpeg *.png *.bmp *.webp *.gif"),
                ("Todos los archivos", "*.*"),
            ],
        )
        if not rutas:
            self._agregar_chat("Bot", "No se seleccionó ninguna imagen.", "warn")
            return

        self._procesar_imagenes_async(list(rutas))

    def probar_imagen_test(self):
        if not self.modelos_listos or self.ocupado:
            return
        ruta_test = os.path.join(self.ruta_imagenes, "Test")
        ruta = filedialog.askopenfilename(
            title="Selecciona una imagen de Test",
            initialdir=ruta_test if os.path.isdir(ruta_test) else self.base_dir,
            filetypes=[
                ("Imágenes", "*.jpg *.jpeg *.png *.bmp *.webp *.gif"),
                ("Todos los archivos", "*.*"),
            ],
        )
        if ruta:
            self._procesar_imagenes_async([ruta])

    def _procesar_imagenes_async(self, rutas):
        total = len(rutas)
        self.notebook.select(0)
        self._set_ocupado(True, "Procesando imagen" if total == 1 else f"Procesando {total} imágenes")
        self.lbl_resultado_img.config(text="Cargando y clasificando imagen(es)...", fg="#B45309")
        self._agregar_chat("Sistema", f"Cargando y procesando {total} imagen(es)...", "sys")

        def _worker():
            for idx, ruta_archivo in enumerate(rutas, start=1):
                if not os.path.isfile(ruta_archivo):
                    self.root.after(
                        0,
                        lambda r=ruta_archivo: self._agregar_chat("Bot", f"No se encontró el archivo '{r}'.", "warn"),
                    )
                    continue

                if total > 1:
                    self.root.after(
                        0,
                        lambda i=idx, t=total: self._iniciar_animacion(f"Procesando imagen {i}/{t}"),
                    )

                try:
                    t0 = time.perf_counter()
                    pil_img = Image.open(ruta_archivo)
                    pil_img.thumbnail((300, 220))
                    pil_copy = pil_img.copy()

                    img = load_img(ruta_archivo, target_size=TARGET_SIZE)
                    x = img_to_array(img)
                    x = np.expand_dims(x, axis=0)
                    with self.model_lock:
                        prob = self.modelo_img.predict(x, verbose=0)[0]
                    duracion = time.perf_counter() - t0

                    self.root.after(
                        0,
                        lambda r=ruta_archivo, p_img=pil_copy, pr=prob, dt=duracion: self._mostrar_resultado_imagen(r, p_img, pr, dt),
                    )
                except Exception as exc:
                    err = str(exc)
                    self.root.after(
                        0,
                        lambda r=ruta_archivo, m=err: self._agregar_chat(
                            "Bot", f"Error al procesar '{r}': {m}", "warn"
                        ),
                    )

            self.root.after(0, lambda: self._set_ocupado(False))

        threading.Thread(target=_worker, daemon=True).start()

    def _mostrar_resultado_imagen(self, ruta_archivo, pil_img, prob, duracion=0.0):
        self.preview_photo = ImageTk.PhotoImage(pil_img)
        self.lbl_preview.config(image=self.preview_photo, text="", width=0, height=0)

        confianza = float(np.max(prob))
        clase_pred_idx = int(np.argmax(prob))
        nombre_clase = self.clases_imagenes[clase_pred_idx]
        nombre_archivo = os.path.basename(ruta_archivo)

        for idx, clase in enumerate(self.clases_imagenes):
            valor = float(prob[idx]) * 100.0
            bar, pct = self.prob_bars[clase]
            bar["value"] = valor
            pct.config(text=f"{valor:.1f}%")

        if confianza < UMBRAL_CONFIANZA:
            msg = (
                f"[{nombre_archivo}] Sin suficiente certeza ({confianza * 100:.2f}%). "
                f"Prueba con una foto más clara o solicita revisión humana. (Tiempo: {duracion:.3f} s)"
            )
            self.lbl_resultado_img.config(text=msg, fg="#B45309")
            self._agregar_chat("Bot", msg, "warn")
        else:
            msg = f"[{nombre_archivo}] Clasificada como '{nombre_clase}' ({confianza * 100:.2f}% de certeza) en {duracion:.3f} s."
            self.lbl_resultado_img.config(text=msg, fg="#0F766E")
            self._agregar_chat("Bot", msg, "bot")

    # --- Evaluación masiva en Test ---
    def ejecutar_prueba_test(self):
        if not self.modelos_listos or self.ocupado:
            return
        self._set_ocupado(True, "Evaluando carpeta Test")
        self._agregar_chat("Sistema", "Ejecutando evaluación masiva en Datos/Imagenes/Test...", "sys")
        self.notebook.select(1)

        def _worker():
            try:
                test_ds = tf.keras.utils.image_dataset_from_directory(
                    os.path.join(self.ruta_imagenes, "Test"),
                    image_size=TARGET_SIZE,
                    batch_size=16,
                    shuffle=False,
                    verbose=0,
                )
                y_real = np.concatenate([y.numpy() for _, y in test_ds])
                with self.model_lock:
                    prob = self.modelo_img.predict(test_ds, verbose=0)
                y_pred = np.argmax(prob, axis=1)

                reporte = classification_report(
                    y_real, y_pred, target_names=test_ds.class_names, zero_division=0
                )
                matriz = confusion_matrix(y_real, y_pred)
                salida = f"Reporte de Clasificación:\n{reporte}\nMatriz de Confusión:\n{matriz}\n"
                self.root.after(0, lambda s=salida: self._mostrar_eval(s))
            except Exception as exc:
                err = str(exc)
                self.root.after(0, lambda m=err: self._mostrar_eval(f"Error en evaluación: {m}\n"))

        threading.Thread(target=_worker, daemon=True).start()

    def _mostrar_eval(self, texto):
        self.txt_eval.config(state="normal")
        self.txt_eval.delete("1.0", "end")
        self.txt_eval.insert("end", texto)
        self.txt_eval.config(state="disabled")
        self._set_ocupado(False)
        self._agregar_chat("Bot", "Evaluación en carpeta Test completada (revisa la pestaña 'Evaluación (Test)').", "bot")


    def _al_cerrar(self):
        if self.httpd is not None:
            threading.Thread(target=self.httpd.shutdown, daemon=True).start()
        self.root.destroy()


HTML_WEB = """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Aplicación IA: Chatbot + Clasificador</title>
  <style>
    * { box-sizing: border-box; font-family: "Segoe UI", system-ui, sans-serif; }
    body { margin: 0; padding: 24px 36px; background: #FFFFFF; color: #1E293B; }
    .main-title { font-size: 34px; font-weight: bold; color: #1F4E79; margin-bottom: 4px; }
    .subtitle { font-size: 17px; color: #404040; margin-bottom: 14px; }
    .divider { border: 0; border-top: 1px solid #E2E8F0; margin: 14px 0 18px; }
    .status-pill { display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: 13px; font-weight: 600; background: #FEF3C7; color: #92400E; margin-bottom: 12px; }
    .status-pill.ready { background: #DCFCE7; color: #166534; }
    .tabs { display: flex; gap: 8px; border-bottom: 2px solid #E2E8F0; margin-bottom: 20px; flex-wrap: wrap; }
    .tab-btn { background: none; border: none; padding: 10px 16px; font-size: 15px; font-weight: 600; color: #475569; cursor: pointer; border-bottom: 3px solid transparent; margin-bottom: -2px; }
    .tab-btn.active { color: #FF4B4B; border-bottom-color: #FF4B4B; }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .info-box { background-color: #F2F6FC; padding: 15px; border-radius: 10px; border-left: 5px solid #1F77B4; margin-bottom: 16px; }
    .warning-box { background-color: #FFF4E5; padding: 15px; border-radius: 10px; border-left: 5px solid #FF9900; margin-bottom: 16px; }
    .cols { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }
    @media (max-width: 860px) { .cols { grid-template-columns: 1fr; } }
    .upload-row { display: flex; gap: 12px; align-items: flex-end; margin-bottom: 14px; flex-wrap: wrap; }
    .upload-box { flex: 1; min-width: 220px; background: #F8FAFC; border: 1px dashed #94A3B8; border-radius: 8px; padding: 12px; }
    .btn-primary { background: #FF4B4B; color: #FFF; border: none; border-radius: 8px; padding: 11px 18px; font-size: 14px; font-weight: 600; cursor: pointer; }
    .btn-primary:disabled { background: #CBD5E1; cursor: not-allowed; }
    .btn-secondary { background: #F1F5F9; color: #0F172A; border: 1px solid #CBD5E1; border-radius: 8px; padding: 9px 14px; font-size: 14px; cursor: pointer; }
    .preview-img { max-width: 100%; max-height: 360px; border-radius: 8px; border: 1px solid #E2E8F0; display: none; }
    .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 12px 0; }
    .metric-card { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 12px; }
    .metric-label { font-size: 13px; color: #64748B; }
    .metric-val { font-size: 24px; font-weight: 700; color: #0F172A; }
    .alert-ok { background: #DCFCE7; color: #166534; padding: 12px; border-radius: 8px; font-weight: 600; margin-bottom: 10px; }
    .alert-warn { background: #FEF3C7; color: #92400E; padding: 12px; border-radius: 8px; font-weight: 600; margin-bottom: 10px; }
    .bar-row { display: flex; align-items: center; gap: 10px; margin: 8px 0; }
    .bar-label { width: 120px; font-size: 14px; }
    .bar-track { flex: 1; background: #E2E8F0; height: 12px; border-radius: 6px; overflow: hidden; }
    .bar-fill { background: #1F77B4; height: 100%; transition: width .2s; }
    .bar-pct { width: 58px; text-align: right; font-size: 13px; color: #475569; }
    .chat-box { border: 1px solid #E2E8F0; border-radius: 10px; background: #F8FAFC; height: 360px; overflow-y: auto; padding: 14px; margin-bottom: 12px; }
    .msg { margin-bottom: 12px; padding: 10px 14px; border-radius: 10px; max-width: 85%; }
    .msg.user { background: #DBEAFE; margin-left: auto; }
    .msg.bot { background: #FFFFFF; border: 1px solid #E2E8F0; }
    .msg small { display: block; color: #64748B; margin-top: 4px; }
    .chat-input-row { display: flex; gap: 10px; }
    .chat-input-row input { flex: 1; padding: 10px 12px; border: 1px solid #CBD5E1; border-radius: 8px; font-size: 14px; }
    pre { background: #0F172A; color: #E2E8F0; padding: 14px; border-radius: 8px; overflow-x: auto; font-size: 13px; }
    table { width: 100%; border-collapse: collapse; font-size: 14px; margin-bottom: 14px; }
    th, td { border-bottom: 1px solid #E2E8F0; padding: 8px; text-align: left; }
  </style>
</head>
<body>
  <div class="main-title">Aplicación web de IA: Chatbot y clasificador de imágenes</div>
  <div class="subtitle">Tool Room (MBIA2602) — Mismo modelo y proceso compartido en tiempo real con la app Desktop.</div>
  <span id="statusPill" class="status-pill">Cargando modelos en memoria...</span>
  <hr class="divider" />

  <div class="tabs">
    <button class="tab-btn active" onclick="openTab(0, this)">🖼️ Clasificador de imágenes</button>
    <button class="tab-btn" onclick="openTab(1, this)">💬 Chatbot Tool Room</button>
    <button class="tab-btn" onclick="openTab(2, this)">⚙️ Explicación técnica y Evaluación</button>
    <button class="tab-btn" onclick="openTab(3, this)">🛡️ Uso responsable</button>
  </div>

  <div id="tab0" class="tab-panel active">
    <h2>Clasificador de herramientas basado en red neuronal (ResNet50)</h2>
    <div class="info-box">
      Este módulo comparte directamente el modelo <b>clasificador_imagenes.keras</b> ya cargado en memoria con la interfaz Desktop (<code>Desarmador</code>, <code>Llavero_Allen</code>, <code>Mesas</code>, <code>Taladro</code>), con umbral mínimo de confianza del <b>60%</b>.
    </div>
    <div class="cols">
      <div>
        <div class="upload-row">
          <div class="upload-box">
            <label for="fileInput"><b>Carga una imagen (JPG, PNG, BMP, WEBP)</b></label><br /><br />
            <input type="file" id="fileInput" accept="image/*" />
          </div>
          <button id="btnAnalizar" class="btn-primary" onclick="analizarImagen()" disabled>Analizar imagen</button>
        </div>
        <img id="previewImg" class="preview-img" alt="Vista previa" />
      </div>
      <div id="imgResult">
        <div class="info-box">Carga una imagen y presiona el botón <b>Analizar imagen</b>.</div>
      </div>
    </div>
  </div>

  <div id="tab1" class="tab-panel">
    <h2>Chatbot inteligente de Tool Room</h2>
    <div class="info-box">
      Este chatbot comparte el modelo <b>clasificador_texto.pkl</b> en memoria (preprocesamiento en español + TF-IDF n-gramas + LinearSVC).
    </div>
    <div id="chatBox" class="chat-box"></div>
    <div class="chat-input-row">
      <input type="text" id="chatInput" placeholder="Escribe tu consulta (ej. ¿cómo va mi orden?, ¿cuánto sale?, gracias)" onkeydown="if(event.key==='Enter') enviarChat()" />
      <button class="btn-primary" onclick="enviarChat()">Enviar</button>
      <button class="btn-secondary" onclick="document.getElementById('chatBox').innerHTML=''">Borrar historial</button>
    </div>
  </div>

  <div id="tab2" class="tab-panel">
    <h2>Explicación técnica y evaluación del proyecto</h2>
    <div class="cols">
      <div>
        <h3>Pipeline del clasificador visual</h3>
        <ul>
          <li>Conversión a <b>RGB</b> y redimensionamiento a <b>224 × 224 px</b>.</li>
          <li>Preprocesamiento <code>resnet50.preprocess_input</code> + <b>ResNet50</b>.</li>
          <li><code>GlobalAveragePooling2D</code> + <code>Dropout(0.25)</code> + <code>Dense</code> softmax (4 clases).</li>
          <li>Umbral mínimo de confianza del <b>60%</b>.</li>
        </ul>
      </div>
      <div>
        <h3>Pipeline del chatbot (NLP)</h3>
        <ul>
          <li>Normalización: minúsculas, eliminación de acentos y tokenización.</li>
          <li><i>Stopwords</i> en español preservando palabras interrogativas y clave.</li>
          <li><i>Stemming</i> con <code>SnowballStemmer("spanish")</code> + <code>TfidfVectorizer</code> + <code>LinearSVC</code>.</li>
        </ul>
      </div>
    </div>
    <hr class="divider" />
    <h3>Evaluación masiva en carpeta Test</h3>
    <button id="btnEval" class="btn-primary" onclick="evaluarTest()">Ejecutar Prueba de Imagen (Test)</button>
    <pre id="evalOut" style="margin-top:12px;">Presiona el botón para evaluar Datos/Imagenes/Test.</pre>
  </div>

  <div id="tab3" class="tab-panel">
    <h2>Uso responsable y consideraciones éticas</h2>
    <div class="warning-box">
      Esta aplicación es un prototipo para un Tool Room. Las predicciones deben complementarse con validación humana cuando la confianza sea baja o la decisión sea crítica.
    </div>
    <ul>
      <li><b>Umbral de certeza:</b> si la clasificación visual está por debajo del <b>60%</b>, solicitar una foto más clara o revisión humana.</li>
      <li><b>Privacidad y terceros:</b> el chatbot bloquea solicitudes de información de órdenes pertenecientes a otros clientes.</li>
      <li><b>No cargar imágenes sensibles:</b> evitar subir fotografías con datos confidenciales ajenos a las piezas/herramientas.</li>
    </ul>
  </div>

  <script>
    let imgBase64 = null;
    function openTab(idx, btn) {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById('tab' + idx).classList.add('active');
    }

    async function checkStatus() {
      try {
        const r = await fetch('/api/status');
        const d = await r.json();
        const pill = document.getElementById('statusPill');
        if (d.ready) {
          pill.textContent = 'Modelos listos en memoria compartida';
          pill.classList.add('ready');
          if (imgBase64) document.getElementById('btnAnalizar').disabled = false;
        } else {
          setTimeout(checkStatus, 800);
        }
      } catch (e) { setTimeout(checkStatus, 1000); }
    }
    checkStatus();

    document.getElementById('fileInput').addEventListener('change', (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        imgBase64 = reader.result;
        const img = document.getElementById('previewImg');
        img.src = imgBase64;
        img.style.display = 'block';
        document.getElementById('btnAnalizar').disabled = false;
      };
      reader.readAsDataURL(file);
    });

    async function analizarImagen() {
      if (!imgBase64) return;
      const btn = document.getElementById('btnAnalizar');
      btn.disabled = true;
      btn.textContent = 'Analizando...';
      try {
        const r = await fetch('/api/classify', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({ image: imgBase64 })
        });
        const d = await r.json();
        if (d.error) {
          document.getElementById('imgResult').innerHTML = `<div class="alert-warn">${d.error}</div>`;
        } else {
          const banner = d.confianza < 0.60
            ? `<div class="alert-warn">Sin suficiente certeza (&lt; 60%). Prueba con una foto más clara o solicita revisión humana.</div>`
            : `<div class="alert-ok">Herramienta identificada: ${d.clase}</div>`;
          const bars = Object.entries(d.probabilidades)
            .sort((a, b) => b[1] - a[1])
            .map(([k, v]) => `
              <div class="bar-row">
                <div class="bar-label">${k}</div>
                <div class="bar-track"><div class="bar-fill" style="width:${(v*100).toFixed(1)}%"></div></div>
                <div class="bar-pct">${(v*100).toFixed(2)}%</div>
              </div>`).join('');
          document.getElementById('imgResult').innerHTML = `
            <h3>Resultado de clasificación</h3>
            ${banner}
            <div class="metrics">
              <div class="metric-card"><div class="metric-label">Clase estimada</div><div class="metric-val">${d.clase}</div></div>
              <div class="metric-card"><div class="metric-label">Confianza</div><div class="metric-val">${(d.confianza*100).toFixed(2)}%</div></div>
              <div class="metric-card"><div class="metric-label">Tiempo de análisis</div><div class="metric-val">${d.tiempo_seg.toFixed(3)} s</div></div>
            </div>
            <h4>Probabilidades por clase</h4>
            ${bars}
          `;
        }
      } finally {
        btn.disabled = false;
        btn.textContent = 'Analizar imagen';
      }
    }

    async function enviarChat() {
      const inp = document.getElementById('chatInput');
      const texto = inp.value.trim();
      if (!texto) return;
      inp.value = '';
      const box = document.getElementById('chatBox');
      box.innerHTML += `<div class="msg user"><b>Tú:</b> ${texto}</div>`;
      box.scrollTop = box.scrollHeight;
      const r = await fetch('/api/chat', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ message: texto })
      });
      const d = await r.json();
      if (d.error) {
        box.innerHTML += `<div class="msg bot"><b>Sistema:</b> ${d.error}</div>`;
      } else {
        box.innerHTML += `<div class="msg bot"><b>Bot:</b> ${d.respuesta}<small>Intención detectada: <code>${d.intencion}</code></small></div>`;
      }
      box.scrollTop = box.scrollHeight;
    }

    async function evaluarTest() {
      const btn = document.getElementById('btnEval');
      const out = document.getElementById('evalOut');
      btn.disabled = true;
      out.textContent = 'Evaluando Datos/Imagenes/Test...';
      try {
        const r = await fetch('/api/eval_test', { method: 'POST' });
        const d = await r.json();
        out.textContent = d.error ? d.error : d.resultado;
      } finally {
        btn.disabled = false;
      }
    }
  </script>
</body>
</html>
"""


def buscar_puerto_libre(puerto_inicial=8501):
    for puerto in range(puerto_inicial, puerto_inicial + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", puerto)) != 0:
                return puerto
    return puerto_inicial


def iniciar_servidor_web(app):
    class WebHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send_json(self, payload, status=200):
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML_WEB.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/status":
                self._send_json({"ready": app.modelos_listos, "clases": app.clases_imagenes})
            else:
                self.send_error(404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception:
                data = {}

            if not app.modelos_listos:
                self._send_json({"error": "Los modelos aún se están cargando en memoria. Intenta en unos segundos."}, 503)
                return

            if self.path == "/api/chat":
                mensaje = str(data.get("message", "")).strip()
                if not mensaje:
                    self._send_json({"error": "Mensaje vacío."}, 400)
                    return
                with app.model_lock:
                    intencion, conf = predecir_intencion(app.modelo_texto, mensaje)
                respuesta = RESPUESTAS_INTENCION.get(
                    intencion,
                    "He registrado tu consulta. Si deseas, puedes clasificar una imagen en la primera pestaña.",
                )
                self._send_json({"intencion": f"{intencion} ({conf * 100:.1f}%)", "respuesta": respuesta})

            elif self.path == "/api/classify":
                img_data = str(data.get("image", ""))
                if "," in img_data:
                    img_data = img_data.split(",", 1)[1]
                try:
                    t0 = time.perf_counter()
                    raw_bytes = base64.b64decode(img_data)
                    pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB").resize(TARGET_SIZE)
                    x = img_to_array(pil_img)
                    x = np.expand_dims(x, axis=0)
                    with app.model_lock:
                        prob = app.modelo_img.predict(x, verbose=0)[0]
                    duracion = time.perf_counter() - t0
                    idx = int(np.argmax(prob))
                    self._send_json({
                        "clase": app.clases_imagenes[idx],
                        "confianza": float(np.max(prob)),
                        "tiempo_seg": round(duracion, 3),
                        "probabilidades": {
                            app.clases_imagenes[i]: float(prob[i]) for i in range(len(app.clases_imagenes))
                        },
                    })
                except Exception as exc:
                    self._send_json({"error": f"No se pudo procesar la imagen: {exc}"}, 400)

            elif self.path == "/api/eval_test":
                try:
                    test_ds = tf.keras.utils.image_dataset_from_directory(
                        os.path.join(app.ruta_imagenes, "Test"),
                        image_size=TARGET_SIZE,
                        batch_size=16,
                        shuffle=False,
                        verbose=0,
                    )
                    y_real = np.concatenate([y.numpy() for _, y in test_ds])
                    with app.model_lock:
                        prob = app.modelo_img.predict(test_ds, verbose=0)
                    y_pred = np.argmax(prob, axis=1)
                    reporte = classification_report(
                        y_real, y_pred, target_names=test_ds.class_names, zero_division=0
                    )
                    matriz = confusion_matrix(y_real, y_pred)
                    self._send_json({"resultado": f"Reporte de Clasificación:\n{reporte}\nMatriz de Confusión:\n{matriz}"})
                except Exception as exc:
                    self._send_json({"error": f"Error en evaluación: {exc}"}, 500)
            else:
                self.send_error(404)

    puerto = buscar_puerto_libre(8501)
    httpd = ThreadingHTTPServer(("127.0.0.1", puerto), WebHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://localhost:{puerto}"
    app.url_web = url
    app.httpd = httpd
    app.btn_web.config(text=f"Abrir Web ({url})")
    print(f"Servidor web integrado (mismo proceso) iniciado en: {url}")


def main():
    root = tk.Tk()
    app = ToolRoomApp(root)
    iniciar_servidor_web(app)
    root.mainloop()


if __name__ == "__main__":
    main()
