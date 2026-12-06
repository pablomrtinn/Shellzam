"""Dibuja el espectrograma de un audio y sus picos locales.

Uso:
    python dibujar_picos.py audio.wav

Genera tres imágenes:
    espectrograma.png  solo el espectrograma, sin ejes
    picos.png          solo los picos, con fondo transparente
    superpuesto.png    espectrograma y picos juntos, con ejes y títulos

espectrograma.png y picos.png tienen exactamente el mismo tamaño y la misma
escala, así que en PowerPoint se pueden poner una encima de la otra
(primero el espectrograma y luego los picos) y encajan perfectamente.
"""
import sys

import matplotlib
matplotlib.use("Agg")  # para guardar imágenes sin abrir ventanas
import matplotlib.pyplot as plt
import numpy
from scipy.io import wavfile
from scipy.ndimage import maximum_filter
from scipy.signal import resample_poly, spectrogram


def cargar_audio(ruta):
    # Leemos el archivo WAV
    frecuencia, audio = wavfile.read(ruta)
    audio = audio.astype(float)

    # Si es estéreo (2 canales), hacemos la media para tener solo 1
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    # Todos los audios deben tener 11025 muestras por segundo
    if frecuencia != 11025:
        audio = resample_poly(audio, 11025, frecuencia)

    return audio


def calcular_espectrograma(audio):
    # Es la misma configuración que usamos en huellas.py
    frecuencias, tiempos, tabla = spectrogram(
        audio, fs=11025, window="hann", nperseg=2048, noverlap=1024,
        mode="magnitude")

    # Pasamos el volumen a decibelios (sumamos 1e-10 para no hacer log de 0)
    tabla = 20 * numpy.log10(tabla + 1e-10)

    return frecuencias, tiempos, tabla


def buscar_picos(tabla):
    # Para cada casilla, el valor máximo de la zona 20x20 que la rodea
    maximos = maximum_filter(tabla, 20)

    # Los sonidos por debajo de este volumen no nos interesan
    minimo = tabla.max() - 40

    picos = []
    numero_filas, numero_columnas = tabla.shape

    for columna in range(numero_columnas):
        for fila in range(numero_filas):
            valor = tabla[fila, columna]
            if valor == maximos[fila, columna] and valor > minimo:
                picos.append([columna, fila])  # [tiempo, frecuencia]

    return picos


def dibujar_espectrograma(ejes, frecuencias, tiempos, tabla):
    # extent indica qué valores reales hay en los bordes de la imagen
    limites = [tiempos[0], tiempos[-1], frecuencias[0], frecuencias[-1]]
    ejes.imshow(tabla, origin="lower", aspect="auto", extent=limites,
                cmap="magma")


def dibujar_picos(ejes, frecuencias, tiempos, picos):
    # Convertimos las posiciones (columna, fila) a segundos y hercios
    segundos = []
    hercios = []
    for columna, fila in picos:
        segundos.append(tiempos[columna])
        hercios.append(frecuencias[fila])

    ejes.scatter(segundos, hercios, s=25, color="cyan", edgecolors="black",
                 linewidths=0.5)


def poner_limites(ejes, frecuencias, tiempos):
    # Los mismos límites en todas las imágenes para que encajen
    ejes.set_xlim(tiempos[0], tiempos[-1])
    ejes.set_ylim(frecuencias[0], frecuencias[-1])


def guardar_sin_ejes(nombre, frecuencias, tiempos, tabla, picos, que_dibujar):
    # La figura ocupa todo el espacio: sin márgenes ni ejes
    figura = plt.figure(figsize=(12, 6))
    ejes = figura.add_axes([0, 0, 1, 1])
    ejes.axis("off")

    if "espectrograma" in que_dibujar:
        dibujar_espectrograma(ejes, frecuencias, tiempos, tabla)
    if "picos" in que_dibujar:
        dibujar_picos(ejes, frecuencias, tiempos, picos)
    poner_limites(ejes, frecuencias, tiempos)

    # Si solo dibujamos los picos, el fondo queda transparente
    solo_picos = que_dibujar == ["picos"]
    figura.savefig(nombre, dpi=150, transparent=solo_picos)
    plt.close(figura)


def guardar_con_ejes(nombre, frecuencias, tiempos, tabla, picos):
    figura, ejes = plt.subplots(figsize=(12, 6))

    dibujar_espectrograma(ejes, frecuencias, tiempos, tabla)
    dibujar_picos(ejes, frecuencias, tiempos, picos)
    poner_limites(ejes, frecuencias, tiempos)

    ejes.set_title("Espectrograma y picos locales")
    ejes.set_xlabel("Tiempo (s)")
    ejes.set_ylabel("Frecuencia (Hz)")

    figura.tight_layout()
    figura.savefig(nombre, dpi=150)
    plt.close(figura)


# Aquí empieza el programa
if len(sys.argv) != 2:
    print("Uso: python dibujar_picos.py audio.wav")
    sys.exit(1)

audio = cargar_audio(sys.argv[1])
frecuencias, tiempos, tabla = calcular_espectrograma(audio)
picos = buscar_picos(tabla)

guardar_sin_ejes("espectrograma.png", frecuencias, tiempos, tabla, picos,
                 ["espectrograma"])
guardar_sin_ejes("picos.png", frecuencias, tiempos, tabla, picos, ["picos"])
guardar_con_ejes("superpuesto.png", frecuencias, tiempos, tabla, picos)

print("Picos encontrados:", len(picos))
print("Imágenes guardadas: espectrograma.png, picos.png, superpuesto.png")