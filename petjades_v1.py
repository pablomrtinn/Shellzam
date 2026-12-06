"""Buscador de cançons per audio. Indexa i cerca cada vegada que executem el codi. No utilitza ElasticSearch.

Uso:
    python petjades_v1.py carpeta_canciones fragmento.wav
"""
import os
import sys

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


def buscar_picos(audio):
    # El espectrograma es una tabla: filas = frecuencias, columnas = tiempos
    frecuencias, tiempos, tabla = spectrogram(
        audio, fs=11025, window="hann", nperseg=2048, noverlap=1024,
        mode="magnitude")

    # Pasamos el volumen a decibelios (sumamos 1e-10 para no hacer log de 0)
    tabla = 20 * numpy.log10(tabla + 1e-10)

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


def crear_huellas(audio):
    picos = buscar_picos(audio)
    huellas = []

    # Cada pico se junta con los 10 picos siguientes
    for i in range(len(picos)):
        tiempo1 = picos[i][0]
        frecuencia1 = picos[i][1]
        parejas = 0

        for j in range(i + 1, len(picos)):
            tiempo2 = picos[j][0]
            frecuencia2 = picos[j][1]
            distancia = tiempo2 - tiempo1

            if distancia > 0 and distancia <= 100 and parejas < 10:
                huella = (frecuencia1, frecuencia2, distancia)
                huellas.append([huella, tiempo1])
                parejas = parejas + 1

            # Ya no hace falta mirar más picos
            if distancia > 100 or parejas == 10:
                break

    return huellas


def crear_indice(carpeta):
    # Diccionario: para cada huella, en qué canciones y momentos aparece
    indice = {}

    for archivo in os.listdir(carpeta):
        if archivo.endswith(".wav"):
            audio = cargar_audio(os.path.join(carpeta, archivo))

            for huella, tiempo in crear_huellas(audio):
                if huella not in indice:
                    indice[huella] = []
                indice[huella].append([archivo, tiempo])

    return indice


def identificar(indice, fragmento):
    votos = {}

    for huella, tiempo_fragmento in crear_huellas(fragmento):
        if huella in indice:
            for cancion, tiempo_cancion in indice[huella]:
                # En qué momento de la canción empezaría el fragmento
                inicio = tiempo_cancion - tiempo_fragmento
                clave = (cancion, inicio)

                if clave not in votos:
                    votos[clave] = 0
                votos[clave] = votos[clave] + 1

    # Los puntos de cada canción son los votos de su mejor inicio
    puntos = {}

    for clave in votos:
        cancion = clave[0]
        if cancion not in puntos or votos[clave] > puntos[cancion]:
            puntos[cancion] = votos[clave]

    return puntos


def obtener_puntos(resultado):
    # resultado es una pareja (canción, puntos)
    return resultado[1]


def mostrar_resultados(puntos):
    if len(puntos) == 0:
        print("No se ha encontrado ninguna coincidencia")
        return

    # Ordenamos de más a menos puntos y mostramos las 5 primeras
    ordenados = sorted(puntos.items(), key=obtener_puntos, reverse=True)

    for cancion, total in ordenados[:5]:
        print(cancion, "->", total, "vots")


# Aquí empieza el programa
if len(sys.argv) != 3:
    print("Uso: python huellas.py carpeta_canciones fragmento.wav")
    sys.exit(1)

indice = crear_indice(sys.argv[1])
fragmento = cargar_audio(sys.argv[2])
mostrar_resultados(identificar(indice, fragmento))