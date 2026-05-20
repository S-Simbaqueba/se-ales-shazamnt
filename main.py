import numpy as np
import soundfile as sf
import time
import librosa
from scipy.spatial.distance import cosine

# Normalizar canción. De ser necesario se pasa a mono, se quita DC, resamplea a sr y recorta a los primeros 10 ses

def normalizar_cancion(song, sr=22050, duration=10):
    cancion, fs = sf.read(song)
    if cancion.ndim > 1:                     # Convertir a mono
        cancion = np.mean(cancion, axis=1)
    cancion = cancion - np.mean(cancion)                 # Quitar DC
    if fs != sr:                       # Resamplear si es necesario
        cancion = librosa.resample(cancion, orig_sr=fs, target_sr=sr)
    cancion = cancion[:sr*duration]                # Tomar primeros 'duration' segundos
    return cancion

# --- Funciones de transformación y comparación
#fft
def transformada_fft(song, sr=22050):
    cancion = normalizar_cancion(song)
    spectrum = np.abs(np.fft.rfft(cancion))
    spectrum = spectrum / np.linalg.norm(spectrum) #normaliza el espectro
    return spectrum

#espectrograma
def transformada_espectograma(song, sr=22050, n_fft=2048, hop_length=512):
    cancion = normalizar_cancion(song)
    S = librosa.feature.melspectrogram(y=cancion, sr=sr, n_fft=n_fft, hop_length=hop_length) 
    S_db = librosa.power_to_db(S, ref=np.max) 
    return S_db

#correlación cruzada, muy lenta, pero 100% precisa, incluso con desfases
def correlacion_cruzada(song1, song2, sr=22050):
    cancion1 = normalizar_cancion(song1)
    cancion2 = normalizar_cancion(song2)
    N = min(len(cancion1), len(cancion2)) #en caso de que alguna de las dos dure menos de 10 segs, toma esa y adapta la otra a 
    cancion1 = cancion1[:N]
    cancion2 = cancion2[:N]
    c = np.correlate(cancion1, cancion2, mode='full')
    c = c / (np.linalg.norm(cancion1) * np.linalg.norm(cancion2)) #normaliza 
    lags = np.arange(-N+1, N) #vector de desfases
    maxCorr = np.max(c)
    idice_max = np.argmax(c)
    lag = lags[idice_max]
    return maxCorr, lag

# --- Función general para probar contra base de datos ---

def comprar_cancion(testSong, dbSongs, method, umbral=0.7):
    found = False
    if method == "fft":
            vec1 = transformada_fft(testSong)
    elif method == "espectograma":
        spec1 = transformada_espectograma(testSong)
        vec1 = spec1.flatten()
    for song in dbSongs:
        if method == "fft":
            vec2 = transformada_fft(song)
        elif method == "espectograma":
            spec2 = transformada_espectograma(song)
            vec2 = spec2.flatten()
        similarity = 1 - cosine(vec1, vec2)
        if similarity >= umbral:
            print(f"Coincidencia con {song}")
            print(f"Similitud: {similarity:.3f}")
            found = True
            break
    if not found:
        print("No se encontró concordancia con ninguna canción de la base de datos.")

def comparar_cancion_correlacion(testSong, dbSongs, umbral=0.7, fs = 22050):
    found = False
    for song in dbSongs:
        maxCorr, lag = correlacion_cruzada(testSong, song)
        if maxCorr is None:
            print(f"Saltando {song} (fs distinto)")
            continue
        if maxCorr >= umbral:
            print(f"Coincidencia con {song} (Correlación cruzada)")
            print(f"Correlación máxima: {maxCorr:.3f}")
            print(f"Desfase: {lag} muestras ({lag/fs:.3f} s)")
            if lag > 0:
                print("Interpretación: La canción de prueba está retrasada respecto a la base.")
            elif lag < 0:
                print("Interpretación: La canción de prueba está adelantada respecto a la base.")
            else:
                print("Interpretación: Ambas están alineadas.")
            found = True
            break
    if not found:
        print("No se encontró concordancia con ninguna canción de la base de datos.")


# Lista de canciones en base de datos
dbSongs = ['cancion1-rock.wav', 'cancion2-rock.wav', 'cancion3-pop.wav','cancion4-clasica.wav','cancion5-todo.wav']

# Canción a probar, verdadera, igual a 2
testSongTrue = 'cancion6-probarTrue.wav'
# Canción a probar, falsa
testSongFalse = 'cancion7-probarFalse.wav'

comprar_cancion(testSongTrue, dbSongs, method="fft", umbral=0.7)
comparar_cancion_correlacion(testSongFalse, dbSongs, umbral=0.7)

if not True:
    Tiempo_inicio = time.time()
    comprar_cancion(testSongTrue, dbSongs, method="fft", umbral=0.7)
    Tiempo_final = time.time()
    with open("Tiempo duracion.txt", "w") as file:
        file.write(f"fft, canción igual a 2. Tardó {Tiempo_final-Tiempo_inicio:.4f} segundos\n")
    
    Tiempo_inicio = time.time()
    comprar_cancion(testSongFalse, dbSongs, method="fft", umbral=0.7)
    Tiempo_final = time.time()
    with open("Tiempo duracion.txt", "a") as file:
        file.write(f"fft, canción no existe. Tardó {Tiempo_final-Tiempo_inicio:.4f} segundos\n")
    
    Tiempo_inicio = time.time()
    comprar_cancion(testSongTrue, dbSongs, method="espectograma", umbral=0.9)
    Tiempo_final = time.time()
    with open("Tiempo duracion.txt", "a") as file:
        file.write(f"espectograma, canción igual a 2. Tardó {Tiempo_final-Tiempo_inicio:.4f} segundos\n")

    Tiempo_inicio = time.time()
    comprar_cancion(testSongFalse, dbSongs, method="espectograma", umbral=0.9)
    Tiempo_final = time.time()
    with open("Tiempo duracion.txt", "a") as file:
        file.write(f"espectograma, canción no existe. Tardó {Tiempo_final-Tiempo_inicio:.4f} segundos\n")

    Tiempo_inicio = time.time()
    comparar_cancion_correlacion(testSongTrue, dbSongs, umbral=0.7, fs = 22050)
    Tiempo_final = time.time()
    with open("Tiempo duracion.txt", "a") as file:
        file.write(f"correlación cruzada, canción igual a 2. Tardó {Tiempo_final-Tiempo_inicio:.4f} segundos\n")

    Tiempo_inicio = time.time()
    comparar_cancion_correlacion(testSongFalse, dbSongs, umbral=0.7, fs = 22050)
    Tiempo_final = time.time()
    with open("Tiempo duracion.txt", "a") as file:
        file.write(f"Correlación cruzada, canción no existe. Tardó {Tiempo_final-Tiempo_inicio:.4f} segundos\n")
