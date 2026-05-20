from main import normalizar_cancion, transformada_fft, transformada_espectograma
from scipy.spatial.distance import cosine

def comprar_cancion(testSong, dbSongs, method):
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
        with open("similarity.txt", "a") as file:
            file.write(f"{song}, {similarity:.3f}\n")

dbSongs = ['cancion1-rock.wav', 'cancion2-rock.wav', 'cancion3-pop.wav','cancion4-clasica.wav','cancion5-todo.wav']
testSongTrue = 'cancion6-probarTrue.wav'
testSongFalse = 'cancion7-probarFalse.wav'
with open("similarity.txt", "a") as file:
    file.write("fft, song 2\n")
comprar_cancion(testSongTrue, dbSongs, "fft")

with open("similarity.txt", "a") as file:
    file.write("fft, song 7\n")
comprar_cancion(testSongFalse, dbSongs, "fft")

with open("similarity.txt", "a") as file:
    file.write("espectograma, song 2\n")
comprar_cancion(testSongTrue, dbSongs, "espectograma")

with open("similarity.txt", "a") as file:
    file.write("espectograma, song 7\n")
comprar_cancion(testSongFalse, dbSongs, "espectograma")