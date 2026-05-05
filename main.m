% Lista de canciones en base de datos
dbSongs = {'cancion1.wav','cancion2.wav','cancion3.wav','cancion4.wav','cancion5.wav'};

% Canción a probar
testSong = 'cancion6.wav';

% Leer canción de prueba
[xTest, fsTest] = audioread(testSong);
if size(xTest,2) > 1, xTest = mean(xTest,2); end
xTest = xTest - mean(xTest);

% Tomar primeros 10 segundos
Ntest = min(length(xTest), 10*fsTest);
xTest = xTest(1:Ntest);

% Umbral de correlación para considerar "concordancia"
umbral = 0.7;  % ajusta según necesidad

found = false;

for k = 1:length(dbSongs)
    % Leer canción de la base
    [xDB, fsDB] = audioread(dbSongs{k});
    
    % Verificar frecuencia de muestreo
    if fsDB ~= fsTest
        warning(['Saltando ', dbSongs{k}, ' (fs distinto)']);
        continue;
    end
    
    % Convertir a mono y quitar DC
    if size(xDB,2) > 1, xDB = mean(xDB,2); end
    xDB = xDB - mean(xDB);
    
    % Tomar primeros 10 segundos
    Ndb = min(length(xDB), 10*fsDB);
    xDB = xDB(1:Ndb);
    
    % Ajustar longitud común
    N = min(length(xTest), length(xDB));
    x1 = xTest(1:N);
    x2 = xDB(1:N);
    
    % Correlación cruzada
    [c, lags] = xcorr(x1, x2, 'coeff');
    [maxCorr, idx] = max(c);
    lag = lags(idx);
    
    % Interpretación
    if maxCorr >= umbral
        found = true;
        fprintf('Canción %s coincide con la de prueba.\n', dbSongs{k});
        fprintf('Correlación máxima: %.3f\n', maxCorr);
        fprintf('Desfase: %d muestras (%.3f s)\n', lag, lag/fsTest);
        
        if lag > 0
            disp('Interpretación: La canción de prueba está retrasada respecto a la base.');
        elseif lag < 0
            disp('Interpretación: La canción de prueba está adelantada respecto a la base.');
        else
            disp('Interpretación: Ambas están alineadas.');
        end
        break; % salir del bucle al encontrar coincidencia
    end
end

if ~found
    disp('No se encontró concordancia con ninguna canción de la base de datos.');
end
