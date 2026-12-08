# SPEC — ajedrez-torres-damas v1.0.0 (Reox Lab)

## Objetivo

Sexta y última pelea de la serie de ajedrez de Reox Lab, mismo
formato que el alfiles contra torres: 100 torres contra 100 damas
en tablero 20×20, con marcador, barra y contador de movimientos
en pantalla, y con el resultado de NUESTRA corrida reportado con
honestidad, sin forzar ningún resultado.

## Lo que muestra el formato original (verificado por navegador;
## datos crudos del #1 en ~/workspace/reel-DgoAVbjuC6Y-raw.json)

- Serie «Chess Armies» de ChessBattles (@sim.ba.ttle.chess):
  reel vertical 9:16 de unos 50–55 s en bucle, vídeo 3D, fondo
  negro, cámara inclinada que gira, acerca y aleja. El #1 (100
  alfiles vs 100 torres, 6 dic 2026) terminó ROOKS WIN, 0 | 2,
  1.028 movimientos.
- Tablero ajedrezado verde oscuro y blanco verdoso pálido, marco
  negro, de 20×20 casillas. Los dos ejércitos ocupan 5 filas cada
  uno (inferiores y superiores); las 10 filas centrales vacías.
  Sin reyes, sin jaque, sin turnos, sin enroque ni coronación.
- Las piezas se deslizan por su línea dejando una estela luminosa
  que se desvanece; cuando una cae en una casilla enemiga, la
  enemiga desaparece y el contador baja. El movimiento se ve
  aleatorio entre los legalmente posibles, sin estrategia.
- Marcador permanente arriba con los dos contadores, barra
  proporcional y contador de movimientos.

## Qué debe construir (nuestra versión)

Vídeo de 45,0 s, 1080×1920, 30 fps, con audio (música propia CC0
1.0, nunca el audio del original). Panel con el código COMPLETO
con desplazamiento por todo el archivo fuente real al inicio.
Logo v2 de circuito dorado visible en la cabecera. «Simulado con
Python» abajo en todos los fotogramas. Tarjeta de suscripción solo
al final («Ciencia y tecnología sin humo» + @reoxlab). Todo en
español y sistema métrico. Toda función comentada en español. La
simulación llena el cuadro 9:16.

SIN leyenda de crédito en ningún lado (regla de Francisco
2026-12-07 14:48): ni «Inspirado en…», ni «de» nadie, ni enlace
al reel original, ni en el vídeo ni en el texto de publicación.
La fuente queda solo en el SPEC y el README internos.

### Simulación (Python en Magi)

- Tablero de 20×20 casillas (verde oscuro y blanco verdoso
  pálido, marco negro). 100 torres (verde oscuro) en las 5 filas
  inferiores; 100 damas (púrpura, anillo dorado) en las 5
  superiores; 10 filas centrales vacías. Sin reyes, sin jaque,
  sin turnos, sin enroque ni coronación. Color fijo por pieza en
  toda la serie: alfil blanco/crema, caballo azul acero, torre
  verde oscuro, dama púrpura.
- Reglas: la torre se mueve en ortogonal a cualquier distancia;
  la dama se mueve en diagonal Y en ortogonal a cualquier
  distancia (torre + alfil); AMBAS con BLOQUEO como en ajedrez
  (ninguna pieza salta por encima de otra); captura al caer en
  una casilla enemiga (la enemiga desaparece). Movimiento
  aleatorio entre los legalmente posibles, sin estrategia. Se
  alternan los ejércitos por turno (o se mueven las piezas en
  orden aleatorio; anotar la regla usada).
- La batalla corre hasta que un ejército llegue a cero. La
  semilla aleatoria se fija y se anota: el resultado es el de
  NUESTRA corrida, no una copia de ningún original.
- En pantalla, siempre: marcador «Torres X | Y Damas» con barra
  proporcional (verde/púrpura) y contador de movimientos; al
  inicio «¿Quién gana?»; al final el ganador en grande con el
  resultado y los movimientos totales.
- Las piezas se deslizan por su línea dejando una estela luminosa
  que se desvanece (ortogonal la torre; diagonal u ortogonal la
  dama).
- NO forzar el resultado: se reporta quién gana en nuestra
  corrida, con sus movimientos y sobrevivientes.

### Fases del vídeo

- 0–12 s: panel de código completo (simulacion.py), con
  desplazamiento por todo el archivo fuente real.
- 12–14 s: el tablero 20×20 con los dos ejércitos en su sitio
  (100 y 100) y el marcador en 100 | 100.
- 14–38 s: la batalla: la fase masiva (los contadores caen
  rápido) y la fase final (los últimos contra los últimos), con
  el marcador, la barra y el contador de movimientos siempre en
  pantalla.
- 38–42 s: fotograma final con el resultado medido (ganador,
  sobrevivientes, movimientos totales, semilla).
- 42–45 s: resultados medidos y tarjeta de suscripción.

### Números medidos que el vídeo debe comprobar

- Posición inicial: 100 torres en las 5 filas inferiores, 100
  damas en las 5 superiores, 10 filas centrales vacías.
- Movimientos legales: torre en ortogonal; dama en diagonal y
  ortogonal; ambas con bloqueo (verificado por tests).
- Resultado de nuestra corrida: ganador, sobrevivientes y
  movimientos totales, con la semilla anotada.
- Muestras del marcador en el vídeo (p. ej. a 0, ~20, ~120 y al
  final).
- El tablero es 20×20 y las piezas son 100 por ejército.

## Tests (pytest, en verde)

1. El tablero es 20×20 y empieza con 100 torres abajo y 100
   damas arriba, con las 10 filas centrales vacías.
2. La torre solo se mueve en ortogonal; la dama en diagonal y
   en ortogonal.
3. Ninguna pieza salta por encima de otra (bloqueo, ambas).
4. La captura al caer elimina la pieza enemiga y baja el
   contador.
5. La batalla termina con un ejército en cero y el otro con
   sobrevivientes.
6. El marcador, la barra y el contador se actualizan en cada
   movimiento.
7. La semilla fija reproduce la misma corrida.
8. El vídeo es 45,0 s, 1080×1920, con audio real.
9. El logo v2 y «Simulado con Python» están presentes por píxeles
   en los fotogramas de verificación.
10. La tarjeta de suscripción aparece solo en los últimos 3 s.

## Entrega

- Vídeo en `video/ajedrez-torres-damas-9x16-v100.mp4`.
- `README.md`, `texto-publicacion.md`, `requirements.txt`.
- Commit en `dev` y push a `origin/dev`; informe con HEAD, tests,
  md5 del vídeo y números medidos.
- Repo Gitea: https://git.reoxlab.com/fpena/ajedrez-torres-damas
  (privado, rama `dev`). Repo GitHub:
  https://github.com/reoxlab/ajedrez-torres-damas (público,
  vacío; espejo al verificar). Origen (solo interno): formato
  «Chess Armies» de ChessBattles, https://www.instagram.com/reel/DgoAVbjuC6Y/
- Cola de Magi: decimocuarto (cuarteto → mandala →
  matrix-rain-3d → wifi-dormitorio → ajedrez-alfiles-torres →
  ondas-gravitacionales → ajedrez-alfiles-caballos →
  ajedrez-caballos-torres → ajedrez-alfiles-damas →
  ajedrez-caballos-damas → este).
- **Agendado dom 28 feb 2027 19:00 CST en las 5 redes.**
