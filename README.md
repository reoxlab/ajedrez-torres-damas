# 100 Torres vs 100 Damas (v1.0.0)

Sexta y última entrega de la serie de ajedrez de Reox Lab: simulación aleatoria de **100 torres contra 100 damas** en un tablero de **20×20 casillas** (sin reyes, sin jaque, sin enroque ni coronación), renderizada en vídeo vertical **9:16 (1080×1920, 30 fps, 45,0 s)** con música instrumental propia bajo **CC0 1.0**.

## Reglas de la simulación

- **Posición inicial**: 100 torres (verde oscuro, aro esmeralda) en las 5 filas inferiores (`15..19`) y 100 damas (púrpura, anillo dorado) en las 5 filas superiores (`0..4`), con las 10 filas centrales (`5..14`) vacías.
- **Torre**: desplazamiento ortogonal a cualquier distancia dentro del tablero, con **bloqueo estricto** (no salta sobre ninguna pieza aliada ni enemiga).
- **Dama**: desplazamiento diagonal **y ortogonal** (torre + alfil) a cualquier distancia dentro del tablero, también con **bloqueo estricto** (no salta sobre ninguna pieza).
- **Captura al caer**: aterrizar sobre una casilla enemiga la elimina del tablero.
- **Regla de orden**: alternancia estricta por turno (inician Torres), eligiendo uniformemente al azar entre todos los movimientos legales del bando activo (`random.Random(42)`). Si un bando queda momentáneamente sin movimientos legales, cede el turno.

## Números medidos (corrida oficial, semilla `42`)

| Magnitud | Valor medido |
|---|---:|
| Tablero | 20 × 20 casillas |
| Piezas iniciales | 100 torres \| 100 damas |
| Ganador | **Torres** |
| Marcador final | **Torres 1 \| 0 Damas** |
| Sobrevivientes | 1 torre |
| Movimientos totales | **4 063** |
| Muestra mov 0 | Torres 100 \| 100 Damas |
| Muestra mov 20 | Torres 99 \| 98 Damas |
| Muestra mov 60 | Torres 96 \| 97 Damas |
| Muestra mov 120 | Torres 90 \| 95 Damas |
| Muestra mov 250 | Torres 80 \| 91 Damas |
| Muestra mov 500 | Torres 63 \| 77 Damas |
| Muestra mov 1 000 | Torres 42 \| 49 Damas |
| Muestra mov 2 000 | Torres 8 \| 19 Damas |
| Muestra mov 3 000 | Torres 4 \| 4 Damas |
| Muestra mov 4 063 | Torres 1 \| 0 Damas |

## Reproducción

Requiere Python 3, FFmpeg con `libx264` y `aac`, y las fuentes DejaVu (`DejaVuSans`, `DejaVuSans-Bold` y `DejaVuSansMono`) en `/usr/share/fonts/truetype/dejavu/`.

```sh
python3 -m pip install -r requirements.txt
python3 simulacion.py
python3 render.py
python3 -m pytest -v
```

El vídeo final se genera en `video/ajedrez-torres-damas-9x16-v100.mp4`. La pista de audio se sintetiza algorítmicamente en `audio.py` y se dedica al dominio público bajo CC0 1.0 Universal.

## Referencias internas

- Formato de origen: serie «Chess Armies» de ChessBattles ([Instagram](https://www.instagram.com/reel/DgoAVbjuC6Y/)).
