# 100 Torres vs 100 Damas en tablero 20×20

¿Quién sobrevive cuando se enfrentan 100 torres contra 100 damas moviéndose al azar?

Reglas de la simulación en Python:
- Tablero de 20×20 casillas con 100 torres abajo, 100 damas arriba y 10 filas centrales vacías.
- Sin reyes, sin jaque, sin enroque ni coronación; captura al caer.
- La torre se desliza en ortogonal con bloqueo estricto (no salta sobre otras piezas).
- La dama se desliza en diagonal y en ortogonal con bloqueo estricto.
- Turnos alternos con elección uniforme entre movimientos legales (semilla fija `42`).

Resultado real de esta corrida:
- Ganador: **Torres** (1 sobreviviente contra 0 damas).
- Total: **4 063 movimientos** (a los 2 000 movimientos las damas dominaban 8 | 19, a los 3 000 empataron 4 | 4 y una torre resistió hasta el final).

Simulado con Python. Audio propio CC0 1.0.

Ciencia y tecnología sin humo · @reoxlab
