"""Parámetros del algoritmo.

Las distancias se expresan como múltiplos de la altura típica de una palabra
(la mediana en la página), así el método no depende de la resolución del escaneo.
"""

ROW_TOLERANCE = 0.5      # distancia vertical máxima para pertenecer a la misma fila
NUMBER_JOIN_GAP = 0.6    # separación máxima entre fragmentos de un mismo número
PHRASE_GAP = 2.0         # separación máxima entre palabras de un mismo concepto
COLUMN_EPS = 1.5         # radio DBSCAN para alinear importes en una columna
ORPHAN_GAP = 3.0         # distancia máxima entre un concepto y su importe desfasado
PROSE_MIN_WORDS = 15     # filas con tantas palabras son texto corrido (pie de página)
TOTAL_TOLERANCE = 1.0    # diferencia aceptada al validar totales (redondeo)

# Encabezados del CSV (son datos del documento, por eso van en español)
LABEL_COLUMN = "concepto"
NOTE_COLUMN = "nota"
