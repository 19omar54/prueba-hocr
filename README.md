# Reconstrucción de tablas financieras desde hOCR

Función en Python que recibe la ruta de un archivo `.hocr` (salida de un motor OCR)
y genera un CSV con la tabla del estado financiero reconstruida.

```python
from hocr_table import rebuild_table

df = rebuild_table("data/1C.hocr", "output/1C.csv")
```

O desde la terminal:

```bash
pip install -r requirements.txt
python main.py data/1C.hocr data/1E.hocr data/3T.hocr        # guarda los CSV en output/
python -m pytest -q tests          # 23 pruebas
```

## Resultado con los 3 documentos

| Documento | Reto principal | Renglones | Renglones de total que cuadran |
|---|---|---|---|
| **1C** Almidones Mexicanos (2019 vs 2018, miles de pesos) | Negativos entre paréntesis, subtotales sin etiqueta | 38 | 6 de 6  (ambos años) |
| **1E** Grupo Agroindustrial de Tamaulipas (escaneo horizontal) | Activo y pasivo **lado a lado**, sub-columnas, hoja inclinada, firmas y leyendas | 42 | 8 de 8  |
| **3T** Granjas Marinas de Sinaloa (escaneo) | Números partidos (`4 580 252`), notas `(Nota 4)`, conceptos en 2 líneas | 29 | 5 de 5  (ambos años) |

Todos los totales del documento cuadran contra la suma de sus partidas. Esto confirma
que la reconstrucción es correcta y que no se perdió ni se duplicó ningún importe.

### Formato del CSV

El CSV contiene únicamente la tabla, renglón por renglón y en el mismo orden que el PDF:

| Columna | Contenido |
|---|---|
| `concepto` | Texto del renglón, limpio de ruido OCR. Va vacío cuando el documento imprime un subtotal sin etiqueta |
| `nota` | Solo si el documento tiene referencias a notas (`(Nota 4)` -> `4`), como en 3T |
| `2019`, `2018`… | Importes por columna; se usan los años del encabezado del documento |
| `importe_1..n` | Si el documento no tiene años (1E), las columnas se numeran de izquierda a derecha |

Los importes se guardan como números (sin `$` ni comas; negativos con `-`). Si el
documento tiene dos tablas lado a lado (Activo | Pasivo en 1E), se apilan: primero
la de la izquierda y después la de la derecha.

```
concepto,2019,2018
Activo,,
Activo circulante:,,
Efectivo y equivalentes de efectivo,101606,241839
...
,5611010,5514609
```

La función también devuelve la tabla como DataFrame. En `df.attrs` quedan datos de
apoyo que no forman parte de la tabla: encabezado del documento, unidades y
resultado de la validación de totales, que además se reporta en el log.

## Enfoque

El hOCR trae cada palabra con su *bounding box*. La tabla se reconstruye con geometría
y aprendizaje no supervisado. No se usan coordenadas fijas: todos los umbrales son
múltiplos de la **altura típica de una palabra**, así que el método no depende de la
resolución del escaneo.

1. **Lectura** (`ocr_io.py`): BeautifulSoup lee las palabras. Las cajas invertidas
   (`x0 > x1`, presentes en estos archivos) se normalizan. Funciona tanto con hOCR
   estándar (palabras anidadas en líneas) como con el de Document AI (palabras hermanas).
2. **Corrección de inclinación** (`layout.py`): se ajusta una regresión lineal a cada
   línea OCR y se toma la mediana de las pendientes. En 1E la hoja está inclinada
   0.74 %, lo que equivale a ~10 px de desfase entre la izquierda y la derecha.
   Sin esta corrección, los importes de la derecha se asignaban al renglón equivocado.
3. **Filas**: se agrupan las palabras por su coordenada vertical corregida.
4. **Encabezado y pie** (`header.py`): se reconocen la razón social, el título, la fecha y las
   unidades, y se toman los años como nombres de columna. El pie empieza en el primer
   renglón de texto corrido (leyendas, notas, firmas).
5. **Tokens** (`tokens.py`, `amounts.py`): se unen fragmentos numéricos contiguos (`2.667` + `111`) y se
   interpretan formatos como `(57,519)`, `166.380` (miles, no decimales) y `—0—`.
6. **Bloques lado a lado** (`blocks.py`): hay un bloque nuevo cuando aparece texto a la derecha de
   una columna de importes. Así se detecta automáticamente el Activo | Pasivo de 1E.
7. **Columnas** (`blocks.py`): se aplica **DBSCAN** sobre el borde derecho de los importes (los
   números se alinean a la derecha). No hace falta saber cuántas columnas hay.
8. **Ruido OCR** (`assembly.py`): el signo `$` aparece como `SA`, `EA`, `ES`, `69`, `6999`… Se
   descarta una frase corta, sin minúsculas, que cae en la zona de importes. En
   cambio, `-$` se conserva como signo negativo del importe que le sigue.
9. **Ensamblado** (`assembly.py`): se unen los conceptos partidos en dos líneas y los importes
   impresos un poco abajo de su concepto (`RESULTADO NETO` en 1E).
10. **Validación contable** (`validation.py`): es un control de calidad que no
    modifica la tabla. Verifica que cada total sea la suma de las partidas contiguas
    y reporta en el log los que no cuadran. Soporta totales en la misma columna,
    totales en escalera (sub-columnas, como en 1E) y partidas que restan
    (`(Menos) Depreciación`).

### Normalización de conceptos (NLP)

`python main.py data/*.hocr --normalize` genera además `<nombre>_normalizado.csv`;
el CSV principal no cambia. `normalization.py` compara cada concepto con un
catálogo contable estándar usando similitud coseno sobre n-gramas de caracteres
TF-IDF. Esto tolera errores del OCR (`Impuetos por recuperar` → *Impuestos por
recuperar*) y distintas formas de nombrar la misma cuenta (`CLIENTES` /
`Cuentas por cobrar – Neto`), lo que sirve para comparar estados financieros de
distintos clientes.

## Estructura

Cada módulo tiene una sola responsabilidad. `extractor.py` solo orquesta el flujo
en cuatro pasos, así que leerlo da el panorama completo.

```
hocr_table/
  extractor.py      rebuild_table(): orquesta el flujo
  config.py         parámetros del algoritmo (umbrales en un solo lugar)
  ocr_io.py         lectura del hOCR
  layout.py         inclinación, filas y clustering 1-D (DBSCAN)
  header.py         encabezado, años de las columnas y pie de página
  tokens.py         números partidos, notas, clasificación de palabras
  amounts.py        interpretación de importes
  blocks.py         bloques lado a lado y columnas de importes
  assembly.py       renglones, ruido OCR y DataFrame final
  validation.py     verificación de totales (control de calidad)
  normalization.py  homologación de conceptos con TF-IDF (opcional)
main.py             CLI
tests/              pytest
data/               documentos de la prueba (1C, 1E, 3T)
output/             CSV generados
```

