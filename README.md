# Predicción de abandono de clientes: pipeline de ciencia de datos

**Data Science II · Entrega final**

Este proyecto integra la ingesta de datos, su transformación, la persistencia en
SQLite y el entrenamiento de un modelo de clasificación. La pregunta es:
**¿qué clientes presentan un mayor riesgo estimado de abandonar el servicio?**

El conjunto de datos describe una empresa de telecomunicaciones ficticia; los
resultados son educativos y no deben utilizarse como predicciones para una empresa
real sin una validación adicional.

## Informe complementario

El [informe final en PDF](Informe_Entrega_Final_Dennys_Parra.pdf) presenta la
arquitectura del pipeline, la metodología, los resultados, sus limitaciones y
las indicaciones de reproducibilidad con tablas y gráficos.

## Flujo del proyecto

```text
OpenML API → Parquet → Polars → DuckDB → SQLAlchemy / SQLite
                                             ↓
                              Pipeline de Scikit-Learn + GridSearchCV
                                             ↓
                             modelo, métricas y predicciones de prueba
```

1. **Ingesta:** consulta la API REST de OpenML para el conjunto fijo `42178` y
   descarga el archivo Parquet indicado en sus metadatos.
2. **Transformación:** Polars selecciona las columnas, convierte tipos y valida
   identificadores y etiquetas. DuckDB ordena y prepara la tabla analítica.
3. **Persistencia:** SQLAlchemy crea la tabla `customers` en SQLite y reemplaza
   su contenido dentro de una transacción. Una carga repetida no duplica clientes.
4. **Modelo:** los datos se leen **desde SQLite**. Se reservan datos de prueba
   antes de ajustar el preprocesamiento y se optimiza `C` de una regresión
   logística mediante `GridSearchCV` y validación cruzada estratificada.
5. **Resultados:** se guardan el pipeline entrenado, las métricas y las
   predicciones del conjunto de prueba.

## Fuente y requisitos de la consigna

- [Dataset Telco Customer Churn, OpenML 42178](https://www.openml.org/search?id=42178&type=data).
- [Metadatos de la API](https://www.openml.org/api/v1/json/data/42178) y
  [documentación REST de OpenML](https://docs.openml.org/ecosystem/Rest/).
- El dataset es público y **no requiere una clave API**. `.env.example` documenta
  el tiempo de espera configurable; no hay una credencial ficticia.
- La ingesta consulta primero una API de metadatos y descarga el archivo enlazado;
  queda pendiente confirmar con la profesora que esta modalidad satisface el
  requisito de ingesta desde API.

Se utiliza una versión pública del conjunto trabajado en la pre-entrega M10.
La estructura del preprocesamiento se basa en las ideas de la pre-entrega M9 y
la carga transaccional, en M8.

## Instalación

Requisitos: Python **3.12**, conexión a Internet para instalar dependencias y
consultar OpenML, y Git para clonar el repositorio. La ejecución documentada más
abajo se verificó con Python **3.13.1**; la compatibilidad con 3.12 está pendiente
de comprobar porque esa versión no estaba instalada en el equipo de prueba.

Desde la carpeta raíz de esta entrega:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

En macOS o Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

El archivo `.env` es opcional: si no existe, se usa un tiempo de espera de
30 segundos. No lo publiques si decides añadir configuración privada.

## Ejecución

Con el entorno activado y desde la raíz del proyecto:

```bash
python -m src
```

El comando consulta OpenML, crea o reemplaza el contenido de la tabla
`data/telco.db` y entrena el modelo. Los archivos generados son:

| Archivo | Contenido |
|---|---|
| `data/telco.db` | Base SQLite con la tabla `customers`. |
| `outputs/model.joblib` | Preprocesamiento y clasificador ajustados. |
| `outputs/metrics.json` | Parámetros seleccionados, tamaños y métricas. |
| `outputs/test_predictions.csv` | Identificador, etiqueta real, predicción y probabilidad para el conjunto de prueba. |
| `outputs/run_status.json` | Estado de la última ejecución y SHA-256 del archivo descargado cuando finaliza correctamente. |

La base y los resultados se generan localmente y no se versionan. El archivo
`joblib` debe cargarse solo si procede de una fuente confiable.
Consulta `run_status.json` antes de usar los resultados: solo `complete` indica
que la última ejecución terminó correctamente. Con `failed`, `running` o un
archivo ilegible, los demás artefactos podrían pertenecer a una ejecución anterior
o estar incompletos; vuelve a ejecutar el flujo.
No ejecutes dos instancias simultáneamente sobre la misma carpeta: comparten la
base y los archivos de salida y no cuentan con un bloqueo de concurrencia.

## Evaluación e interpretación

La variable objetivo es `Churn`: `Yes` se codifica como 1 y `No` como 0. La
división es 80 % entrenamiento y 20 % prueba, estratificada y con semilla 42.
Dentro de entrenamiento se selecciona `C` con tres particiones estratificadas,
priorizando el **recall** de la clase que abandona.

El imputado, el escalado y la codificación categórica forman parte del `Pipeline`
y se ajustan dentro de cada partición de entrenamiento, evitando que aprendan
del conjunto de prueba.

| Métrica en `metrics.json` | Interpretación |
|---|---|
| `accuracy` | Proporción total de aciertos. |
| `precision` | Proporción de abandonos reales entre los clientes señalados. |
| `recall` | Proporción de abandonos reales que el modelo detecta. |
| `f1` | Balance entre precision y recall. |
| `confusion_matrix` | Filas reales y columnas predichas, en orden `[No, Yes]`. |
| `train_recall` y `cv_recall` | Referencias para comparar entrenamiento y validación cruzada. |

### Resultado observado

En una ejecución con Python 3.13.1, el dataset descargado incluyó 7.043 clientes:
5.634 para entrenamiento y 1.409 para prueba. Los resultados del conjunto de
prueba fueron:

| Métrica | Resultado |
|---|---:|
| Accuracy | 0,743 |
| Precision | 0,510 |
| Recall | 0,783 |
| F1 | 0,618 |

La matriz de confusión fue `[[754, 281], [81, 293]]`: se detectaron 293 clientes
que abandonaron, mientras que 81 no fueron detectados y 281 se señalaron aunque
no abandonaron. La validación cruzada obtuvo un recall medio de **0,803**,
frente a **0,809** sobre entrenamiento; el valor seleccionado para `C` fue
**10,0**. Estos resultados dependen de los datos y las versiones utilizadas.

El resultado de cada ejecución se encuentra en el `metrics.json` generado. Una
diferencia grande entre entrenamiento y validación o prueba puede ser señal de
sobreajuste, pero su ausencia no garantiza generalización en producción.

La ejecución se verificó con Python 3.13.1, Polars 1.44.2, DuckDB 1.5.6,
SQLAlchemy 2.1.9, pandas 3.1.2, PyArrow 25.0.1 y Scikit-Learn 1.9.1. También
se ejecutó el flujo desde una copia temporal independiente sin base preexistente:
se cargaron 7.043 filas y se exportaron 1.409 predicciones de prueba.

`requirements-tested-py313.txt` registra las versiones exactas utilizadas en
esa ejecución; `requirements.txt` contiene rangos para la instalación general.
El SHA-256 registrado permite comparar el archivo descargado entre ejecuciones,
pero no verifica que el contenido remoto permanezca sin cambios. Ni la semilla
ni los rangos de dependencias garantizan resultados idénticos en el futuro.

Las predicciones exportadas corresponden al conjunto de prueba, cuya etiqueta ya
es conocida: sirven para evaluar el modelo, no para identificar clientes reales
actuales. Correlación o riesgo estimado tampoco demuestran causalidad.

## Pruebas

Con el entorno activado:

```bash
python -m unittest discover -s tests -v
```

Las pruebas crean sus propios datos y bases temporales y simulan OpenML; no
necesitan conexión. Verifican la descarga a partir de metadatos, el rechazo de
un servidor inesperado o una redirección, el flujo completo, la repetición sin
duplicados, el rechazo de valores numéricos inválidos, el estado tras un fallo y
la conservación de la base cuando se recibe un archivo inválido.

Para comprobar la instalación desde cero, crea un entorno nuevo, sigue los pasos
de instalación y ejecución y verifica los archivos indicados. La prueba del
flujo usa un directorio temporal independiente y comprueba la creación de la
base desde cero sin borrar datos existentes.

## Estructura

```text
.
├── .env.example
├── .gitignore
├── Informe_Entrega_Final_Dennys_Parra.pdf
├── README.md
├── consigna-final-16.md
├── requirements.txt
├── requirements-tested-py313.txt
├── src/
│   ├── __init__.py
│   ├── __main__.py
│   └── pipeline.py
└── tests/
    └── test_pipeline.py
```
