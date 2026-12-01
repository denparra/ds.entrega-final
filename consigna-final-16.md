# Entrega final: repositorio consolidado del pipeline de ciencia de datos

## Descripción del entregable final

Diagrama conceptual de un repositorio de código consolidado para un pipeline de ciencia de datos.

El entregable final consiste en un Repositorio de GitHub (o equivalente) que contiene el código fuente completo del proyecto integrador. Este repositorio no es solo una carpeta con archivos; es el "gemelo digital" de tu trabajo como científico de datos.

Debe ser un producto autoexplicativo. Cualquier persona (un reclutador, un colega o tu tutor) debería poder clonar el repositorio, seguir las instrucciones del README.md y ejecutar el pipeline completo para ver los resultados. La integración debe ser tal que la salida del script de ingesta alimente al pipeline, este guarde los datos en la base de datos, y el código de ML consuma esos datos para generar la predicción final.

## Errores comunes a evitar al cerrar el entregable final

- **Rutas absolutas:** Usar `C:\Users\MiUsuario\...` en lugar de rutas relativas. Esto romperá el código en cualquier otra computadora.
- **Falta de "limpieza final":** Dejar celdas de notebooks vacías, errores en comentarios o código "muerto" que no se usa.
- **No verificar el README:** No probar si las instrucciones que escribiste realmente funcionan desde cero.
- **Hardcoding de credenciales:** Dejar el token de la API escrito directamente en el código.

## Cierre del programa

Este proyecto final es el testimonio del camino que has recorrido. Empezaste manejando estructuras básicas de Python y hoy eres capaz de diseñar una arquitectura de datos moderna, procesar volúmenes importantes de información con herramientas de alto rendimiento y entrenar modelos de inteligencia artificial validados estadísticamente.

Este no es el fin, sino tu base para el siguiente paso: ya sea un rol profesional como Data Scientist o la especialización en ingeniería de datos o aprendizaje profundo. ¡Es hora de consolidar tu trabajo y mostrar de lo que eres capaz!

## Material de la clase

💡¡Ya está disponible el material! Hacé clic en el enlace de abajo para repasar la presentación de la clase de hoy y refrescar los conceptos clave.

🔗Ver presentación aquí

## Entregable

Repositorio de GitHub (o similar) que contenga la cadena completa del proyecto: ingesta desde API, pipeline de transformación, persistencia en base de datos y entrenamiento del modelo de ML con pipelines de Scikit-Learn. Debe incluir README.md y requirements.txt.

## Objetivo

Consolidar el "Proyecto Integrador" en un repositorio profesional que demuestre el dominio de las herramientas vistas en el programa (Python 3.12, DuckDB, Polars, SQLAlchemy, Scikit-Learn).

## Instrucciones Paso a Paso

### Preparación del Repositorio

- Crea un nuevo repositorio en tu plataforma preferida.
- Define una estructura de carpetas clara (ej: src/ para código, docs/ para documentación, config/ para variables de entorno).

### Integración del Pipeline de Datos

- Incluye el script de Ingesta (Módulo 4/5) que consume la API elegida. Asegúrate de que use .env para las llaves.
- Integra el motor de procesamiento con Polars y DuckDB (Módulo 6/7/8). Los datos ingestados deben fluir hacia este pipeline para ser normalizados.
- Asegura la persistencia usando SQLAlchemy 2.0 (Módulo 9) para guardar los datos procesados en SQLite o una base de datos local.

### Finalización del ML Lab

- Incorpora el código del Pipeline de Scikit-Learn desarrollado en las pre-entregas anteriores (Módulo 10/11).
- El modelo debe leer los datos directamente de la base de datos creada en el paso anterior.
- Asegúrate de incluir la optimización de hiperparámetros (GridSearchCV) y la exportación de métricas finales.

### Documentación Profesional (README.md)

- **Título y Descripción:** ¿Qué problema resuelve tu proyecto?
- **Instalación:** Cómo crear el entorno virtual y ejecutar pip install -r requirements.txt.
- **Uso:** Cómo ejecutar cada parte del flujo (ej: python ingesta.py -> python train.py).
- **Resultados:** Breve tabla o resumen de las métricas obtenidas por el modelo.

### Validación Final

Borra tu base de datos local y vuelve a ejecutar todo el flujo desde cero siguiendo tus propias instrucciones de README. Si todo funciona sin errores, estás listo para entregar.

## Criterios de Evaluación

- **Completitud:** ¿Están presentes todas las etapas (Ingesta, ETL, DB, ML)?
- **Calidad Técnica:** ¿Se manejan errores? ¿El código es legible?
- **Portabilidad:** ¿Incluye requirements.txt y .env.example?
- **Métricas de ML:** ¿El modelo está bien evaluado y no tiene overfitting evidente?
