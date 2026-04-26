# Flappy Bird AI

Implementación de Flappy Bird con un perceptrón multicapas que aprende a jugar mediante un algoritmo genético. La red controla un pájaro y debe navegar a través de tuberías generadas proceduralmente, mejorando su rendimiento a lo largo de generaciones sucesivas.

![Red entrenando.](images/flappy_demo.gif)

## Autor
- Matías Ezequiel Hernández Rodríguez
- Email: matiasehernandez@gmail.com


## Descripción General

La aplicación simula una población de pájaros, cada uno controlado por una red neuronal. Las redes evolucionan mediante un algoritmo genético, donde los pájaros con mejor rendimiento transmiten sus características a la siguiente generación. Con el tiempo, la población aprende a navegar el entorno con creciente habilidad.

- Tamaño de población: 500 agentes por generación.
- Arquitectura de la red neuronal: 5 nodos de entrada, 8 nodos ocultos, 1 nodo de salida.
- Características de entrada: distancia horizontal a la siguiente tubería, distancia vertical al centro del hueco, velocidad vertical del pájaro, posición vertical del pájaro, tamaño del hueco.
- Operadores genéticos: Mutación (probabilidad 0.12, intensidad 0.8) y selección élite.

## Requisitos

- Compilador compatible con C++11.
- FLTK 1.3+.
- gnuplot (para generación de gráficos de rendimiento).

### Ubuntu / Debian

```bash
sudo apt install libfltk1.3-dev gnuplot
```

## Compilación

```bash
make
```

## Ejecución

```bash
make run
```

## Controles

| Tecla | Acción |
|-------|--------|
| T     | Finalizar entrenamiento y guardar gráfico de rendimiento |

## Archivos Generados

- `./Best Network/best_network.txt` - Pesos de la red neuronal del mejor agente guardados.
- `./Training/training_results.png` - Gráfico de rendimiento generado al finalizar.

## Estructura del Proyecto

```
./
|--- flappy_ai.cpp # Archivo fuente principal
|--- Makefile # Configuración de compilación
|--- Best Network/ # Directorio del modelo guardado (creación automática)
|--- Training/ # Directorio de gráficos de salida (creación automática)
```

## Algoritmo

El proceso de entrenamiento sigue un ciclo evolutivo por generaciones:

1. Inicializar la población con pesos de red neuronal aleatorios.
2. Simular todos los pájaros simultáneamente hasta que todos hayan colisionado.
3. Evaluar aptitud según tuberías superadas y tiempo de supervivencia.
4. Seleccionar la red con mejor rendimiento como élite.
5. Generar nueva población: un élite sin modificar, copias mutadas del élite y redes aleatorias para diversidad
6. Repetir desde el paso 2.

La mejor red guardada se carga automáticamente en ejecuciones posteriores, permitiendo continuar el entrenamiento.

## Licencia

Este proyecto se proporciona con fines educativos y de investigación, está bajo la licencia MIT. Ver el archivo LICENSE para más detalles.

