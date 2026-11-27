// laboratorios.h
// ---------------------------------------------------------------------------
// Declaraciones de las funciones que el menu de main.cpp puede ejecutar.
//
// Cada programa vive en su propio archivo .cpp y expone UNA sola funcion
// publica con la firma:
//
//      int labNombre();
//
// Devuelve 0 si todo salio bien o un valor distinto de 0 si hubo un error.
// Todo lo demas (funciones auxiliares, constantes, enums...) queda dentro de
// un namespace anonimo en su .cpp, para que los nombres no choquen entre
// archivos al compilarse juntos en el mismo ejecutable.
//
// COMO AGREGAR UNA OPCION NUEVA AL MENU
//   1. Crear el archivo  mi_programa.cpp  con:
//          #include "laboratorios.h"
//          namespace { /* funciones auxiliares */ }
//          int labMiPrograma() { /* ... */ return 0; }
//   2. Declarar la funcion abajo:      int labMiPrograma();
//   3. Agregar una linea a la tabla LABORATORIOS en main.cpp.
//   4. Agregar mi_programa.cpp al proyecto de Visual Studio
//      (clic derecho en "Source Files" > Agregar > Elemento existente).
// ---------------------------------------------------------------------------
#pragma once

// Camera_Calibration.cpp : calibracion de camara con tablero de ajedrez y
// correccion de distorsion en vivo con la webcam.
int labCalibracionCamara();

// filtro_mediana.cpp : filtro de mediana en vivo con la webcam, con tamano
// del kernel y ruido de sal y pimienta ajustables.
int labFiltroMediana();

// fourier.cpp : espectro de magnitud de la transformada de Fourier en vivo
// con la webcam.
int labTransformadaFourier();

// histograma.cpp : histograma de una imagen en escala de grises.
int labHistograma();

// binarizacion.cpp : umbralizacion con barra de umbral (y Otsu) sobre la
// imagen escaneada de una letra, e identificacion de la letra.
int labBinarizacion();

// transformacion.cpp : morfologia matematica basica
// (erosion, dilatacion, apertura, cierre).
int labMorfologiaBasica();

// vitsegmenter.cpp : segmentacion estilo Vision Transformer (ViT) y mapas de
// caracteristicas de una CNN, sin pesos entrenados.
int labVitSegmenter();

// Variante de linea de comandos del ViT:
//   Project2.exe vit imagen.jpg [patch] [k] [--heads N --spatial F --out DIR --show ...]
// argv[0] debe ser el nombre del programa, como en un main() normal.
int labVitSegmenterArgs(int argc, char** argv);

// caracterizacion.cpp : caracterizacion de una imagen con puntos clave y
// descriptores binarios ORB, y comparacion con una copia rotada y escalada.
int labCaracterizacion();
