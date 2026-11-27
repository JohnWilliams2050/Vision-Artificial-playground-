# Vision Artificial Playground

**Autor:** Juan Pabon Vargas

Programas de visión artificial en C++ con OpenCV, reunidos en un solo proyecto de Visual Studio. Al ejecutarlo aparece un menú en la terminal para elegir cuál probar:

```
  1) Modelos de camara y calibracion
  2) Filtros: filtro de mediana
  3) Filtros: transformada de Fourier
  4) Histogramas
  5) Umbralizacion y binarizacion
  6) Morfologia matematica: erosion y dilatacion
  7) Segmentacion ViT + CNN
  8) Caracterizacion (ORB)
  0) Salir
```

## Estructura del proyecto

```
Project2.sln                  Solucion de Visual Studio
Project2/
  main.cpp                    Menu de la terminal: lista las opciones y ejecuta la elegida
  laboratorios.h              Declara la funcion de entrada de cada programa
  Camera_Calibration.cpp      1. Calibracion de camara
  filtro_mediana.cpp          2. Filtro de mediana
  fourier.cpp                 3. Transformada de Fourier
  histograma.cpp              4. Histogramas
  binarizacion.cpp            5. Umbralizacion y binarizacion
  transformacion.cpp          6. Morfologia matematica
  vitsegmenter.cpp            7. Segmentacion ViT + CNN
  caracterizacion.cpp         8. Caracterizacion con ORB
  images/                     Fotos del tablero de ajedrez (calibracion) e image_1.jpg
  letras/                     Letras escaneadas de ejemplo para la opcion 5
  calibration.yaml            Resultado de la ultima calibracion
```

Cada programa vive en su propio `.cpp` y expone una sola función (por ejemplo `labHistograma()`); sus funciones auxiliares quedan en un `namespace` anónimo para que no choquen con las de los demás. `main.cpp` tiene una tabla con el nombre, la descripción y la función de cada opción: para agregar un programa nuevo basta con crear su `.cpp`, declarar su función en `laboratorios.h` y añadir una línea a esa tabla.

## Qué hace cada programa

1. **Modelos de cámara y calibración:** detecta las esquinas del tablero de ajedrez en las fotos de `images/`, calcula la matriz intrínseca y los coeficientes de distorsión de la cámara (los guarda en `calibration.yaml`) y luego muestra la webcam en vivo, original y corregida, lado a lado.
2. **Filtro de mediana:** webcam en vivo con una barra para el tamaño del kernel y otra para agregar ruido de sal y pimienta, y así ver cómo el filtro lo elimina conservando los bordes.
3. **Transformada de Fourier:** webcam en vivo junto a su espectro de magnitud (escala logarítmica, frecuencia 0 al centro): bajas frecuencias en el centro, bordes y texturas hacia afuera.
4. **Histogramas:** lee una imagen en escala de grises y dibuja su histograma de 256 niveles; en consola muestra la intensidad más frecuente y la media.
5. **Umbralización y binarización:** sobre la imagen escaneada de una letra, una barra ajusta el umbral (o se usa Otsu) y el programa identifica la letra comparándola con plantillas A–Z.
6. **Morfología matemática:** erosión, dilatación, apertura y cierre sobre una imagen o la webcam, con barras para la operación, el tamaño y la forma del elemento estructurante y el modo gris/binario.
7. **Segmentación ViT + CNN:** divide la imagen en parches, aplica auto-atención estilo Vision Transformer sin entrenamiento y agrupa los parches con k-means; también muestra mapas de filtros tipo CNN. Guarda los resultados como `out_*.png`.
8. **Caracterización (ORB):** detecta puntos clave y calcula sus descriptores binarios ORB, y los empareja con una copia rotada y escalada de la imagen para mostrar que siguen reconociéndose.

## Requisitos

- Windows con Visual Studio 2022 (carga de trabajo "Desarrollo para el escritorio con C++").
- OpenCV 5 instalado en `C:\opencv` (includes en `C:\opencv\build\include`, librerías en `C:\opencv\build\x64\vc16\lib`).
- La carpeta `C:\opencv\build\x64\vc16\bin` en el `PATH` (o en *Propiedades del proyecto > Depuración > Entorno*) para que se encuentren las DLL.
- Una webcam para las opciones 1, 2 y 3.

## Cómo ejecutarlo

1. Clonar el repositorio:
   ```
   git clone https://github.com/JohnWilliams2050/Vision-Artificial-playground-.git
   ```
2. Abrir `Project2.sln` en Visual Studio.
3. Elegir la configuración **Debug | x64** (o Release | x64).
4. Presionar **Ctrl+F5**. Se abre la consola con el menú; escribir el número de una opción y Enter.
5. Al cerrar la ventana de una opción (`q` o `ESC`) se vuelve al menú. `0` sale.

Las opciones que piden una imagen aceptan una ruta (se puede arrastrar el archivo a la consola). Para probar rápido:

- Calibración: usa las fotos de `Project2/images/`.
- Umbralización y binarización: `letras/letra_R.png`.
- Histogramas, segmentación y caracterización: `images/image_1.jpg`.

También se puede ejecutar una opción directamente desde una terminal: `Project2.exe 4` abre la opción 4.
