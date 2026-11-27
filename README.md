# Vision Artificial Playground

**Autor:** JohnWilliams2050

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

## Requisitos

- Windows con Visual Studio 2022 (carga de trabajo "Desarrollo para el escritorio con C++").
- OpenCV 5 instalado en `C:\opencv` (includes en `C:\opencv\build\include`, librerías en `C:\opencv\build\x64\vc16\lib`).
- La carpeta `C:\opencv\build\x64\vc16\bin` en el `PATH` (o en *Propiedades del proyecto > Depuración > Entorno*) para que se encuentren las DLL.
- Una webcam para las opciones 1, 2 y 3.

## Cómo ejecutarlo

1. Clonar el repositorio:
   ```
   git clone https://github.com/JohnWilliams2050/Vision-Artificial-playground.git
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
