// Transformada de Fourier en vivo con la webcam
// ---------------------------------------------------------------------------
// La transformada discreta de Fourier (DFT) en 2D descompone la imagen en una
// suma de ondas seno y coseno (ortogonales entre si) de distintas frecuencias
// y direcciones. El espectro de magnitud muestra cuanta energia tiene cada
// frecuencia:
//   - Centro del espectro      -> bajas frecuencias (zonas suaves, sombreado).
//   - Hacia los bordes          -> altas frecuencias (bordes, texturas finas).
//   - Una linea brillante en una direccion indica bordes perpendiculares a
//     ella en la imagen (por ejemplo, bordes verticales -> linea horizontal).
//
// Pasos por cada frame:
//   1) Escala de grises y relleno hasta un tamano optimo para la DFT.
//   2) DFT -> parte real e imaginaria -> magnitud = sqrt(Re^2 + Im^2).
//   3) Escala logaritmica log(1 + magnitud): la componente continua (DC) es
//      muchisimo mayor que el resto y sin el log solo se veria un punto.
//   4) Reordenar cuadrantes para que la frecuencia 0 quede en el centro.
//   5) Normalizar a 0..255 para poder mostrarlo.
//
// Teclas: q o ESC = salir, s = guardar fourier.png

#include "laboratorios.h"

#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
#include <vector>

using namespace cv;
using namespace std;

// Lo interno va en un namespace anonimo para que sus nombres no choquen con
// los de otros archivos al compilarse juntos en el mismo ejecutable.
namespace {

const string VENTANA = "Transformada de Fourier: Imagen | Espectro de magnitud";

// Convierte a BGR (si hace falta) y escribe un titulo arriba.
Mat etiquetar(const Mat& img, const string& texto) {
    Mat out;
    if (img.channels() == 1) cvtColor(img, out, COLOR_GRAY2BGR);
    else out = img.clone();
    rectangle(out, Point(0, 0), Point(out.cols, 28), Scalar(0, 0, 0), FILLED);
    putText(out, texto, Point(8, 20), FONT_HERSHEY_SIMPLEX, 0.5,
        Scalar(255, 255, 255), 1, LINE_AA);
    return out;
}

// Escala la imagen a un ancho fijo manteniendo la proporcion.
Mat redimensionar(const Mat& img, int ancho = 420) {
    int alto = img.rows * ancho / img.cols;
    Mat out;
    resize(img, out, Size(ancho, alto));
    return out;
}

// Intercambia los cuadrantes (1 <-> 3 y 2 <-> 4) para llevar la frecuencia 0
// de la esquina superior izquierda al centro de la imagen.
void centrarEspectro(Mat& mag) {
    // Se recorta a tamano par para que los cuatro cuadrantes sean iguales
    mag = mag(Rect(0, 0, mag.cols & -2, mag.rows & -2));
    int cx = mag.cols / 2, cy = mag.rows / 2;

    Mat q0(mag, Rect(0, 0, cx, cy));     // superior izquierdo
    Mat q1(mag, Rect(cx, 0, cx, cy));    // superior derecho
    Mat q2(mag, Rect(0, cy, cx, cy));    // inferior izquierdo
    Mat q3(mag, Rect(cx, cy, cx, cy));   // inferior derecho

    Mat tmp;
    q0.copyTo(tmp); q3.copyTo(q0); tmp.copyTo(q3);
    q1.copyTo(tmp); q2.copyTo(q1); tmp.copyTo(q2);
}

// Calcula el espectro de magnitud (centrado, en escala log, 0..255) de una
// imagen en escala de grises.
Mat espectroMagnitud(const Mat& gris) {
    // 1) Relleno con ceros hasta un tamano que la DFT calcula rapido
    Mat relleno;
    int m = getOptimalDFTSize(gris.rows);
    int n = getOptimalDFTSize(gris.cols);
    copyMakeBorder(gris, relleno, 0, m - gris.rows, 0, n - gris.cols,
        BORDER_CONSTANT, Scalar::all(0));

    // 2) DFT compleja: dos planos (parte real, parte imaginaria)
    Mat planos[] = { Mat_<float>(relleno), Mat::zeros(relleno.size(), CV_32F) };
    Mat complejo;
    merge(planos, 2, complejo);
    dft(complejo, complejo);
    split(complejo, planos);

    Mat mag;
    magnitude(planos[0], planos[1], mag);   // sqrt(Re^2 + Im^2)

    // 3) Escala logaritmica
    mag += Scalar::all(1);
    log(mag, mag);

    // 4) Frecuencia 0 al centro
    centrarEspectro(mag);

    // 5) A 0..255 para mostrar
    Mat out;
    normalize(mag, mag, 0, 255, NORM_MINMAX);
    mag.convertTo(out, CV_8U);
    resize(out, out, gris.size());   // mismo tamano que la imagen para unirlos
    return out;
}

} // namespace

// Devuelve 0 al salir normalmente y 1 si no se pudo abrir la webcam.
int labTransformadaFourier() {
    VideoCapture cap(0);
    if (!cap.isOpened()) {
        cerr << "No se pudo abrir la webcam." << endl;
        system("pause");
        return 1;
    }

    namedWindow(VENTANA, WINDOW_AUTOSIZE);

    while (true) {
        Mat frame;
        if (!cap.read(frame) || frame.empty()) break;
        frame = redimensionar(frame);

        Mat gris;
        cvtColor(frame, gris, COLOR_BGR2GRAY);

        Mat espectro = espectroMagnitud(gris);

        vector<Mat> paneles = {
            etiquetar(gris, "Imagen (dominio espacial)"),
            etiquetar(espectro, "|F(u,v)| log, centrado (frecuencia)")
        };
        Mat panel;
        hconcat(paneles, panel);
        imshow(VENTANA, panel);

        int tecla = waitKey(30) & 0xFF;
        if (tecla == 'q' || tecla == 27) break;
        if (tecla == 's') {
            imwrite("fourier.png", panel);
            cout << "Guardado: fourier.png" << endl;
        }
    }

    return 0;
}
