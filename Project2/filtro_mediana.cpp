// Filtro de mediana en vivo con la webcam
// ---------------------------------------------------------------------------
// El filtro de mediana es un filtro espacial NO lineal: en lugar de hacer una
// suma ponderada de los vecinos (como el filtro de caja o el gaussiano),
// ordena los valores de la vecindad k x k de cada pixel y lo reemplaza por el
// valor del medio (la mediana). Por eso elimina muy bien el ruido de
// "sal y pimienta" (pixeles sueltos blancos o negros) sin desenfocar tanto
// los bordes.
//
// Barras de la ventana:
//   Tamano : intensidad del filtro. El kernel es de (2*valor + 1) x (2*valor + 1);
//            0 = sin filtro, 1 = 3x3, 2 = 5x5, ...
//   Ruido  : porcentaje de pixeles que se convierten en sal o pimienta antes
//            de filtrar (0 = imagen original), para ver lo que el filtro corrige.
//
// Teclas: q o ESC = salir, s = guardar mediana.png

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

const string VENTANA = "Filtro de mediana: Entrada | Filtrada";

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

// Agrega ruido de sal y pimienta: 'porcentaje' % de los pixeles se vuelven
// blancos (sal) o negros (pimienta), mitad y mitad.
void agregarSalPimienta(Mat& img, int porcentaje) {
    if (porcentaje <= 0) return;
    Mat azar(img.size(), CV_8U);
    randu(azar, 0, 200);   // valores 0..199, cada uno equivale a 0.5 %
    img.setTo(Scalar::all(255), azar < porcentaje);                       // sal
    img.setTo(Scalar::all(0), (azar >= porcentaje) & (azar < 2 * porcentaje)); // pimienta
}

} // namespace

// Devuelve 0 al salir normalmente y 1 si no se pudo abrir la webcam.
int labFiltroMediana() {
    VideoCapture cap(0);
    if (!cap.isOpened()) {
        cerr << "No se pudo abrir la webcam." << endl;
        system("pause");
        return 1;
    }

    namedWindow(VENTANA, WINDOW_AUTOSIZE);
    createTrackbar("Tamano", VENTANA, nullptr, 10);
    createTrackbar("Ruido %", VENTANA, nullptr, 30);
    setTrackbarPos("Tamano", VENTANA, 1);
    setTrackbarPos("Ruido %", VENTANA, 5);

    while (true) {
        Mat frame;
        if (!cap.read(frame) || frame.empty()) break;
        frame = redimensionar(frame);

        int k = getTrackbarPos("Tamano", VENTANA);
        int ruido = getTrackbarPos("Ruido %", VENTANA);
        int lado = 2 * k + 1;   // medianBlur exige un tamano impar

        // ---- Entrada: el frame con (o sin) ruido de sal y pimienta ----
        Mat entrada = frame.clone();
        agregarSalPimienta(entrada, ruido);

        // ---- Filtro de mediana: cada pixel = mediana de su vecindad lado x lado ----
        Mat filtrada;
        if (lado > 1) medianBlur(entrada, filtrada, lado);
        else filtrada = entrada.clone();

        // ---- Mostrar ----
        string titulo = (lado > 1)
            ? "Mediana " + to_string(lado) + "x" + to_string(lado)
            : string("Sin filtro");
        vector<Mat> paneles = {
            etiquetar(entrada, "Entrada (ruido " + to_string(ruido) + "%)"),
            etiquetar(filtrada, titulo)
        };
        Mat panel;
        hconcat(paneles, panel);
        imshow(VENTANA, panel);

        int tecla = waitKey(30) & 0xFF;
        if (tecla == 'q' || tecla == 27) break;
        if (tecla == 's') {
            imwrite("mediana.png", panel);
            cout << "Guardado: mediana.png" << endl;
        }
    }

    return 0;
}
