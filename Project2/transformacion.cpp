// Morfologia Matematica con OpenCV (C++) - Operaciones basicas
// -------------------------------------------------------------
// Al ejecutar, el programa pide la ruta de la imagen por consola.
// Si se deja vacia (solo Enter), usa la webcam.
//
// Barras de la ventana:
//   Operacion: 0 = Erosion
//              1 = Dilatacion
//              2 = Apertura  (erosion -> dilatacion)
//              3 = Cierre    (dilatacion -> erosion)
//   Tamano   : tamano del elemento estructurante (lado = 2*valor + 1)
//   Forma    : 0 = Cuadrado, 1 = Disco (elipse), 2 = Cruz,
//              3 = Linea horizontal, 4 = Linea vertical
//   Binaria  : 0 = escala de grises, 1 = binaria, 2 = binaria invertida
//   Umbral   : umbral de binarizacion (solo si Binaria != 0)
//
// Teclas: q o ESC = salir, s = guardar resultado.png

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

static const string VENTANA = "Morfologia: Original | Resultado";

enum Operacion { EROSION, DILATACION, APERTURA, CIERRE, NUM_OPS };

static const char* NOMBRES_OPS[NUM_OPS] = {
    "Erosion", "Dilatacion", "Apertura", "Cierre"
};

static const char* NOMBRES_FORMAS[5] = {
    "Cuadrado", "Disco", "Cruz", "Linea H", "Linea V"
};

// Convierte a BGR (si hace falta) y escribe un titulo arriba.
static Mat etiquetar(const Mat& img, const string& texto) {
    Mat out;
    if (img.channels() == 1) cvtColor(img, out, COLOR_GRAY2BGR);
    else out = img.clone();
    rectangle(out, Point(0, 0), Point(out.cols, 28), Scalar(0, 0, 0), FILLED);
    putText(out, texto, Point(8, 20), FONT_HERSHEY_SIMPLEX, 0.5,
        Scalar(255, 255, 255), 1, LINE_AA);
    return out;
}

static Mat redimensionar(const Mat& img, int ancho = 420) {
    int alto = img.rows * ancho / img.cols;
    Mat out;
    resize(img, out, Size(ancho, alto));
    return out;
}

// Quita espacios y comillas del inicio/final (Windows pone comillas
// al usar "Copiar como ruta de acceso").
static string limpiarRuta(string s) {
    const string basura = " \t\r\n\"'";
    size_t ini = s.find_first_not_of(basura);
    if (ini == string::npos) return "";
    size_t fin = s.find_last_not_of(basura);
    return s.substr(ini, fin - ini + 1);
}

// Elemento estructurante segun la forma elegida.
static Mat crearKernel(int forma, int lado) {
    switch (forma) {
    case 0:  return getStructuringElement(MORPH_RECT, Size(lado, lado));
    case 1:  return getStructuringElement(MORPH_ELLIPSE, Size(lado, lado));
    case 2:  return getStructuringElement(MORPH_CROSS, Size(lado, lado));
    case 3:  return Mat::ones(1, lado, CV_8U);   // linea horizontal
    default: return Mat::ones(lado, 1, CV_8U);   // linea vertical
    }
}

// Aplica la operacion basica elegida.
static Mat aplicar(int op, const Mat& base, const Mat& kernel) {
    Mat out;
    switch (op) {
    case EROSION:    erode(base, out, kernel);  break;   // minimo local / AND
    case DILATACION: dilate(base, out, kernel); break;   // maximo local / OR
    case APERTURA:   morphologyEx(base, out, MORPH_OPEN, kernel); break;
    case CIERRE:     morphologyEx(base, out, MORPH_CLOSE, kernel); break;
    default:         out = base.clone();
    }
    return out;
}

} // namespace

// ------------------------------------------------------------------
// Devuelve 0 al salir normalmente y 1 si no se pudo abrir la entrada.
// ------------------------------------------------------------------
int labMorfologiaBasica() {
    // ---- Pedir la ruta al usuario ----
    cout << "Ingrese la ruta de la imagen (Enter para usar la webcam): ";
    string ruta;
    getline(cin, ruta);
    ruta = limpiarRuta(ruta);

    Mat imagenFija;
    VideoCapture cap;
    bool usaImagen = false;

    if (!ruta.empty()) {
        imagenFija = imread(ruta);
        if (imagenFija.empty()) {
            cerr << "No se pudo abrir la imagen: " << ruta << endl;
            system("pause");
            return 1;
        }
        usaImagen = true;
    }
    else {
        cap.open(0);
        if (!cap.isOpened()) {
            cerr << "No se pudo abrir la webcam." << endl;
            system("pause");
            return 1;
        }
    }

    // ---- Ventana y barras ----
    namedWindow(VENTANA, WINDOW_AUTOSIZE);
    createTrackbar("Operacion", VENTANA, nullptr, NUM_OPS - 1);
    createTrackbar("Tamano", VENTANA, nullptr, 15);
    createTrackbar("Forma", VENTANA, nullptr, 4);
    createTrackbar("Binaria", VENTANA, nullptr, 2);
    createTrackbar("Umbral", VENTANA, nullptr, 255);
    setTrackbarPos("Operacion", VENTANA, 0);
    setTrackbarPos("Tamano", VENTANA, 2);
    setTrackbarPos("Forma", VENTANA, 0);
    setTrackbarPos("Binaria", VENTANA, 0);
    setTrackbarPos("Umbral", VENTANA, 127);

    while (true) {
        // ---- Obtener frame ----
        Mat frame;
        if (usaImagen) {
            frame = imagenFija.clone();
        }
        else if (!cap.read(frame) || frame.empty()) {
            break;
        }

        frame = redimensionar(frame);
        Mat gris;
        cvtColor(frame, gris, COLOR_BGR2GRAY);

        // ---- Leer parametros ----
        int op = getTrackbarPos("Operacion", VENTANA);
        int k = getTrackbarPos("Tamano", VENTANA);
        int forma = getTrackbarPos("Forma", VENTANA);
        int binaria = getTrackbarPos("Binaria", VENTANA);
        int umbral = getTrackbarPos("Umbral", VENTANA);

        int lado = 2 * k + 1;  // siempre impar: 1, 3, 5, ...
        Mat kernel = crearKernel(forma, lado);

        // ---- Imagen de entrada: gris o binaria ----
        Mat base;
        string modo;
        if (binaria == 0) {
            base = gris;
            modo = "Grises";
        }
        else {
            threshold(gris, base, umbral, 255,
                binaria == 2 ? THRESH_BINARY_INV : THRESH_BINARY);
            modo = (binaria == 2) ? "Binaria inv" : "Binaria";
        }

        // ---- Operacion morfologica ----
        Mat resultado = aplicar(op, base, kernel);

        // ---- Mostrar ----
        string info = string(NOMBRES_OPS[op]) + " | " + NOMBRES_FORMAS[forma] +
            " " + to_string(lado) + "x" + to_string(lado);
        vector<Mat> paneles = {
            etiquetar(base, "Original (" + modo + ")"),
            etiquetar(resultado, info)
        };
        Mat panel;
        hconcat(paneles, panel);
        imshow(VENTANA, panel);

        int tecla = waitKey(30) & 0xFF;
        if (tecla == 'q' || tecla == 27) break;
        if (tecla == 's') {
            imwrite("resultado.png", panel);
            cout << "Guardado: resultado.png" << endl;
        }
    }

    return 0;
}