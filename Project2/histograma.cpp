// Histograma de una imagen en escala de grises
// ---------------------------------------------------------------------------
// Un histograma cuenta cuantos pixeles hay de cada intensidad:
//   - Eje X: intensidad de 0 (negro) a 255 (blanco), un contenedor (bin) por valor.
//   - Eje Y: numero de pixeles con esa intensidad.
// Lectura rapida:
//   - Imagen oscura          -> picos a la izquierda (cerca de 0).
//   - Imagen brillante       -> picos a la derecha (cerca de 255).
//   - Imagen bien contrastada -> valores repartidos por todo el rango.
//
// Pasos:
//   1) Leer la imagen directamente en escala de grises.
//   2) Calcular el histograma con 256 contenedores (cv::calcHist).
//   3) Normalizar los conteos a la altura del grafico (cv::normalize).
//   4) Dibujar el histograma uniendo los valores con lineas.
//   5) Mostrar la imagen y el histograma.
//
// Teclas: cualquier tecla = cerrar, s = guardar histograma.png

#include "laboratorios.h"

#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>

using namespace cv;
using namespace std;

// Lo interno va en un namespace anonimo para que sus nombres no choquen con
// los de otros archivos al compilarse juntos en el mismo ejecutable.
namespace {

// Quita espacios y comillas del inicio/final (Windows pone comillas
// al usar "Copiar como ruta de acceso").
string limpiarRuta(string s) {
    const string basura = " \t\r\n\"'";
    size_t ini = s.find_first_not_of(basura);
    if (ini == string::npos) return "";
    size_t fin = s.find_last_not_of(basura);
    return s.substr(ini, fin - ini + 1);
}

// Escala la imagen para que quepa en pantalla (solo si es muy grande).
Mat ajustarParaMostrar(const Mat& img, int maxLado = 700) {
    int lado = max(img.cols, img.rows);
    if (lado <= maxLado) return img;
    Mat out;
    double f = (double)maxLado / lado;
    resize(img, out, Size(), f, f, INTER_AREA);
    return out;
}

} // namespace

// Devuelve 0 al salir normalmente y 1 si no se pudo abrir la imagen.
int labHistograma() {
    // ---- 1) Leer la imagen en escala de grises ----
    cout << "Ingrese la ruta de la imagen: ";
    string ruta;
    getline(cin, ruta);
    ruta = limpiarRuta(ruta);

    Mat imagen = imread(ruta, IMREAD_GRAYSCALE);
    if (imagen.empty()) {
        cerr << "No se pudo abrir la imagen: " << ruta << endl;
        system("pause");
        return 1;
    }

    // ---- 2) Calcular el histograma ----
    int histSize = 256;                 // numero de contenedores (uno por intensidad)
    float rango[] = { 0, 256 };         // rango de intensidades [0, 256)
    const float* histRange = { rango };
    Mat hist;
    calcHist(&imagen, 1, 0, Mat(), hist, 1, &histSize, &histRange);

    // Datos para la consola: intensidad mas frecuente y media
    Point maxLoc;
    double maxConteo;
    minMaxLoc(hist, nullptr, &maxConteo, nullptr, &maxLoc);
    Scalar media = mean(imagen);
    cout << "Pixeles: " << imagen.total()
         << " | intensidad mas frecuente: " << maxLoc.y
         << " (" << (int)maxConteo << " pixeles)"
         << " | intensidad media: " << (int)media[0] << endl;

    // ---- 3) Normalizar a la altura del grafico ----
    int histW = 512, histH = 400;
    normalize(hist, hist, 0, histH, NORM_MINMAX);

    // ---- 4) Dibujar ----
    // Cada contenedor ocupa binW pixeles de ancho; se unen los valores
    // consecutivos con una linea.
    int binW = cvRound((double)histW / histSize);
    Mat histImagen(histH, histW, CV_8UC3, Scalar(255, 255, 255));
    for (int i = 1; i < histSize; i++) {
        line(histImagen,
            Point(binW * (i - 1), histH - cvRound(hist.at<float>(i - 1))),
            Point(binW * i, histH - cvRound(hist.at<float>(i))),
            Scalar(0, 0, 0), 2, LINE_8, 0);
    }

    // Eje X con referencias de intensidad (0 = negro, 255 = blanco)
    Mat grafico;
    copyMakeBorder(histImagen, grafico, 0, 30, 0, 0, BORDER_CONSTANT, Scalar(255, 255, 255));
    for (int v : { 0, 64, 128, 192, 255 }) {
        int x = binW * v;
        line(grafico, Point(x, histH), Point(x, histH + 6), Scalar(0, 0, 0), 1);
        putText(grafico, to_string(v), Point(min(x, histW - 28), histH + 22),
            FONT_HERSHEY_SIMPLEX, 0.45, Scalar(0, 0, 0), 1, LINE_AA);
    }

    // ---- 5) Mostrar ----
    imshow("Imagen en escala de grises", ajustarParaMostrar(imagen));
    imshow("Histograma", grafico);

    int tecla = waitKey(0) & 0xFF;
    if (tecla == 's') {
        imwrite("histograma.png", grafico);
        cout << "Guardado: histograma.png" << endl;
    }

    return 0;
}
