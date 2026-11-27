// Caracterizacion de una imagen con ORB (Oriented FAST and Rotated BRIEF)
// ---------------------------------------------------------------------------
// ORB describe una imagen con puntos clave locales, sin entrenamiento: todo
// sale de calculos deterministas sobre los pixeles. Trabaja en dos etapas:
//
//   1) Deteccion (Oriented FAST)
//      - FAST marca como esquina un pixel si, en un circulo de 16 pixeles a su
//        alrededor, hay un arco largo de pixeles todos mas claros o todos mas
//        oscuros que el.
//      - De todas las esquinas se quedan las N con mejor puntaje de Harris.
//      - Se repite en una piramide de escalas (la imagen cada vez mas pequena)
//        para que los puntos se encuentren aunque cambie el tamano.
//      - A cada punto se le asigna una orientacion con el centroide de
//        intensidad del parche (hacia donde "pesa" el brillo).
//
//   2) Descripcion (Rotated BRIEF)
//      - Alrededor de cada punto, ya girado segun su orientacion, se comparan
//        256 pares de pixeles fijos (p1, p2): bit = 1 si I(p1) < I(p2).
//      - El resultado es un descriptor binario de 256 bits (32 bytes): la
//        "huella" del punto. Dos huellas se comparan con la distancia de
//        Hamming (cuantos bits son distintos).
//
// Que muestra el programa:
//   - Ventana 1: los puntos clave dibujados sobre la imagen. Cada punto tiene
//     un color segun su nivel en la piramide (azul = fino, rojo = grueso); en
//     los 40 mas fuertes el circulo es la escala y la linea la orientacion.
//   - Ventana 2: la imagen comparada con una copia rotada y reducida de si
//     misma. Las lineas unen puntos cuyas huellas coinciden: aunque la copia
//     este girada y mas pequena, ORB vuelve a encontrar los mismos puntos.
//     Como se sabe exactamente como se giro la copia, se verifica cada pareja
//     (verde = correcta, rojo = incorrecta).
//   - Consola: numero de puntos, tamano del descriptor, ejemplo de un
//     descriptor en bits, puntos por nivel de la piramide y coincidencias.
//
// Barras de la ventana de coincidencias:
//   Puntos  : numero maximo de puntos clave (x 50).
//   Angulo  : rotacion de la copia en grados.
//   Escala  : tamano de la copia en % (30..100).
//
// Teclas: q o ESC = salir, s = guardar orb_puntos.png y orb_coincidencias.png

#include "laboratorios.h"

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <bitset>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace cv;
using namespace std;

// Lo interno va en un namespace anonimo para que sus nombres no choquen con
// los de otros archivos al compilarse juntos en el mismo ejecutable.
namespace {

const string VENTANA_PUNTOS = "ORB: puntos clave";
const string VENTANA_COINC = "ORB: imagen vs copia rotada y escalada";
const int NIVELES = 8;              // niveles de la piramide de escalas

// Quita espacios y comillas del inicio/final (Windows pone comillas
// al usar "Copiar como ruta de acceso").
string limpiarRuta(string s) {
    const string basura = " \t\r\n\"'";
    size_t ini = s.find_first_not_of(basura);
    if (ini == string::npos) return "";
    size_t fin = s.find_last_not_of(basura);
    return s.substr(ini, fin - ini + 1);
}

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

// Escala la imagen para que su lado mayor mida 'lado' pixeles.
Mat ajustarLado(const Mat& img, int lado) {
    double f = (double)lado / max(img.cols, img.rows);
    Mat out;
    resize(img, out, Size(), f, f, f < 1 ? INTER_AREA : INTER_LINEAR);
    return out;
}

// Gira la imagen 'angulo' grados alrededor de su centro y la escala por
// 'escala'. El lienzo se agranda para que no se recorten las esquinas.
// En 'M' devuelve la matriz afin 2x3 usada, para saber a donde fue cada punto.
Mat rotarEscalar(const Mat& img, double angulo, double escala, Mat& M) {
    double cx = img.cols / 2.0, cy = img.rows / 2.0;

    // Matriz de rotacion + escala alrededor del centro (cx, cy):
    //   a = escala * cos(angulo),  b = escala * sin(angulo)
    //   M = | a   b   (1 - a) * cx - b * cy |
    //       | -b  a   b * cx + (1 - a) * cy |
    double rad = angulo * CV_PI / 180.0;
    double a = escala * cos(rad), b = escala * sin(rad);
    M.create(2, 3, CV_64F);
    M.at<double>(0, 0) = a;   M.at<double>(0, 1) = b;   M.at<double>(0, 2) = (1 - a) * cx - b * cy;
    M.at<double>(1, 0) = -b;  M.at<double>(1, 1) = a;   M.at<double>(1, 2) = b * cx + (1 - a) * cy;

    // Tamano del lienzo que contiene la imagen ya girada
    double ancho = fabs(a) * img.cols + fabs(b) * img.rows;
    double alto = fabs(b) * img.cols + fabs(a) * img.rows;

    // Se desplaza para que el centro quede en el centro del nuevo lienzo
    M.at<double>(0, 2) += ancho / 2.0 - cx;
    M.at<double>(1, 2) += alto / 2.0 - cy;

    Mat out;
    warpAffine(img, out, M, Size(cvCeil(ancho), cvCeil(alto)),
        INTER_LINEAR, BORDER_CONSTANT, Scalar::all(0));
    return out;
}

// Aplica la matriz afin M (2x3) a un punto.
Point2f transformar(const Mat& M, const Point2f& p) {
    return Point2f(
        (float)(M.at<double>(0, 0) * p.x + M.at<double>(0, 1) * p.y + M.at<double>(0, 2)),
        (float)(M.at<double>(1, 0) * p.x + M.at<double>(1, 1) * p.y + M.at<double>(1, 2)));
}

// Dibuja los puntos clave: un punto pequeno por cada uno, con color segun el
// nivel de la piramide donde se encontro (azul = escala fina, rojo = gruesa),
// y el circulo de escala con su orientacion solo para los 'nFuertes' de mayor
// respuesta (dibujarlos todos taparia la imagen).
Mat dibujarPuntos(const Mat& color, const vector<KeyPoint>& puntos, int nFuertes) {
    Mat out = color.clone();
    for (const KeyPoint& k : puntos) {
        double t = (double)max(0, k.octave) / (NIVELES - 1);   // 0..1
        Scalar c(255 * (1 - t), 80, 255 * t);
        circle(out, k.pt, 2, c, FILLED, LINE_AA);
    }
    vector<KeyPoint> fuertes = puntos;
    sort(fuertes.begin(), fuertes.end(),
        [](const KeyPoint& a, const KeyPoint& b) { return a.response > b.response; });
    if ((int)fuertes.size() > nFuertes) fuertes.resize(nFuertes);
    drawKeypoints(out, fuertes, out, Scalar(0, 255, 0),
        DrawMatchesFlags::DRAW_RICH_KEYPOINTS | DrawMatchesFlags::DRAW_OVER_OUTIMG);
    return out;
}

// Imprime un resumen de la caracterizacion en la consola.
void imprimirResumen(const vector<KeyPoint>& puntos, const Mat& descriptores) {
    cout << "\n--- Caracterizacion ORB ---\n";
    cout << "Puntos clave detectados: " << puntos.size() << "\n";
    if (puntos.empty()) return;

    cout << "Descriptor por punto: " << descriptores.cols << " bytes = "
         << descriptores.cols * 8 << " bits (matriz " << descriptores.rows
         << " x " << descriptores.cols << ")\n";

    // Puntos por nivel de la piramide: nivel 0 = imagen original,
    // cada nivel siguiente es 1.2 veces mas pequeno.
    vector<int> porNivel(NIVELES, 0);
    for (const KeyPoint& k : puntos)
        if (k.octave >= 0 && k.octave < NIVELES) porNivel[k.octave]++;
    cout << "Puntos por nivel de la piramide:";
    for (int i = 0; i < NIVELES; ++i) cout << " [" << i << "]=" << porNivel[i];
    cout << "\n";

    // El punto mas fuerte (mayor respuesta de Harris) y su huella binaria
    auto mejor = max_element(puntos.begin(), puntos.end(),
        [](const KeyPoint& a, const KeyPoint& b) { return a.response < b.response; });
    int idx = (int)(mejor - puntos.begin());
    cout << "Punto mas fuerte: (" << cvRound(mejor->pt.x) << ", " << cvRound(mejor->pt.y)
         << "), tamano " << cvRound(mejor->size) << " px, orientacion "
         << cvRound(mejor->angle) << " grados\n";
    cout << "Su descriptor (primeros 64 de " << descriptores.cols * 8 << " bits):\n  ";
    for (int b = 0; b < 8; ++b)
        cout << bitset<8>(descriptores.at<uchar>(idx, b)) << (b == 3 ? "\n  " : " ");
    cout << "\n";
}

} // namespace

// Devuelve 0 al salir normalmente y 1 si no se pudo abrir la imagen.
int labCaracterizacion() {
    cout << "Ingrese la ruta de la imagen: ";
    string ruta;
    getline(cin, ruta);
    ruta = limpiarRuta(ruta);

    Mat color = imread(ruta, IMREAD_COLOR);
    if (color.empty()) {
        cerr << "No se pudo abrir la imagen: " << ruta << endl;
        system("pause");
        return 1;
    }
    color = ajustarLado(color, 520);       // tamano comodo para mostrar
    Mat gris;
    cvtColor(color, gris, COLOR_BGR2GRAY);  // ORB trabaja en escala de grises

    namedWindow(VENTANA_PUNTOS, WINDOW_AUTOSIZE);
    namedWindow(VENTANA_COINC, WINDOW_AUTOSIZE);
    createTrackbar("Puntos x50", VENTANA_COINC, nullptr, 40);
    createTrackbar("Angulo", VENTANA_COINC, nullptr, 360);
    createTrackbar("Escala %", VENTANA_COINC, nullptr, 100);
    setTrackbarPos("Puntos x50", VENTANA_COINC, 10);   // 500 puntos
    setTrackbarPos("Angulo", VENTANA_COINC, 30);
    setTrackbarPos("Escala %", VENTANA_COINC, 70);

    int nAnt = -1, angAnt = -1, escAnt = -1;
    Mat vistaPuntos, vistaCoinc;

    while (true) {
        int n = max(1, getTrackbarPos("Puntos x50", VENTANA_COINC)) * 50;
        int angulo = getTrackbarPos("Angulo", VENTANA_COINC);
        int escalaPct = max(30, getTrackbarPos("Escala %", VENTANA_COINC));

        // Solo se recalcula cuando cambia una barra
        if (n != nAnt || angulo != angAnt || escalaPct != escAnt) {
            bool cambioPuntos = (n != nAnt);
            nAnt = n; angAnt = angulo; escAnt = escalaPct;

            // ---- 1) y 2) Deteccion y descripcion con ORB ----
            // nfeatures = n, factor de escala 1.2 entre niveles, NIVELES niveles
            Ptr<ORB> orb = ORB::create(n, 1.2f, NIVELES);
            vector<KeyPoint> puntos;
            Mat descriptores;
            orb->detectAndCompute(gris, noArray(), puntos, descriptores);
            if (cambioPuntos) imprimirResumen(puntos, descriptores);

            vistaPuntos = etiquetar(dibujarPuntos(color, puntos, 40),
                to_string(puntos.size()) + " puntos ORB (40 fuertes: escala y orientacion)");
            imshow(VENTANA_PUNTOS, vistaPuntos);

            // ---- Misma caracterizacion sobre una copia rotada y escalada ----
            Mat M;
            Mat copia = rotarEscalar(gris, angulo, escalaPct / 100.0, M);
            vector<KeyPoint> puntosCopia;
            Mat descCopia;
            orb->detectAndCompute(copia, noArray(), puntosCopia, descCopia);

            // ---- Emparejar huellas por distancia de Hamming ----
            // Para cada punto de la imagen se buscan las 2 huellas mas parecidas
            // de la copia. Se acepta la pareja solo si la mejor es claramente
            // mejor que la segunda (prueba de proporcion de Lowe, 0.75); asi se
            // descartan puntos ambiguos, como las esquinas repetidas de un patron.
            vector<DMatch> parejas;
            if (descriptores.rows >= 2 && descCopia.rows >= 2) {
                BFMatcher matcher(NORM_HAMMING);
                vector<vector<DMatch>> knn;
                matcher.knnMatch(descriptores, descCopia, knn, 2);
                for (const vector<DMatch>& par : knn)
                    if (par.size() == 2 && par[0].distance < 0.75f * par[1].distance)
                        parejas.push_back(par[0]);
            }

            // ---- Verificacion ----
            // Como se conoce la transformacion M aplicada a la copia, se puede
            // saber a donde deberia ir cada punto: la pareja es correcta si el
            // punto encontrado esta a menos de 8 pixeles de esa posicion.
            vector<DMatch> correctas, incorrectas;
            for (const DMatch& m : parejas) {
                Point2f esperado = transformar(M, puntos[m.queryIdx].pt);
                Point2f obtenido = puntosCopia[m.trainIdx].pt;
                if (norm(esperado - obtenido) < 8.0) correctas.push_back(m);
                else incorrectas.push_back(m);
            }

            // Verde = pareja correcta, rojo = incorrecta
            Mat copiaColor;
            cvtColor(copia, copiaColor, COLOR_GRAY2BGR);
            drawMatches(color, puntos, copiaColor, puntosCopia, incorrectas, vistaCoinc,
                Scalar(0, 0, 255), Scalar::all(-1), vector<char>(),
                DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);
            drawMatches(color, puntos, copiaColor, puntosCopia, correctas, vistaCoinc,
                Scalar(0, 255, 0), Scalar::all(-1), vector<char>(),
                DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS | DrawMatchesFlags::DRAW_OVER_OUTIMG);

            int pct = parejas.empty() ? 0 : (int)(100.0 * correctas.size() / parejas.size());
            vistaCoinc = etiquetar(vistaCoinc,
                "Copia girada " + to_string(angulo) + " grados al " + to_string(escalaPct) +
                "%: " + to_string(parejas.size()) + " parejas, " + to_string(correctas.size()) +
                " correctas (" + to_string(pct) + "%)  verde = correcta, rojo = incorrecta");
            imshow(VENTANA_COINC, vistaCoinc);

            cout << "Copia (" << angulo << " grados, " << escalaPct << "%): "
                 << puntosCopia.size() << " puntos, " << parejas.size()
                 << " parejas, " << correctas.size() << " correctas" << endl;
        }

        int tecla = waitKey(30) & 0xFF;
        if (tecla == 'q' || tecla == 27) break;
        if (tecla == 's') {
            imwrite("orb_puntos.png", vistaPuntos);
            imwrite("orb_coincidencias.png", vistaCoinc);
            cout << "Guardado: orb_puntos.png y orb_coincidencias.png" << endl;
        }
    }

    return 0;
}
