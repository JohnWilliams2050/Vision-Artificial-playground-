// Umbralizacion, binarizacion e identificacion de una letra escaneada
// ---------------------------------------------------------------------------
// La binarizacion convierte la imagen en escala de grises en una imagen de
// solo dos valores comparando cada pixel con un umbral T:
//      salida(x,y) = 255  si  gris(x,y) >  T
//                    0    si  gris(x,y) <= T
// Con un buen umbral la letra (primer plano) queda separada del papel (fondo).
//
// Despues se identifica la letra:
//   1) Se toma la region que ocupa la letra en la imagen binaria y se escala
//      a un tamano fijo (manteniendo la proporcion).
//   2) Se generan plantillas de A-Z y a-z con las fuentes de OpenCV, normalizadas
//      de la misma forma.
//   3) Se compara la letra con cada plantilla con correlacion normalizada
//      (1 = identicas). La plantilla mas parecida da la letra.
//   Se informa la letra sin distinguir mayuscula/minuscula: una letra suelta
//   no tiene renglon de referencia, y formas como o/O, s/S o x/X son iguales
//   al escalarlas.
// Si el umbral es malo (letra rota o fondo manchado) la identificacion falla:
// asi se ve por que la binarizacion es un paso clave antes del reconocimiento.
//
// Barras de la ventana:
//   Umbral : valor T de 0 a 255.
//   Otsu   : 1 = calcula T automaticamente con el metodo de Otsu
//            (ignora la barra Umbral).
//
// Teclas: q o ESC = salir, s = guardar binarizada.png

#include "laboratorios.h"

#include <opencv2/opencv.hpp>
#include <cctype>
#include <iostream>
#include <string>
#include <vector>

using namespace cv;
using namespace std;

// Lo interno va en un namespace anonimo para que sus nombres no choquen con
// los de otros archivos al compilarse juntos en el mismo ejecutable.
namespace {

const string VENTANA = "Binarizacion: Original | Binarizada | Letra";
const int LADO = 48;          // tamano de la letra normalizada (LADO x LADO)
const double MIN_PUNTAJE = 0.5;   // por debajo de esto no se da por reconocida

// Una plantilla: la letra que representa y su imagen normalizada.
struct Plantilla {
    char letra;
    Mat img;                  // LADO x LADO, CV_32F, suavizada
};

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

// Escala la imagen a una altura fija manteniendo la proporcion.
Mat aAltura(const Mat& img, int alto) {
    int ancho = max(1, img.cols * alto / img.rows);
    Mat out;
    resize(img, out, Size(ancho, alto), 0, 0, INTER_AREA);
    return out;
}

// Recibe una imagen binaria con la letra en blanco (255) sobre negro y
// devuelve la letra recortada, centrada en un cuadro LADO x LADO, en CV_32F
// y suavizada (para tolerar pequenas diferencias de forma y grosor).
// 'caja' devuelve el rectangulo que ocupa la letra. Devuelve una Mat vacia
// si no hay nada en primer plano.
Mat normalizarLetra(const Mat& bin, Rect* caja = nullptr) {
    // Componentes conectados: se descartan manchas pequenas (ruido del escaneo)
    // pero se conservan partes separadas de la letra (como el punto de la i).
    Mat etiquetas, stats, centroides;
    int n = connectedComponentsWithStats(bin, etiquetas, stats, centroides, 8);
    int areaMax = 0;
    for (int i = 1; i < n; ++i) areaMax = max(areaMax, stats.at<int>(i, CC_STAT_AREA));
    if (areaMax == 0) return Mat();

    // Se conservan los componentes grandes y el rectangulo que los contiene
    // se arma uniendo (operador |) las cajas de cada componente.
    Mat limpia = Mat::zeros(bin.size(), CV_8U);
    Rect r;
    for (int i = 1; i < n; ++i) {
        if (stats.at<int>(i, CC_STAT_AREA) >= areaMax * 0.05) {
            limpia.setTo(255, etiquetas == i);
            Rect cajaComp(stats.at<int>(i, CC_STAT_LEFT), stats.at<int>(i, CC_STAT_TOP),
                stats.at<int>(i, CC_STAT_WIDTH), stats.at<int>(i, CC_STAT_HEIGHT));
            r = r.empty() ? cajaComp : (r | cajaComp);
        }
    }
    if (caja) *caja = r;
    Mat recorte = limpia(r);

    // Escala el lado mayor a LADO-8 (deja 4 pixeles de margen) sin deformar
    int interior = LADO - 8;
    double f = (double)interior / max(r.width, r.height);
    Size nuevo(max(1, cvRound(r.width * f)), max(1, cvRound(r.height * f)));
    Mat escalada;
    resize(recorte, escalada, nuevo, 0, 0, INTER_AREA);

    Mat cuadro = Mat::zeros(LADO, LADO, CV_8U);
    escalada.copyTo(cuadro(Rect((LADO - nuevo.width) / 2, (LADO - nuevo.height) / 2,
        nuevo.width, nuevo.height)));

    Mat out;
    cuadro.convertTo(out, CV_32F, 1.0 / 255);
    GaussianBlur(out, out, Size(5, 5), 1.5);
    return out;
}

// Dibuja cada letra con varias fuentes y grosores de OpenCV y la normaliza
// igual que la letra escaneada.
vector<Plantilla> crearPlantillas() {
    const int fuentes[] = {
        FONT_HERSHEY_SIMPLEX, FONT_HERSHEY_DUPLEX, FONT_HERSHEY_COMPLEX,
        FONT_HERSHEY_TRIPLEX, FONT_HERSHEY_PLAIN
    };
    const int grosores[] = { 3, 6, 10 };
    string letras;
    for (char c = 'A'; c <= 'Z'; ++c) letras += c;
    for (char c = 'a'; c <= 'z'; ++c) letras += c;

    vector<Plantilla> plantillas;
    for (char c : letras) {
        for (int fuente : fuentes) {
            for (int grosor : grosores) {
                Mat lienzo = Mat::zeros(260, 260, CV_8U);
                double escala = (fuente == FONT_HERSHEY_PLAIN) ? 10.0 : 5.0;
                putText(lienzo, string(1, c), Point(40, 190), fuente, escala,
                    Scalar(255), grosor, LINE_AA);
                Mat bin;
                threshold(lienzo, bin, 127, 255, THRESH_BINARY);
                Mat norm = normalizarLetra(bin);
                if (!norm.empty()) plantillas.push_back({ c, norm });
            }
        }
    }
    return plantillas;
}

// Correlacion normalizada entre dos imagenes del mismo tamano (-1..1).
double correlacion(const Mat& a, const Mat& b) {
    Mat r;
    matchTemplate(a, b, r, TM_CCOEFF_NORMED);
    return r.at<float>(0, 0);
}

// Busca la plantilla mas parecida. Devuelve la letra y su puntaje.
char identificar(const Mat& letra, const vector<Plantilla>& plantillas,
    double& mejorPuntaje, Mat& mejorImg) {
    char mejor = '?';
    mejorPuntaje = -1;
    for (const Plantilla& p : plantillas) {
        double s = correlacion(letra, p.img);
        if (s > mejorPuntaje) {
            mejorPuntaje = s;
            mejor = p.letra;
            mejorImg = p.img;
        }
    }
    return mejor;
}

// Pasa una imagen normalizada CV_32F (0..1) a CV_8U para mostrarla.
Mat aMostrable(const Mat& norm32, int alto) {
    Mat m;
    normalize(norm32, m, 0, 255, NORM_MINMAX, CV_8U);
    resize(m, m, Size(alto, alto), 0, 0, INTER_NEAREST);
    return m;
}

} // namespace

// Devuelve 0 al salir normalmente y 1 si no se pudo abrir la imagen.
int labBinarizacion() {
    cout << "Ingrese la ruta de la imagen escaneada de una letra: ";
    string ruta;
    getline(cin, ruta);
    ruta = limpiarRuta(ruta);

    Mat original = imread(ruta, IMREAD_COLOR);
    if (original.empty()) {
        cerr << "No se pudo abrir la imagen: " << ruta << endl;
        system("pause");
        return 1;
    }

    // Se trabaja a una altura fija para que la ventana tenga un tamano comodo
    const int ALTO = 360;
    original = aAltura(original, ALTO);
    Mat gris;
    cvtColor(original, gris, COLOR_BGR2GRAY);

    cout << "Generando plantillas de letras..." << endl;
    vector<Plantilla> plantillas = crearPlantillas();

    namedWindow(VENTANA, WINDOW_AUTOSIZE);
    createTrackbar("Umbral", VENTANA, nullptr, 255);
    createTrackbar("Otsu", VENTANA, nullptr, 1);
    setTrackbarPos("Umbral", VENTANA, 127);
    setTrackbarPos("Otsu", VENTANA, 0);

    int umbralAnterior = -1, otsuAnterior = -1;
    Mat panel;

    while (true) {
        int umbral = getTrackbarPos("Umbral", VENTANA);
        int otsu = getTrackbarPos("Otsu", VENTANA);

        // Solo se recalcula cuando cambia una barra
        if (umbral != umbralAnterior || otsu != otsuAnterior) {
            umbralAnterior = umbral;
            otsuAnterior = otsu;

            // ---- Binarizacion ----
            Mat bin;
            double T = threshold(gris, bin, umbral, 255,
                otsu ? THRESH_BINARY | THRESH_OTSU : THRESH_BINARY);

            // ---- Letra en blanco sobre negro ----
            // En un escaneo normal la letra es oscura y el papel claro, asi
            // que casi todo queda en blanco. Si es asi se invierte para que
            // la letra sea el primer plano (blanco).
            Mat letraBlanca = bin;
            if (countNonZero(bin) > (int)bin.total() / 2) bitwise_not(bin, letraBlanca);

            // ---- Identificacion ----
            Rect caja;
            Mat norm = normalizarLetra(letraBlanca, &caja);
            string texto = "Letra: ?";
            Mat vistaLetra = Mat::zeros(ALTO, (ALTO - 28) / 2, CV_8U);
            if (!norm.empty()) {
                double puntaje;
                Mat mejorImg;
                char letra = identificar(norm, plantillas, puntaje, mejorImg);
                // Con una correlacion baja la forma no se parece a ninguna letra
                // (umbral mal elegido, letra rota o fondo manchado)
                char buf[64];
                if (puntaje >= MIN_PUNTAJE)
                    snprintf(buf, sizeof(buf), "Letra: %c (%.0f%%)",
                        (char)toupper((unsigned char)letra), puntaje * 100);
                else
                    snprintf(buf, sizeof(buf), "Letra: ? (%.0f%%)", puntaje * 100);
                texto = buf;
                cout << "T = " << (int)T << "  ->  " << texto << endl;

                // Arriba la letra normalizada, abajo la plantilla mas parecida
                // (se deja libre la franja superior donde va el titulo)
                int lado = (ALTO - 28) / 2;
                Mat franja = Mat::zeros(ALTO - 2 * lado, lado, CV_8U);
                vector<Mat> partes = { franja, aMostrable(norm, lado), aMostrable(mejorImg, lado) };
                vconcat(partes, vistaLetra);
            }

            // ---- Panel ----
            Mat binColor;
            cvtColor(bin, binColor, COLOR_GRAY2BGR);
            if (!norm.empty()) rectangle(binColor, caja, Scalar(0, 0, 255), 2);
            string tituloBin = string(otsu ? "Otsu" : "Umbral") + " T = " + to_string((int)T);
            vector<Mat> paneles = {
                etiquetar(original, "Original"),
                etiquetar(binColor, tituloBin),
                etiquetar(vistaLetra, texto)
            };
            hconcat(paneles, panel);
            imshow(VENTANA, panel);
        }

        int tecla = waitKey(30) & 0xFF;
        if (tecla == 'q' || tecla == 27) break;
        if (tecla == 's') {
            imwrite("binarizada.png", panel);
            cout << "Guardado: binarizada.png" << endl;
        }
    }

    return 0;
}
