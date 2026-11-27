// Segmentacion estilo ViT + mapas de caracteristicas de una CNN
// (OpenCV + C++14), sin pesos entrenados.
//
// Flujo
//   CNN : convolucion (Sobel / Laplaciano / Gaussiano / Gabor) -> ReLU -> max-pool 2x2
//   ViT : parches -> aplanar -> embedding lineal aleatorio -> posiciones sinusoidales
//         -> token CLS -> auto-atencion multi-cabeza (+ residual, norma L2)
//   Seg : k-means sobre los tokens contextualizados (+ coordenadas espaciales opcionales)
//         -> asignacion suave -> sobremuestreo bilineal -> argmax por pixel -> filtro de mediana
//
// Uso:
//   Desde el menu: pide la ruta de la imagen, el tamano de parche y k.
//   Desde la linea de comandos (ver main.cpp):
//     Project2.exe vit imagen.jpg [patch] [k] [opciones]
//     Opciones: --patch N  --k N  --heads N  --dim N  --size N  --temp F
//               --spatial F  --seed N  --out DIR  --show
//
// Genera 6 imagenes out_*.png en el directorio de salida (por defecto ".").

#include "laboratorios.h"


#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/filesystem.hpp>   // cv::utils::fs::createDirectories (crear carpeta de salida)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cv;
using namespace std;

// Lo interno va en un namespace anonimo para que sus nombres no choquen con
// los de otros archivos al compilarse juntos en el mismo ejecutable.
namespace {

// ------------------------------------------------------------ configuracion
struct Config {
    string image;
    string outDir = ".";
    int    size = 224;    // tamano de la imagen de entrada (cuadrada)
    int    patch = 16;     // lado del parche P
    int    k = 4;      // numero de segmentos
    int    heads = 4;      // cabezas de atencion
    int    dim = 64;     // dimension del embedding D
    float  temp = 0.05f;  // temperatura del softmax (sobre la similitud coseno)
    float  peScale = 0.3f;   // peso de la codificacion posicional
    float  spatial = 0.15f;  // peso de las coordenadas (x,y) agregadas antes de k-means
    unsigned seed = 42;   // semilla de las proyecciones aleatorias (resultados reproducibles)
    bool   show = false;  // mostrar ventanas al terminar
};

// Lee los argumentos de linea de comandos. Devuelve false si falta la imagen.
static bool parseArgs(int argc, char** argv, Config& c) {
    vector<string> pos;
    for (int i = 1; i < argc; ++i) {
        string a = argv[i];
        auto next = [&]() -> string {
            if (i + 1 >= argc) throw runtime_error("missing value for " + a);
            return argv[++i];
            };
        if (a == "--show")    c.show = true;
        else if (a == "--patch")   c.patch = stoi(next());
        else if (a == "--k")       c.k = stoi(next());
        else if (a == "--heads")   c.heads = stoi(next());
        else if (a == "--dim")     c.dim = stoi(next());
        else if (a == "--size")    c.size = stoi(next());
        else if (a == "--temp")    c.temp = stof(next());
        else if (a == "--spatial") c.spatial = stof(next());
        else if (a == "--seed")    c.seed = (unsigned)stoul(next());
        else if (a == "--out")     c.outDir = next();
        else if (a.rfind("--", 0) == 0) throw runtime_error("unknown option " + a);
        else pos.push_back(a);
    }
    if (!pos.empty())   c.image = pos[0];
    if (pos.size() > 1) c.patch = stoi(pos[1]);
    if (pos.size() > 2) c.k = stoi(pos[2]);
    return !c.image.empty();
}

// Pide los parametros por consola (Enter = valor por defecto).
static void askInteractive(Config& c) {
    auto ask = [](const string& msg) {
        cout << msg;
        string s; getline(cin, s);
        return s;
        };
    string p = ask("Image path: ");
    // al arrastrar un archivo a la consola de Windows la ruta queda entre comillas
    auto bad = [](char ch) { return ch == '"' || ch == ' ' || ch == '\r' || ch == '\t'; };
    while (!p.empty() && bad(p.front())) p.erase(p.begin());
    while (!p.empty() && bad(p.back()))  p.pop_back();
    c.image = p;
    string s = ask("Patch size [16]: ");  if (!s.empty()) c.patch = stoi(s);
    s = ask("Segments k [4]: ");   if (!s.empty()) c.k = stoi(s);
    c.show = true;
}

// ------------------------------------------------------- utilidades varias
// Escribe un texto con contorno negro en la esquina superior izquierda.
static Mat label(Mat m, const string& t) {
    putText(m, t, Point(6, 18), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 0), 3, LINE_AA);
    putText(m, t, Point(6, 18), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(255, 255, 255), 1, LINE_AA);
    return m;
}

// Une varias imagenes del mismo tamano en una cuadricula de 'cols' columnas.
static Mat montage(const vector<Mat>& tiles, int cols) {
    int rows = (int)((tiles.size() + cols - 1) / cols);
    Size ts = tiles[0].size();
    Mat out = Mat::zeros(ts.height * rows, ts.width * cols, tiles[0].type());
    for (size_t i = 0; i < tiles.size(); ++i)
        tiles[i].copyTo(out(Rect(int(i % cols) * ts.width, int(i / cols) * ts.height,
            ts.width, ts.height)));
    return out;
}

// Normaliza cada fila a norma L2 = 1 (vectores unitarios).
static void l2NormalizeRows(Mat& m) {
    for (int r = 0; r < m.rows; ++r) {
        double n = norm(m.row(r));
        if (n > 1e-9) m.row(r) /= n;
    }
}

// Softmax por filas (se resta el maximo para estabilidad numerica).
static void softmaxRows(Mat& m) {
    for (int r = 0; r < m.rows; ++r) {
        Mat row = m.row(r);
        double mx; minMaxLoc(row, nullptr, &mx);
        Mat e; exp(row - mx, e);
        e /= sum(e)[0];
        e.copyTo(row);
    }
}

// Codificacion posicional sinusoidal del Transformer original:
//   PE(pos, 2i) = sin(pos / 10000^(2i/D)),  PE(pos, 2i+1) = cos(...)
static Mat positionalEncoding(int N, int D) {
    Mat pe(N, D, CV_32F);
    for (int pos = 0; pos < N; ++pos)
        for (int i = 0; i < D; ++i) {
            double w = pos / pow(10000.0, 2.0 * (i / 2) / D);
            pe.at<float>(pos, i) = (i % 2 == 0) ? (float)sin(w) : (float)cos(w);
        }
    return pe;
}

// ------------------------------------------------------------------- CNN
// Max-pool 2x2 con paso 2: dilatar (maximo en ventana 2x2) y quedarse con 1 de cada 2 pixeles
static Mat maxPool2x2(const Mat& src) {
    Mat dil;
    dilate(src, dil, Mat::ones(2, 2, CV_8U), Point(0, 0));
    Mat dst(src.rows / 2, src.cols / 2, CV_32F);
    for (int y = 0; y < dst.rows; ++y)
        for (int x = 0; x < dst.cols; ++x)
            dst.at<float>(y, x) = dil.at<float>(2 * y, 2 * x);
    return dst;
}

// Aplica un banco de filtros fijos (lo que una CNN aprenderia en su primera capa),
// luego ReLU y max-pool, y devuelve un mosaico con los 8 mapas de caracteristicas.
static Mat cnnFeatureMaps(const Mat& bgr, int tile) {
    Mat gray, g32;
    cvtColor(bgr, gray, COLOR_BGR2GRAY);
    gray.convertTo(g32, CV_32F, 1.0 / 255.0);

    // Nucleos: Sobel X/Y (bordes), Laplaciano (segunda derivada), Gaussiano (suavizado)
    const float sx[9] = { -1, 0, 1, -2, 0, 2, -1, 0, 1 };
    const float sy[9] = { -1, -2, -1, 0, 0, 0, 1, 2, 1 };
    const float lp[9] = { 0, 1, 0, 1, -4, 1, 0, 1, 0 };
    Mat gk = getGaussianKernel(5, 1.2, CV_32F);

    vector<pair<string, Mat>> kernels = {
        {"Sobel X",    Mat(3, 3, CV_32F, (void*)sx).clone()},
        {"Sobel Y",    Mat(3, 3, CV_32F, (void*)sy).clone()},
        {"Laplacian",  Mat(3, 3, CV_32F, (void*)lp).clone()},
        {"Gauss 5x5",  Mat(gk * gk.t())},
    };
    // Filtros de Gabor en 4 orientaciones (texturas / bordes orientados)
    for (int deg : {0, 45, 90, 135})
        kernels.emplace_back("Gabor " + to_string(deg),
            getGaborKernel(Size(9, 9), 2.0, deg * CV_PI / 180.0,
                6.0, 0.5, 0, CV_32F));

    vector<Mat> tiles;
    for (const auto& kv : kernels) {
        const string& name = kv.first;
        Mat conv, relu;
        filter2D(g32, conv, CV_32F, kv.second, Point(-1, -1), 0, BORDER_REFLECT);  // convolucion
        max(conv, 0.0, relu);                       // ReLU: max(0, x)
        Mat pooled = maxPool2x2(relu);
        normalize(pooled, pooled, 0, 255, NORM_MINMAX);
        Mat u8, bgr3;
        pooled.convertTo(u8, CV_8U);
        resize(u8, u8, Size(tile, tile), 0, 0, INTER_NEAREST);
        cvtColor(u8, bgr3, COLOR_GRAY2BGR);
        tiles.push_back(label(bgr3, name));
    }
    return montage(tiles, 4);
}

// ------------------------------------------------------------------- ViT
// Divide la imagen en parches PxP y aplana cada uno en una fila (un token por parche).
static Mat flattenPatches(const Mat& img, int P) {
    int g = img.rows / P, N = g * g;
    Mat f; img.convertTo(f, CV_32FC3, 1.0 / 255.0);
    Mat tokens(N, P * P * 3, CV_32F);
    for (int i = 0; i < g; ++i)
        for (int j = 0; j < g; ++j) {
            Mat patch = f(Rect(j * P, i * P, P, P)).clone();
            patch.reshape(1, 1).copyTo(tokens.row(i * g + j));
        }
    return tokens;
}

// Mapa de calor de la atencion CLS->parche (fila 0 de la matriz de atencion) sobre la imagen
static Mat attentionOverlay(const Mat& img, const Mat& clsRow, int g) {
    Mat a(g, g, CV_32F);
    for (int i = 0; i < g * g; ++i) a.at<float>(i / g, i % g) = clsRow.at<float>(0, i + 1);
    normalize(a, a, 0, 255, NORM_MINMAX);
    Mat a8, big, heat, out;
    a.convertTo(a8, CV_8U);
    resize(a8, big, img.size(), 0, 0, INTER_CUBIC);
    applyColorMap(big, heat, COLORMAP_JET);
    addWeighted(img, 0.5, heat, 0.5, 0, out);
    return out;
}

// ----------------------------------------------------------- segmentation
// Colores (BGR) para pintar cada segmento
static const vector<Scalar> PALETTE = {
    {  75,  25, 230}, { 75, 180,  60}, {200, 130,   0}, { 25, 225, 255},
    { 49, 130, 245}, {180,  30, 145}, {240, 240,  70}, {230,  50, 240},
    { 60, 245, 210}, {190, 190, 250}, {128, 128,   0}, {  0,   0, 128} };

struct SegResult {
    Mat labels;      // IMG x IMG, CV_8U, indice de clase (0 = segmento mas grande)
    Mat color;       // IMG x IMG, CV_8UC3, mascara en color
    vector<double> share;  // fraccion de pixeles de cada clase
};

// Agrupa los tokens con k-means y convierte el resultado (una etiqueta por parche)
// en una mascara a resolucion completa.
static SegResult segmentTokens(const Mat& feats, int g, Size outSize, int K) {
    const int N = feats.rows;
    Mat km, centers;
    kmeans(feats, K, km, TermCriteria(TermCriteria::EPS + TermCriteria::COUNT, 100, 1e-4),
        5, KMEANS_PP_CENTERS, centers);

    // ordena los clusters por tamano para que los colores sean estables entre ejecuciones
    vector<int> count(K, 0);
    for (int i = 0; i < N; ++i) count[km.at<int>(i)]++;
    vector<int> order(K);
    iota(order.begin(), order.end(), 0);
    sort(order.begin(), order.end(), [&](int a, int b) { return count[a] > count[b]; });
    vector<int> rank(K);
    for (int r = 0; r < K; ++r) rank[order[r]] = r;

    // asignacion suave: softmax(-distancia al cuadrado / tau) por token
    Mat d(N, K, CV_32F);
    for (int i = 0; i < N; ++i)
        for (int c = 0; c < K; ++c)
            d.at<float>(i, rank[c]) = (float)norm(feats.row(i), centers.row(c), NORM_L2SQR);
    double tau = 0.5 * mean(d)[0] + 1e-9;
    Mat p; exp(-d / tau, p);
    for (int i = 0; i < N; ++i) p.row(i) /= sum(p.row(i))[0];

    // sobremuestrea bilinealmente cada mapa de probabilidad y toma el argmax por pixel
    vector<Mat> up(K);
    for (int c = 0; c < K; ++c) {
        Mat m(g, g, CV_32F);
        for (int i = 0; i < N; ++i) m.at<float>(i / g, i % g) = p.at<float>(i, c);
        resize(m, up[c], outSize, 0, 0, INTER_LINEAR);
    }
    SegResult r;
    r.labels.create(outSize, CV_8U);
    for (int y = 0; y < outSize.height; ++y)
        for (int x = 0; x < outSize.width; ++x) {
            int best = 0; float bv = up[0].at<float>(y, x);
            for (int c = 1; c < K; ++c) {
                float v = up[c].at<float>(y, x);
                if (v > bv) { bv = v; best = c; }
            }
            r.labels.at<uchar>(y, x) = (uchar)best;
        }
    medianBlur(r.labels, r.labels, 5);   // elimina pixeles aislados en los bordes entre clases

    // pinta la mascara y cuenta pixeles por clase
    r.color.create(outSize, CV_8UC3);
    r.share.assign(K, 0.0);
    for (int y = 0; y < outSize.height; ++y)
        for (int x = 0; x < outSize.width; ++x) {
            int c = r.labels.at<uchar>(y, x);
            const Scalar& s = PALETTE[c % PALETTE.size()];
            r.color.at<Vec3b>(y, x) = Vec3b((uchar)s[0], (uchar)s[1], (uchar)s[2]);
            r.share[c] += 1.0;
        }
    for (double& v : r.share) v /= (double)outSize.area();
    return r;
}

// -------------------------------------------------------- flujo principal
// Ejecuta todo el flujo con la configuracion dada. Lanza excepciones si hay error.
static int run(Config& cfg) {
    auto t0 = chrono::steady_clock::now();

    if (cfg.patch <= 0 || cfg.size % cfg.patch != 0)
        throw runtime_error("patch size must divide " + to_string(cfg.size));
    if (cfg.heads <= 0 || cfg.dim % cfg.heads != 0)
        throw runtime_error("dim (" + to_string(cfg.dim) + ") must be divisible by heads");
    if (cfg.k < 1) throw runtime_error("k must be >= 1");

    // validaciones de arriba: el parche debe dividir la imagen y D debe repartirse entre cabezas
    Mat src = imread(cfg.image);
    if (src.empty()) throw runtime_error("could not read image: " + cfg.image);
    Mat img; resize(src, img, Size(cfg.size, cfg.size), 0, 0, INTER_AREA);

    const int P = cfg.patch, D = cfg.dim, H = cfg.heads, dh = D / H;
    const int g = cfg.size / P, N = g * g;
    const int K = min(cfg.k, N);
    cout << "Image " << cfg.size << "x" << cfg.size << ", patch " << P << "x" << P
        << " -> " << N << " tokens (+CLS), D=" << D << ", heads=" << H << ", k=" << K << "\n";

    // generador de matrices aleatorias normales (pesos "no entrenados")
    RNG rng(cfg.seed);
    auto randMat = [&](int r, int c, double sd) {
        Mat m(r, c, CV_32F);
        rng.fill(m, RNG::NORMAL, 0.0, sd);
        return m;
        };

    // 1) parches aplanados y centrados en la media (resalta diferencias entre parches)
    Mat tokens = flattenPatches(img, P);
    Mat mu; cv::reduce(tokens, mu, 0, REDUCE_AVG);
    Mat centered = tokens - repeat(mu, N, 1);

    // 2) embedding lineal con una proyeccion aleatoria fija
    Mat X = centered * randMat(tokens.cols, D, 1.0 / sqrt((double)tokens.cols));
    l2NormalizeRows(X);

    // 3) codificacion posicional sinusoidal
    X += cfg.peScale * positionalEncoding(N, D) / sqrt((float)D);

    // 4) token CLS = promedio de los parches (en un ViT real es un parametro aprendido)
    Mat cls; cv::reduce(X, cls, 0, REDUCE_AVG);
    Mat Xc; vconcat(cls, X, Xc);
    l2NormalizeRows(Xc);

    // 5) auto-atencion multi-cabeza. Q y K comparten una proyeccion por cabeza para que
    //    la atencion refleje similitud aun sin entrenamiento; V tiene su propia proyeccion.
    //    Atencion = softmax(Q * K^T / temp) * V
    vector<Mat> headOut, headViews;
    Mat clsAttn = Mat::zeros(1, N + 1, CV_32F);
    for (int h = 0; h < H; ++h) {
        Mat Wqk = randMat(D, dh, 1.0 / sqrt((double)dh));
        Mat Wv = randMat(D, dh, 1.0 / sqrt((double)dh));
        Mat Q = Xc * Wqk;
        l2NormalizeRows(Q);
        Mat S = (Q * Q.t()) / cfg.temp;
        softmaxRows(S);
        headOut.push_back(S * (Xc * Wv));
        clsAttn += S.row(0);
        headViews.push_back(label(attentionOverlay(img, S.row(0), g), "Head " + to_string(h + 1)));
    }
    clsAttn /= (float)H;
    Mat concat; hconcat(headOut, concat);        // (N+1) x D, concatenacion de las cabezas
    Mat Y = Xc + concat;                         // conexion residual
    l2NormalizeRows(Y);

    // 6) caracteristicas para segmentar: tokens contextualizados (+ coordenadas ponderadas)
    Mat feats = Y.rowRange(1, N + 1).clone();
    if (cfg.spatial > 0.f) {
        Mat xy(N, 2, CV_32F);
        for (int i = 0; i < N; ++i) {
            xy.at<float>(i, 0) = cfg.spatial * (i % g) / (float)max(1, g - 1);
            xy.at<float>(i, 1) = cfg.spatial * (i / g) / (float)max(1, g - 1);
        }
        hconcat(feats, xy, feats);
    }
    SegResult seg = segmentTokens(feats, g, img.size(), K);
    Mat segOverlay; addWeighted(img, 0.5, seg.color, 0.5, 0, segOverlay);

    // 7) mapas de caracteristicas de la CNN
    Mat cnn = cnnFeatureMaps(img, cfg.size / 2 > 112 ? cfg.size / 2 : cfg.size);

    // cuadricula de parches dibujada sobre la imagen
    Mat grid = img.clone();
    for (int i = 1; i < g; ++i) {
        line(grid, Point(i * P, 0), Point(i * P, cfg.size), Scalar(0, 255, 0), 1);
        line(grid, Point(0, i * P), Point(cfg.size, i * P), Scalar(0, 255, 0), 1);
    }

    // salidas: paneles y archivos out_*.png
    Mat attnMean = label(attentionOverlay(img, clsAttn, g), "CLS attention (mean)");
    Mat panel = montage({ label(img.clone(), "Original"),
                         label(grid, "Patches " + to_string(P) + "x" + to_string(P)),
                         attnMean,
                         label(segOverlay, "Segmentation k=" + to_string(K)) }, 2);
    Mat heads = montage(headViews, min(H, 4));

    if (cfg.outDir != ".") cv::utils::fs::createDirectories(cfg.outDir);
    auto out = [&](const string& f) -> string { return cfg.outDir + "/" + f; };
    imwrite(out("out_panel_vit.png"), panel);
    imwrite(out("out_segmentation.png"), segOverlay);
    imwrite(out("out_mask.png"), seg.color);
    imwrite(out("out_attention.png"), attnMean);
    imwrite(out("out_attention_heads.png"), heads);
    imwrite(out("out_cnn_features.png"), cnn);

    cout << fixed << setprecision(1) << "Segment share:";
    for (int c = 0; c < K; ++c) cout << "  #" << c << "=" << 100.0 * seg.share[c] << "%";
    double ms = chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();
    cout << "\nSaved 6 images to '" << cfg.outDir << "' in " << setprecision(0) << ms << " ms\n";

    if (cfg.show) {
        imshow("ViT: original / patches / attention / segmentation", panel);
        imshow("ViT: attention per head", heads);
        imshow("CNN: conv + ReLU + pooling", cnn);
        waitKey(0);
    }
    return 0;
}

} // namespace

// ------------------------------------------------------------------------
// Version interactiva (desde el menu).
// Pide los parametros por consola y muestra las ventanas al terminar.
// ------------------------------------------------------------------------
int labVitSegmenter() {
    try {
        Config cfg;
        askInteractive(cfg);
        return run(cfg);
    }
    catch (const exception& e) {   // tambien atrapa cv::Exception y std::invalid_argument
        cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}

// ------------------------------------------------------------------------
// Version por linea de comandos.
// Sin argumentos se comporta igual que labVitSegmenter().
// ------------------------------------------------------------------------
int labVitSegmenterArgs(int argc, char** argv) {
    try {
        Config cfg;
        if (argc < 2) askInteractive(cfg);
        else if (!parseArgs(argc, argv, cfg)) {
            cerr << "Usage: " << argv[0] << " image [patch] [k] [--heads N --spatial F --out DIR --show ...]\n";
            return 1;
        }
        return run(cfg);
    }
    catch (const exception& e) {   // tambien atrapa cv::Exception y std::invalid_argument
        cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}