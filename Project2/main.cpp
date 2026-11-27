// main.cpp - Menu de programas de Vision Artificial
// ---------------------------------------------------------------------------
// Muestra un menu numerado en la terminal. El usuario elige una opcion,
// esta se ejecuta y, al cerrarla, se vuelve al menu. Con 0 se sale.
//
// Cada opcion es una funcion  int labXxx()  declarada en laboratorios.h.
// Para agregar una opcion nueva basta con agregar una linea a la tabla
// LABORATORIOS de abajo (ver instrucciones completas en laboratorios.h).
//
// Uso por linea de comandos (opcional):
//   Project2.exe              -> abre el menu
//   Project2.exe 2            -> ejecuta directamente la opcion 2 del menu
//   Project2.exe vit img.jpg [patch] [k] [opciones]
//                             -> uso original del segmentador ViT con argumentos
// ---------------------------------------------------------------------------

#include "laboratorios.h"

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>

#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {

// Una opcion del menu: nombre corto, descripcion y funcion a ejecutar.
struct Laboratorio {
    std::string nombre;
    std::string descripcion;
    int (*ejecutar)();
};

// ---------------------------------------------------------------------------
// TABLA DE OPCIONES DEL MENU
// El orden de esta lista es el orden (y el numero) que aparece en el menu.
// Para agregar una opcion nueva, agregue una linea aqui.
// (Sin tildes: la consola de Windows no siempre las muestra bien.)
// ---------------------------------------------------------------------------
const std::vector<Laboratorio> LABORATORIOS = {
    { "Modelos de camara y calibracion",
      "Tablero de ajedrez en ./images -> calibration.yaml -> correccion en vivo (webcam)",
      labCalibracionCamara },
    { "Filtros: filtro de mediana",
      "Webcam en vivo; barra para el tamano del kernel y ruido de sal y pimienta",
      labFiltroMediana },
    { "Filtros: transformada de Fourier",
      "Webcam en vivo y su espectro de magnitud (dominio de la frecuencia)",
      labTransformadaFourier },
    { "Histogramas",
      "Imagen en escala de grises y su histograma de intensidades",
      labHistograma },
    { "Umbralizacion y binarizacion",
      "Letra escaneada: barra de umbral (u Otsu) e identificacion de la letra",
      labBinarizacion },
    { "Morfologia matematica: erosion y dilatacion",
      "Erosion, dilatacion, apertura y cierre (imagen o webcam)",
      labMorfologiaBasica },
    { "Segmentacion ViT + CNN",
      "Parches, auto-atencion y k-means sin entrenamiento; mapas de una CNN",
      labVitSegmenter },
    { "Caracterizacion (ORB)",
      "Puntos clave y descriptores binarios ORB; prueba con una copia rotada y escalada",
      labCaracterizacion },
};

// Imprime el menu principal.
void mostrarMenu() {
    std::cout << "\n==============================================\n"
              << "   Laboratorios de Vision Artificial\n"
              << "==============================================\n";
    for (size_t i = 0; i < LABORATORIOS.size(); ++i) {
        std::cout << "  " << (i + 1) << ") " << LABORATORIOS[i].nombre << "\n"
                  << "     " << LABORATORIOS[i].descripcion << "\n";
    }
    std::cout << "  0) Salir\n"
              << "----------------------------------------------\n"
              << "Seleccione una opcion: ";
}

// Convierte el texto a numero. Devuelve -1 si no es un numero valido.
int leerNumero(const std::string& texto) {
    try {
        size_t usados = 0;
        int n = std::stoi(texto, &usados);
        // solo se aceptan espacios despues del numero
        if (texto.find_first_not_of(" \t\r", usados) != std::string::npos) return -1;
        return n;
    }
    catch (const std::exception&) {
        return -1;
    }
}

// Ejecuta la opcion de la posicion 'indice' (empezando en 0).
// Atrapa cualquier excepcion para que un error en una opcion no cierre
// todo el programa, y cierra las ventanas de OpenCV que hayan quedado abiertas.
int ejecutarLaboratorio(size_t indice) {
    const Laboratorio& lab = LABORATORIOS[indice];
    std::cout << "\n>>> Ejecutando: " << lab.nombre << "\n\n";

    int codigo = 0;
    try {
        codigo = lab.ejecutar();
    }
    catch (const std::exception& e) {   // incluye cv::Exception
        std::cerr << "\nError en el laboratorio: " << e.what() << "\n";
        codigo = 1;
    }

    // Algunas opciones terminan sin cerrar sus ventanas; se cierran aqui.
    // waitKey(1) le da a HighGUI la oportunidad de procesar el cierre.
    cv::destroyAllWindows();
    cv::waitKey(1);

    std::cout << "\n<<< Fin de \"" << lab.nombre << "\" (codigo " << codigo << ")\n";
    return codigo;
}

} // namespace

int main(int argc, char** argv) {
    // ---- Modo linea de comandos ----
    if (argc >= 2) {
        std::string primero = argv[1];

        // Uso original del segmentador ViT: se le pasan los argumentos restantes.
        // argv + 1 hace que "vit" ocupe el lugar del nombre del programa.
        if (primero == "vit") return labVitSegmenterArgs(argc - 1, argv + 1);

        // Numero de opcion: se ejecuta directamente, sin menu.
        int n = leerNumero(primero);
        if (n >= 1 && n <= (int)LABORATORIOS.size()) return ejecutarLaboratorio(n - 1);

        std::cerr << "Argumento no reconocido: " << primero << "\n"
                  << "Uso: " << argv[0] << " [numero de laboratorio | vit imagen.jpg ...]\n";
        return 1;
    }

    // ---- Modo menu ----
    while (true) {
        mostrarMenu();

        // Se lee la linea completa con getline (y no con cin >>) para no dejar
        // un salto de linea pendiente: las opciones leen con getline y lo
        // tomarian como una respuesta vacia.
        std::string linea;
        if (!std::getline(std::cin, linea)) break;   // fin de la entrada (Ctrl+Z / Ctrl+D)

        int opcion = leerNumero(linea);
        if (opcion == 0) break;
        if (opcion < 1 || opcion > (int)LABORATORIOS.size()) {
            std::cout << "Opcion no valida. Escriba un numero del 0 al "
                      << LABORATORIOS.size() << ".\n";
            continue;
        }

        ejecutarLaboratorio(opcion - 1);
    }

    std::cout << "Hasta luego.\n";
    return 0;
}
