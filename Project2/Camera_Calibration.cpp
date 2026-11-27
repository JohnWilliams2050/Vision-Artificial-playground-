// Calibracion de camara
// ---------------------------------------------------------------------------
// 1) Busca las esquinas de un tablero de ajedrez en todas las imagenes .jpg de
//    la carpeta ./images (relativa al directorio de trabajo; en Visual Studio
//    es la carpeta del proyecto, donde esta este archivo).
// 2) Con esas correspondencias 3D (tablero) <-> 2D (imagen) calcula la matriz
//    intrinseca de la camara y los coeficientes de distorsion
//    (cv::calibrateCamera) y los guarda en calibration.yaml.
// 3) Abre la webcam (indice 0) y muestra en vivo la imagen original y la
//    imagen corregida (sin distorsion) usando la calibracion recien calculada.
//
// Teclas: cualquier tecla = siguiente imagen de calibracion,
//         ESC = salir del video en vivo, s = guardar par raw/undistorted.

#include "laboratorios.h"

#include <opencv2/core/version.hpp>

// Siempre necesarios: lectura/escritura de imagenes, conversion de color y ventanas
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>

// En OpenCV 5 el modulo calib3d se dividio en calib, objdetect y 3d
#if CV_VERSION_MAJOR >= 5
#include <opencv2/calib.hpp>
#include <opencv2/objdetect.hpp>
#include <opencv2/geometry/3d.hpp>
#else
#include <opencv2/calib3d.hpp>
#endif

#include <stdio.h>
#include <iostream>
#include <vector>
#include <string>

// Lo interno va en un namespace anonimo para que sus nombres no choquen con
// los de otros archivos al compilarse juntos en el mismo ejecutable.
namespace {

// Dimensiones del tablero (esquinas internas, no cuadros)
int CHECKERBOARD[2]{ 5, 8 };

// ---------------------------------------------------------------------------
// Ejecuta la calibracion con el tablero sobre cada .jpg de ./images
// Si tiene exito llena cameraMatrix / distCoeffs / imageSize.
// Devuelve true si se pudo calibrar y false en caso contrario.
// ---------------------------------------------------------------------------
bool runCalibration(cv::Mat& cameraMatrix, cv::Mat& distCoeffs, cv::Size& imageSize)
{
    // Puntos 3D (coordenadas del tablero) para cada imagen
    std::vector<std::vector<cv::Point3f>> objpoints;
    // Puntos 2D (pixeles detectados) para cada imagen
    std::vector<std::vector<cv::Point2f>> imgpoints;

    // Coordenadas del mundo de los puntos 3D: el tablero esta en el plano Z = 0
    // y cada cuadro mide 1 unidad
    std::vector<cv::Point3f> objp;
    for (int i{ 0 }; i < CHECKERBOARD[1]; i++)
    {
        for (int j{ 0 }; j < CHECKERBOARD[0]; j++)
            objp.push_back(cv::Point3f((float)j, (float)i, 0.0f));
    }

    // Lista de imagenes de calibracion
    std::vector<cv::String> images;
    std::string path = "./images/*.jpg";
    cv::glob(path, images);

    if (images.empty())
    {
        std::cerr << "No images found at " << path
            << " -- check that the 'images' folder sits next to the "
            << "executable and that the files are .jpg." << std::endl;
        return false;
    }

    cv::Mat frame, gray;
    std::vector<cv::Point2f> corner_pts;
    bool success;

    std::cout << "Scanning " << images.size() << " image(s) for checkerboard "
        << "corners. Click the image window and press any key to "
        << "advance through each one..." << std::endl;

    for (size_t i{ 0 }; i < images.size(); i++)
    {
        frame = cv::imread(images[i]);
        if (frame.empty())
        {
            std::cerr << "Could not read image: " << images[i] << std::endl;
            continue;
        }

        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);

        // Busca las esquinas internas del tablero
        success = cv::findChessboardCorners(
            gray,
            cv::Size(CHECKERBOARD[0], CHECKERBOARD[1]),
            corner_pts,
            cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_FAST_CHECK | cv::CALIB_CB_NORMALIZE_IMAGE);

        if (success)
        {
            // Refina las esquinas a precision sub-pixel y las dibuja
            cv::TermCriteria criteria(cv::TermCriteria::EPS | cv::TermCriteria::MAX_ITER, 30, 0.001);
            cv::cornerSubPix(gray, corner_pts, cv::Size(11, 11), cv::Size(-1, -1), criteria);
            cv::drawChessboardCorners(frame, cv::Size(CHECKERBOARD[0], CHECKERBOARD[1]), corner_pts, success);

            objpoints.push_back(objp);
            imgpoints.push_back(corner_pts);
        }

        // Muestra cada imagen (con las esquinas si se detectaron) y espera una tecla
        cv::imshow("Calibration Images", frame);
        cv::waitKey(0);
    }

    cv::destroyWindow("Calibration Images");

    if (objpoints.empty())
    {
        std::cerr << "No checkerboard was successfully detected in any image -- "
            << "calibration cannot proceed." << std::endl;
        return false;
    }

    imageSize = gray.size();

    // Calibracion: matriz intrinseca, distorsion y pose (rvecs/tvecs) de cada vista.
    // rms = error de reproyeccion en pixeles (menor es mejor, < 1 es bueno).
    std::vector<cv::Mat> rvecs, tvecs;
    double rms = cv::calibrateCamera(objpoints, imgpoints, imageSize, cameraMatrix, distCoeffs, rvecs, tvecs);

    std::cout << "\n--- Calibration complete ---" << std::endl;
    std::cout << "Images used successfully : " << objpoints.size() << " / " << images.size() << std::endl;
    std::cout << "RMS re-projection error  : " << rms << std::endl;
    std::cout << "cameraMatrix : " << cameraMatrix << std::endl;
    std::cout << "distCoeffs   : " << distCoeffs << std::endl;

    // Guarda en YAML para consultarlo o reutilizarlo sin recalibrar
    cv::FileStorage fs("calibration.yaml", cv::FileStorage::WRITE);
    if (fs.isOpened())
    {
        fs << "image_width" << imageSize.width;
        fs << "image_height" << imageSize.height;
        fs << "rms_reprojection_error" << rms;
        fs << "camera_matrix" << cameraMatrix;
        fs << "distortion_coefficients" << distCoeffs;
        fs << "rotation_vectors" << rvecs;
        fs << "translation_vectors" << tvecs;
        fs.release();
        std::cout << "Calibration data written to calibration.yaml" << std::endl;
    }
    else
    {
        std::cerr << "Warning: could not write calibration.yaml" << std::endl;
    }

    return true;
}

// ---------------------------------------------------------------------------
// Abre la webcam por defecto y muestra el video original y el corregido
// usando la calibracion recien calculada.
// ---------------------------------------------------------------------------
void runLiveUndistort(const cv::Mat& cameraMatrix, const cv::Mat& distCoeffs, const cv::Size& calibSize)
{
    cv::VideoCapture cap(0);
    if (!cap.isOpened())
    {
        std::cerr << "Could not open camera at index 0." << std::endl;
        return;
    }

    cv::Mat frame;
    cap >> frame;
    if (frame.empty())
    {
        std::cerr << "Camera opened but returned an empty frame." << std::endl;
        return;
    }

    // La calibracion solo es valida para la resolucion con la que se hizo
    cv::Size liveSize = frame.size();
    if (calibSize.width > 0 && calibSize.height > 0 && liveSize != calibSize)
    {
        std::cerr << "Warning: calibration was done at " << calibSize
            << " but the camera is streaming at " << liveSize
            << ". Undistortion will be geometrically wrong unless the "
            << "resolutions match." << std::endl;
    }

    // Nueva matriz de camara: alpha = 1 conserva todos los pixeles originales
    // (aparecen bordes negros donde no hay informacion)
    cv::Mat newCameraMatrix = cv::getOptimalNewCameraMatrix(
        cameraMatrix, distCoeffs, liveSize, /*alpha=*/1.0, liveSize);

    // Precalcula los mapas de correccion una sola vez; luego cada frame se
    // corrige rapido con cv::remap
    cv::Mat map1, map2;
    cv::initUndistortRectifyMap(
        cameraMatrix, distCoeffs, cv::Mat(), newCameraMatrix,
        liveSize, CV_16SC2, map1, map2);

    std::cout << "\nLive undistortion running. Press ESC to quit, 's' to save "
        << "a snapshot pair (raw + undistorted)." << std::endl;

    cv::Mat undistorted;
    int snapshotCount = 0;

    while (true)
    {
        cap >> frame;
        if (frame.empty())
        {
            std::cerr << "Empty frame received from camera, stopping." << std::endl;
            break;
        }

        cv::remap(frame, undistorted, map1, map2, cv::INTER_LINEAR);

        cv::imshow("Raw", frame);
        cv::imshow("Undistorted", undistorted);

        int key = cv::waitKey(1);
        if (key == 27) // ESC
        {
            break;
        }
        else if (key == 's' || key == 'S')
        {
            std::string rawName = "raw_" + std::to_string(snapshotCount) + ".jpg";
            std::string undistName = "undistorted_" + std::to_string(snapshotCount) + ".jpg";
            cv::imwrite(rawName, frame);
            cv::imwrite(undistName, undistorted);
            std::cout << "Saved " << rawName << " and " << undistName << std::endl;
            snapshotCount++;
        }
    }

    cap.release();
    cv::destroyAllWindows();
}

} // namespace

// ---------------------------------------------------------------------------
// Calibra con las imagenes de ./images y luego muestra la correccion en vivo.
// ---------------------------------------------------------------------------
int labCalibracionCamara()
{
    cv::Mat cameraMatrix, distCoeffs;
    cv::Size imageSize;

    if (!runCalibration(cameraMatrix, distCoeffs, imageSize))
    {
        return -1;
    }

    runLiveUndistort(cameraMatrix, distCoeffs, imageSize);

    return 0;
}