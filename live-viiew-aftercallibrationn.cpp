#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>

#include <iostream>

int main()
{
    // ---- Load the calibration produced by the calibration program ----
    cv::FileStorage fs("calibration.yaml", cv::FileStorage::READ);
    if (!fs.isOpened())
    {
        std::cerr << "Could not open calibration.yaml. Make sure it is in the "
            << "same working directory as this executable (usually "
            << "x64\\Debug next to the .exe)." << std::endl;
        return -1;
    }

    cv::Mat cameraMatrix, distCoeffs;
    int imgWidth = 0, imgHeight = 0;

    fs["camera_matrix"] >> cameraMatrix;
    fs["distortion_coefficients"] >> distCoeffs;
    fs["image_width"] >> imgWidth;
    fs["image_height"] >> imgHeight;
    fs.release();

    if (cameraMatrix.empty() || distCoeffs.empty())
    {
        std::cerr << "calibration.yaml did not contain a valid camera_matrix "
            << "or distortion_coefficients entry." << std::endl;
        return -1;
    }

    std::cout << "Loaded calibration:" << std::endl;
    std::cout << "camera_matrix : " << cameraMatrix << std::endl;
    std::cout << "distCoeffs : " << distCoeffs << std::endl;

    // ---- Open the camera ----
    // Index 0 is usually the default/built-in webcam. Try 1, 2, ... if you
    // have multiple cameras and the wrong one opens.
    cv::VideoCapture cap(0);
    if (!cap.isOpened())
    {
        std::cerr << "Could not open camera at index 0." << std::endl;
        return -1;
    }

    cv::Mat frame;
    cap >> frame; // grab one frame to know the live resolution
    if (frame.empty())
    {
        std::cerr << "Camera opened but returned an empty frame." << std::endl;
        return -1;
    }

    cv::Size liveSize = frame.size();
    cv::Size calibSize(imgWidth, imgHeight);

    if (imgWidth > 0 && imgHeight > 0 && liveSize != calibSize)
    {
        std::cerr << "Warning: calibration was done at " << calibSize
            << " but the camera is streaming at " << liveSize
            << ". Undistortion will be geometrically wrong unless you "
            << "set the camera to the calibration resolution." << std::endl;
    }

    // ---- Precompute the undistortion maps once (fast for live video) ----
    cv::Mat newCameraMatrix = cv::getOptimalNewCameraMatrix(
        cameraMatrix, distCoeffs, liveSize, /*alpha=*/1.0, liveSize);

    cv::Mat map1, map2;
    cv::initUndistortRectifyMap(
        cameraMatrix, distCoeffs, cv::Mat(), newCameraMatrix,
        liveSize, CV_16SC2, map1, map2);

    std::cout << "Press ESC to quit, 's' to save a snapshot pair "
        << "(raw + undistorted)." << std::endl;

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

    return 0;
}