#pragma once

#include <cstdint>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include "rtvm/camera.hpp"

namespace rtvm {

// A depth pixel turned into a colored 3D point, in the camera's frame.
struct DensePoint {
    Eigen::Vector3d position;   // camera frame (x right, y down, z forward), meters
    cv::Vec3b bgr;              // the color image at the same pixel (OpenCV's channel order)
    std::uint16_t u, v;         // the raw pixel it came from
};

// Turns TUM depth images (16-bit, 5000 = 1 m, registered to the color image) into colored
// points: every step-th pixel in both directions, depth up to max_depth. The pixels are
// undistorted once, here, since the lens is the same for every image of this size.
class DepthBackprojector {
public:
    DepthBackprojector(const PinholeCamera& camera, int width, int height, int step);

    // Points in the camera frame. Skips pixels with no depth (0), depth beyond max_depth, and,
    // if mask is given (8-bit, image size), pixels where the mask is non-zero (e.g. people).
    std::vector<DensePoint> operator()(const cv::Mat& depth, const cv::Mat& color,
                                       double max_depth, const cv::Mat& mask = cv::Mat()) const;

    int width() const { return width_; }
    int height() const { return height_; }

private:
    struct Sample {
        int u, v;                     // raw pixel: where depth and color are read
        Eigen::Vector2d undistorted;  // the same pixel as a perfect pinhole camera would see it
    };
    PinholeCamera camera_;
    int width_;
    int height_;
    std::vector<Sample> samples_;
};

// One image, without keeping the backprojector (undistorts the sample grid each call).
std::vector<DensePoint> backprojectDepth(const cv::Mat& depth, const cv::Mat& color,
                                         const PinholeCamera& camera, int step, double max_depth,
                                         const cv::Mat& mask = cv::Mat());

}  // namespace rtvm
