#include "rtvm/dense.hpp"

#include <stdexcept>

#include "rtvm/motion.hpp"

namespace rtvm {

DepthBackprojector::DepthBackprojector(const PinholeCamera& camera, int width, int height,
                                       int step)
    : camera_(camera), width_(width), height_(height) {
    if (width <= 0 || height <= 0 || step < 1) {
        throw std::invalid_argument("DepthBackprojector: bad image size or step");
    }
    std::vector<cv::Point2f> raw;
    for (int v = 0; v < height; v += step) {
        for (int u = 0; u < width; u += step) {
            raw.emplace_back(static_cast<float>(u), static_cast<float>(v));
        }
    }
    const std::vector<Eigen::Vector2d> undistorted = undistortPixels(raw, camera);
    samples_.reserve(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        samples_.push_back(
            {static_cast<int>(raw[i].x), static_cast<int>(raw[i].y), undistorted[i]});
    }
}

std::vector<DensePoint> DepthBackprojector::operator()(const cv::Mat& depth,
                                                       const cv::Mat& color, double max_depth,
                                                       const cv::Mat& mask) const {
    if (depth.type() != CV_16U || depth.cols != width_ || depth.rows != height_ ||
        color.type() != CV_8UC3 || color.size() != depth.size() ||
        (!mask.empty() && (mask.type() != CV_8U || mask.size() != depth.size()))) {
        throw std::invalid_argument("DepthBackprojector: images don't match");
    }
    std::vector<DensePoint> points;
    points.reserve(samples_.size());
    for (const Sample& s : samples_) {
        const std::uint16_t raw = depth.at<std::uint16_t>(s.v, s.u);
        if (raw == 0) continue;                                   // no depth reading
        if (!mask.empty() && mask.at<std::uint8_t>(s.v, s.u) != 0) continue;
        const double z = raw / 5000.0;                            // TUM: 5000 units = 1 m
        if (z > max_depth) continue;
        points.push_back({camera_.backproject(s.undistorted, z), color.at<cv::Vec3b>(s.v, s.u),
                          static_cast<std::uint16_t>(s.u), static_cast<std::uint16_t>(s.v)});
    }
    return points;
}

std::vector<DensePoint> backprojectDepth(const cv::Mat& depth, const cv::Mat& color,
                                         const PinholeCamera& camera, int step, double max_depth,
                                         const cv::Mat& mask) {
    return DepthBackprojector(camera, depth.cols, depth.rows, step)(depth, color, max_depth,
                                                                    mask);
}

}  // namespace rtvm
