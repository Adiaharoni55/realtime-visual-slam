// Exports a TUM sequence as a colored 3D point cloud (PLY), to look at the room before mapping it.
// Usage: rtvm_export_cloud <TUM folder> <camera yaml>
//            [--poses <trajectory file>] [--depth-dir <folder>] [--out <file.ply>]
//            [--every N] [--step N] [--max-depth M]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "rtvm/camera.hpp"
#include "rtvm/motion.hpp"
#include "rtvm/pose.hpp"
#include "rtvm/tum_dataset.hpp"

namespace {

struct ColoredPoint {
    Eigen::Vector3d position;   // world coordinates
    cv::Vec3b bgr;              // OpenCV's channel order
};

// One sampled pixel: where to read depth and color (raw), and where it really points (undistorted).
struct SamplePixel {
    int u, v;                     // raw pixel: TUM depth is aligned with the raw RGB image
    Eigen::Vector2d undistorted;  // the same pixel as a perfect pinhole camera would see it
};

// Every step-th pixel of a width x height image, undistorted once. The lens is the same for
// every frame, so this grid is reused instead of undistorting each frame again.
std::vector<SamplePixel> samplePixels(const rtvm::PinholeCamera& camera, int width, int height,
                                      int step) {
    std::vector<cv::Point2f> raw;
    for (int v = 0; v < height; v += step) {
        for (int u = 0; u < width; u += step) {
            raw.emplace_back(static_cast<float>(u), static_cast<float>(v));
        }
    }
    const std::vector<Eigen::Vector2d> undistorted = rtvm::undistortPixels(raw, camera);

    std::vector<SamplePixel> samples;
    samples.reserve(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        samples.push_back({static_cast<int>(raw[i].x), static_cast<int>(raw[i].y), undistorted[i]});
    }
    return samples;
}

// The pose closest in time to t, or nothing if none is within max_diff seconds.
// poses must be sorted by timestamp (trajectory files are).
std::optional<rtvm::Pose> closestPose(const std::vector<rtvm::TimedPose>& poses, double t,
                                      double max_diff = 0.02) {
    auto it = std::lower_bound(poses.begin(), poses.end(), t,
                               [](const rtvm::TimedPose& p, double value) {
                                   return p.timestamp < value;
                               });
    const rtvm::TimedPose* best = nullptr;
    if (it != poses.end()) best = &*it;
    if (it != poses.begin()) {
        const rtvm::TimedPose& before = *(it - 1);
        if (!best || t - before.timestamp < best->timestamp - t) best = &before;
    }
    if (!best || std::abs(best->timestamp - t) > max_diff) return std::nullopt;
    return best->pose;
}

void printUsage(const char* program) {
    std::cerr << "Usage: " << program << " <TUM folder> <camera yaml>"
              << " [--poses <trajectory file>] [--depth-dir <folder>] [--out <file.ply>]"
              << " [--every N] [--step N] [--max-depth M]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> positional;
    std::string poses_path;    // empty = ground truth
    std::string depth_dir;     // empty = the sequence's own (Kinect) depth images
    std::filesystem::path out_path = "output/room_cloud.ply";
    int every = 10;            // use every N-th frame
    int step = 8;              // use every N-th pixel in both directions
    double max_depth = 4.0;    // meters; Kinect depth gets noisy beyond this
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool takes_value =
            arg == "--poses" || arg == "--depth-dir" || arg == "--out" || arg == "--every" ||
            arg == "--step" || arg == "--max-depth";
        if (takes_value && i + 1 >= argc) {   // option without its value
            printUsage(argv[0]);
            return 1;
        }
        if (arg == "--poses") poses_path = argv[++i];
        else if (arg == "--depth-dir") depth_dir = argv[++i];
        else if (arg == "--out") out_path = argv[++i];
        else if (arg == "--every") every = std::stoi(argv[++i]);
        else if (arg == "--step") step = std::stoi(argv[++i]);
        else if (arg == "--max-depth") max_depth = std::stod(argv[++i]);
        else positional.push_back(arg);
    }
    if (positional.size() != 2 || every < 1 || step < 1 || max_depth <= 0.0) {
        printUsage(argv[0]);
        return 1;
    }

    if (!depth_dir.empty() && !std::filesystem::is_directory(depth_dir)) {
        std::cerr << "Depth folder " << depth_dir << " does not exist\n";
        return 1;
    }

    const std::string dir = positional[0];
    const rtvm::PinholeCamera camera = rtvm::loadCameraFromYaml(positional[1]);
    const auto frames = rtvm::associateTum(rtvm::readTumFileList(dir + "/rgb.txt"),
                                           rtvm::readTumFileList(dir + "/depth.txt"),
                                           rtvm::readTumGroundTruth(dir + "/groundtruth.txt"));

    // Poses from a trajectory file (same format as groundtruth.txt), if given.
    std::vector<rtvm::TimedPose> trajectory;
    if (!poses_path.empty()) trajectory = rtvm::readTumGroundTruth(poses_path);
    std::cout << "Poses: " << (poses_path.empty() ? "ground truth" : poses_path) << '\n'
              << "Depth: " << (depth_dir.empty() ? "sequence (Kinect)" : depth_dir) << '\n'
              << "Every " << every << " frames, every " << step << " pixels, depth up to "
              << max_depth << " m\n";

    std::vector<SamplePixel> samples;   // built from the first image (all have the same size)
    std::vector<ColoredPoint> points;
    int used_frames = 0;
    int missing_depth = 0;   // frames with a pose but no readable 16-bit depth image
    for (std::size_t i = 0; i < frames.size(); i += static_cast<std::size_t>(every)) {
        const rtvm::Frame& frame = frames[i];

        const std::optional<rtvm::Pose> pose =
            poses_path.empty() ? frame.ground_truth : closestPose(trajectory, frame.timestamp);
        if (!pose) continue;   // no pose for this frame (e.g. a ground-truth gap)

        // Predicted depth (--depth-dir) is named like the RGB image, since it was computed from it.
        const std::string depth_path =
            depth_dir.empty()
                ? dir + "/" + frame.depth_path
                : (std::filesystem::path(depth_dir) /
                   std::filesystem::path(frame.rgb_path).filename()).string();
        // exists() first: imread prints an OpenCV warning for every missing file.
        const cv::Mat depth = std::filesystem::exists(depth_path)
                                  ? cv::imread(depth_path, cv::IMREAD_UNCHANGED)
                                  : cv::Mat();
        const cv::Mat color = cv::imread(dir + "/" + frame.rgb_path, cv::IMREAD_COLOR);
        if (depth.empty() || color.empty() || depth.type() != CV_16U ||
            depth.size() != color.size()) {
            ++missing_depth;
            continue;
        }
        if (samples.empty()) samples = samplePixels(camera, depth.cols, depth.rows, step);

        for (const SamplePixel& s : samples) {
            const std::uint16_t raw = depth.at<std::uint16_t>(s.v, s.u);
            if (raw == 0) continue;   // no depth reading
            const double z = raw / 5000.0;   // TUM: 5000 units = 1 m
            if (z > max_depth) continue;
            const Eigen::Vector3d in_camera = camera.backproject(s.undistorted, z);
            points.push_back({*pose * in_camera, color.at<cv::Vec3b>(s.v, s.u)});
        }
        ++used_frames;
    }

    if (missing_depth > 0) {
        std::cerr << "Warning: " << missing_depth
                  << " frames skipped: depth image missing, not 16-bit, or not the RGB size\n";
    }
    if (used_frames == 0) {
        std::cerr << "No frame was used. Is the trajectory from this sequence, and does the depth"
                  << " folder hold 16-bit PNGs named like the RGB images?\n";
        return 1;
    }

    // PLY needs the number of points in its header, so write only now.
    if (out_path.has_parent_path()) std::filesystem::create_directories(out_path.parent_path());
    std::ofstream out(out_path);
    if (!out) {
        std::cerr << "Could not open " << out_path.string() << '\n';
        return 1;
    }
    out << "ply\nformat ascii 1.0\n"
        << "element vertex " << points.size() << '\n'
        << "property float x\nproperty float y\nproperty float z\n"
        << "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        << "end_header\n";
    out << std::fixed << std::setprecision(4);
    for (const ColoredPoint& p : points) {
        // int(...): a uchar would print as a character, not a number. OpenCV stores BGR.
        out << p.position.x() << ' ' << p.position.y() << ' ' << p.position.z() << ' '
            << int(p.bgr[2]) << ' ' << int(p.bgr[1]) << ' ' << int(p.bgr[0]) << '\n';
    }

    std::cout << "Frames used: " << used_frames << ", points: " << points.size() << '\n'
              << "Saved " << out_path.string() << '\n';
    return 0;
}
