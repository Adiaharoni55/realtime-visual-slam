// Exports a TUM sequence as a colored 3D point cloud (PLY), to look at the room before mapping it.
// Usage: rtvm_export_cloud <TUM folder> <camera yaml>
//            [--poses <trajectory file>] [--depth-dir <folder>] [--out <file.ply>]
//            [--every N] [--step N] [--max-depth M] [--floor] [--grid <file.png>]
// --floor: also fit the floor plane and print a histogram of point heights above it.
// --grid:  also fit the floor and save a top-down occupancy grid (5 cm cells) as an image.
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

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "rtvm/camera.hpp"
#include "rtvm/mapping.hpp"
#include "rtvm/motion.hpp"
#include "rtvm/occupancy_grid.hpp"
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
              << " [--every N] [--step N] [--max-depth M] [--floor] [--grid <file.png>]\n";
}

// Fits the floor to the points and prints the plane, or nothing if no floor is found.
// up_hint: the average of the cameras' "up" directions in the world.
std::optional<rtvm::Plane> fitAndPrintFloor(const std::vector<Eigen::Vector3d>& points,
                                            const Eigen::Vector3d& up_hint) {
    const std::optional<rtvm::FloorFit> fit = rtvm::fitFloorPlane(points, up_hint);
    if (!fit) {
        std::cout << "\nFloor: not found\n";
        return std::nullopt;
    }
    const rtvm::Plane& plane = fit->plane;
    const Eigen::Vector3d hint = up_hint.normalized();
    const double angle_deg =
        std::acos(std::clamp(plane.n.dot(hint), -1.0, 1.0)) * 180.0 / EIGEN_PI;

    std::cout << std::fixed << std::setprecision(4)
              << "\nUp hint: (" << hint.x() << ", " << hint.y() << ", " << hint.z() << ")\n"
              << "Floor: n = (" << plane.n.x() << ", " << plane.n.y() << ", " << plane.n.z()
              << "), d = " << plane.d << '\n'
              << "Inliers: " << fit->inliers << " of " << points.size() << " ("
              << std::setprecision(1) << 100.0 * fit->inliers / points.size() << "%)\n"
              << "Angle to hint: " << std::setprecision(2) << angle_deg << " deg\n";
    return plane;
}

// Prints a histogram of the points' heights above the plane.
void printHeightHistogram(const std::vector<Eigen::Vector3d>& points, const rtvm::Plane& plane) {
    // Heights in 5 cm bins from -0.5 to 2.5 m; points outside that range are counted separately.
    constexpr double kMin = -0.5, kMax = 2.5, kBin = 0.05;
    constexpr int kBins = 60;   // (kMax - kMin) / kBin
    constexpr int kBarWidth = 60;
    std::vector<int> counts(kBins, 0);
    int below = 0, above = 0;
    for (const Eigen::Vector3d& p : points) {
        const double h = plane.height(p);
        if (h < kMin) ++below;
        else if (h >= kMax) ++above;
        else counts[std::min(kBins - 1, static_cast<int>((h - kMin) / kBin))]++;
    }
    const int largest = *std::max_element(counts.begin(), counts.end());

    std::cout << std::fixed << "\nHeight above floor (m)   points\n"
              << "  below " << std::setprecision(2) << std::setw(5) << kMin << "      "
              << std::setw(7) << below << '\n';
    for (int b = 0; b < kBins; ++b) {
        const double lo = kMin + b * kBin;
        const int bar = largest > 0 ? (counts[b] * kBarWidth + largest - 1) / largest : 0;
        std::cout << "  [" << std::setw(5) << lo << ", " << std::setw(5) << lo + kBin << ")  "
                  << std::setw(7) << counts[b] << ' ' << std::string(bar, '#') << '\n';
    }
    std::cout << "  above " << std::setw(5) << kMax << "      " << std::setw(7) << above << '\n';
}

// Builds the occupancy grid from all frames and saves it as an image.
// points: all frames' points in world coordinates; frame f's are
// [frame_starts[f], frame_starts[f + 1]).
// cameras: each frame's camera position in world coordinates.
bool saveOccupancyGrid(const std::vector<Eigen::Vector3d>& points,
                       const std::vector<std::size_t>& frame_starts,
                       const std::vector<Eigen::Vector3d>& cameras, const rtvm::Plane& plane,
                       const std::filesystem::path& path) {
    const Eigen::Isometry3d world_to_floor = rtvm::floorFrame(plane);

    // First pass: everything in floor coordinates, to size the grid (cameras included, so
    // every ray starts inside it).
    std::vector<Eigen::Vector3d> floor_points;
    floor_points.reserve(points.size());
    for (const Eigen::Vector3d& p : points) floor_points.push_back(world_to_floor * p);
    std::vector<Eigen::Vector3d> floor_cameras;
    for (const Eigen::Vector3d& c : cameras) floor_cameras.push_back(world_to_floor * c);
    std::vector<Eigen::Vector3d> all = floor_points;
    all.insert(all.end(), floor_cameras.begin(), floor_cameras.end());
    rtvm::OccupancyGrid grid = rtvm::OccupancyGrid::covering(all);

    // Second pass: one frame at a time, rays from that frame's camera.
    for (std::size_t f = 0; f < cameras.size(); ++f) {
        const auto begin = floor_points.begin() + static_cast<std::ptrdiff_t>(frame_starts[f]);
        const auto end = floor_points.begin() + static_cast<std::ptrdiff_t>(frame_starts[f + 1]);
        grid.integrate(floor_cameras[f], std::vector<Eigen::Vector3d>(begin, end));
    }

    int occupied = 0, free = 0, unknown = 0;
    for (int y = 0; y < grid.height(); ++y) {
        for (int x = 0; x < grid.width(); ++x) {
            const float l = grid.logOdds({x, y});
            if (std::abs(l) < 0.1f) ++unknown;
            else if (l > 0.0f) ++occupied;
            else ++free;
        }
    }

    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    if (!cv::imwrite(path.string(), grid.toImage())) {
        std::cerr << "Could not write " << path.string() << '\n';
        return false;
    }
    std::cout << std::fixed << std::setprecision(2) << "\nGrid: " << grid.width() << " x "
              << grid.height() << " cells of " << grid.resolution() * 100.0 << " cm ("
              << grid.width() * grid.resolution() << " m x " << grid.height() * grid.resolution()
              << " m)\n"
              << "Cells: " << occupied << " occupied, " << free << " free, " << unknown
              << " unknown\n"
              << "Saved " << path.string() << '\n';
    return true;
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
    bool floor = false;        // also fit the floor and print a height histogram
    std::filesystem::path grid_path;   // empty = no occupancy grid
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool takes_value =
            arg == "--poses" || arg == "--depth-dir" || arg == "--out" || arg == "--every" ||
            arg == "--step" || arg == "--max-depth" || arg == "--grid";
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
        else if (arg == "--floor") floor = true;
        else if (arg == "--grid") grid_path = argv[++i];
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
    Eigen::Vector3d up_sum = Eigen::Vector3d::Zero();   // sum of the cameras' up in the world
    std::vector<Eigen::Vector3d> cameras;       // each used frame's camera position (world)
    std::vector<std::size_t> frame_starts{0};   // frame f's points: [frame_starts[f], [f + 1])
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
        up_sum += pose->rotation() * Eigen::Vector3d(0.0, -1.0, 0.0);   // camera y points down
        cameras.push_back(pose->translation());
        frame_starts.push_back(points.size());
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

    if (floor || !grid_path.empty()) {
        std::vector<Eigen::Vector3d> positions;
        positions.reserve(points.size());
        for (const ColoredPoint& p : points) positions.push_back(p.position);

        const std::optional<rtvm::Plane> plane = fitAndPrintFloor(positions, up_sum / used_frames);
        if (!plane) return 1;
        if (floor) printHeightHistogram(positions, *plane);
        if (!grid_path.empty() &&
            !saveOccupancyGrid(positions, frame_starts, cameras, *plane, grid_path)) {
            return 1;
        }
    }
    return 0;
}
