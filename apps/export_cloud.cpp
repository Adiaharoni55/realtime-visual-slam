// Exports a TUM sequence as a colored 3D point cloud (PLY), to look at the room before mapping it.
// Usage: rtvm_export_cloud <TUM folder> <camera yaml>
//            [--poses <trajectory file>] [--depth-dir <folder>] [--out <file.ply>]
//            [--every N] [--step N] [--max-depth M] [--floor] [--grid <file.png>]
//            [--segment <model.onnx>] [--label-examples <folder>] [--compare-poses <file>]
//            [--path x0 y0 x1 y1] [--robot-radius r] [--grid-scale N]
// --floor: also fit the floor plane and print a histogram of point heights above it.
// --grid:  also fit the floor and save a top-down occupancy grid (5 cm cells) as an image.
// --segment: run the segmentation model on every used frame. With --grid, people are left out
//          of the map and furniture labels are drawn into <grid>_labels.png.
// --label-examples: with --grid and --segment, save for each label the camera frames that voted
//          for it most, next to the label map, to check the labels by eye.
// --compare-poses: with --grid, also build the map from these poses (e.g. SLAM) on the same
//          grid and floor as the reference map (--poses, or ground truth), and compare them:
//          <grid>_compare*.png, <grid>_diff.png and IoU numbers.
// --path:  with --grid, plan a path (A*) from (x0, y0) to (x1, y1), floor coordinates in
//          meters, for a round robot of --robot-radius meters (default 0.2); without --path,
//          from the first camera position to the free cell farthest from it. <grid>_path.png
//          shows the labels, walls and path.
// --straighten: with --grid, turn the map about the floor normal so the room's walls run along
//          x and y (found on a first pass over the map itself; no ground truth needed).
// --grid-scale: pixels per cell in the walls / path images (default 4).
// --gravity: take "up" from the sequence's accelerometer (accelerometer.txt, turned into camera
//          axes with the camera yaml's R_cam_acc) instead of the cameras' average orientation,
//          and fit the floor within 5 degrees of it instead of 20.
// --level: with --gravity and --compare-poses, turn the compared map (about its cameras'
//          centroid) so its gravity "up" matches the reference's: removes a constant tilt of
//          the compared poses, not drift. (A map built alone needs no levelling: its own floor
//          fit already sets its floor frame.)
// --rrd:   with --grid, also save the map as a Rerun recording (needs RTVM_WITH_RERUN): the
//          cloud, the label map on the floor, heights, walls, the path, and the 2D map.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "rtvm/camera.hpp"
#include "rtvm/dense.hpp"
#include "rtvm/gravity.hpp"
#include "rtvm/mapping.hpp"
#include "rtvm/motion.hpp"
#include "rtvm/planning.hpp"
#include "rtvm/occupancy_grid.hpp"
#include "rtvm/pose.hpp"
#include "rtvm/segmentation.hpp"
#include "rtvm/tum_dataset.hpp"
#include "rtvm/walls.hpp"

#ifdef RTVM_WITH_RERUN
#include "map_recorder.hpp"
#endif

namespace {

// --gravity: the floor normal may differ from gravity by at most this (20 with the cameras'
// average up, which is tilted 12-15 degrees on handheld sequences).
constexpr double kGravityFloorAngleDeg = 5.0;

struct ColoredPoint {
    Eigen::Vector3d position;   // world coordinates
    cv::Vec3b bgr;              // OpenCV's channel order
    std::uint8_t voc_class;     // Pascal VOC class from the segmenter (person also near people)
    std::uint16_t u, v;         // the pixel it came from
};

// What --label-examples needs of each used frame.
struct FrameInfo {
    std::string rgb_path;
    double timestamp;
    cv::Mat classes;            // the segmenter's class map, before the person mask is dilated
};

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
              << " [--every N] [--step N] [--max-depth M] [--floor] [--grid <file.png>]"
              << " [--segment <model.onnx>] [--label-examples <folder>]"
              << " [--compare-poses <file>] [--path x0 y0 x1 y1] [--robot-radius r]"
              << " [--straighten] [--grid-scale N] [--rrd <file.rrd>] [--gravity] [--level]\n";
}

// Fits the floor to the points and prints the plane, or nothing if no floor is found.
// up_hint: the average of the cameras' "up" directions in the world, or gravity (--gravity),
// with the floor normal allowed max_angle_deg from it.
std::optional<rtvm::Plane> fitAndPrintFloor(const std::vector<Eigen::Vector3d>& points,
                                            const Eigen::Vector3d& up_hint,
                                            double max_angle_deg) {
    rtvm::FloorParams params;
    params.max_angle_deg = max_angle_deg;
    const std::optional<rtvm::FloorFit> fit = rtvm::fitFloorPlane(points, up_hint, params);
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

std::vector<Eigen::Vector3d> transformAll(const std::vector<Eigen::Vector3d>& points,
                                          const Eigen::Isometry3d& transform) {
    std::vector<Eigen::Vector3d> out;
    out.reserve(points.size());
    for (const Eigen::Vector3d& p : points) out.push_back(transform * p);
    return out;
}

// Adds every frame to the grid, one frame at a time, rays from that frame's camera.
// floor_points: all frames' points in floor coordinates; frame f's are
// [frame_starts[f], frame_starts[f + 1]). classes: each point's VOC class.
void integrateFrames(rtvm::OccupancyGrid& grid, const std::vector<Eigen::Vector3d>& floor_points,
                     const std::vector<std::uint8_t>& classes,
                     const std::vector<std::size_t>& frame_starts,
                     const std::vector<Eigen::Vector3d>& floor_cameras) {
    for (std::size_t f = 0; f < floor_cameras.size(); ++f) {
        const auto first = static_cast<std::ptrdiff_t>(frame_starts[f]);
        const auto last = static_cast<std::ptrdiff_t>(frame_starts[f + 1]);
        grid.integrate(floor_cameras[f],
                       std::vector<Eigen::Vector3d>(floor_points.begin() + first,
                                                    floor_points.begin() + last),
                       std::vector<std::uint8_t>(classes.begin() + first, classes.begin() + last));
    }
}

// Builds the occupancy grid from all frames, in the floor frame (world_to_floor). The grid
// covers all points and cameras (so every ray starts inside it). points and cameras are in
// world coordinates.
rtvm::OccupancyGrid buildOccupancyGrid(const std::vector<Eigen::Vector3d>& points,
                                       const std::vector<std::uint8_t>& classes,
                                       const std::vector<std::size_t>& frame_starts,
                                       const std::vector<Eigen::Vector3d>& cameras,
                                       const Eigen::Isometry3d& world_to_floor) {
    const std::vector<Eigen::Vector3d> floor_points = transformAll(points, world_to_floor);
    const std::vector<Eigen::Vector3d> floor_cameras = transformAll(cameras, world_to_floor);
    std::vector<Eigen::Vector3d> all = floor_points;
    all.insert(all.end(), floor_cameras.begin(), floor_cameras.end());
    rtvm::OccupancyGrid grid = rtvm::OccupancyGrid::covering(all);
    integrateFrames(grid, floor_points, classes, frame_starts, floor_cameras);
    return grid;
}

// --straighten: turns the floor frame about its z axis by the smallest angle that puts the
// room's walls along x and y. The walls come from a map built in the current frame; walls
// refitted on the turned grid can come out a few degrees off, so this repeats (at most 3
// passes) until they're within 1 degree.
Eigen::Isometry3d straightenFloorFrame(const std::vector<Eigen::Vector3d>& points,
                                       const std::vector<std::uint8_t>& classes,
                                       const std::vector<std::size_t>& frame_starts,
                                       const std::vector<Eigen::Vector3d>& cameras,
                                       Eigen::Isometry3d world_to_floor) {
    double total_deg = 0.0;
    for (int pass = 0; pass < 3; ++pass) {
        const rtvm::OccupancyGrid grid =
            buildOccupancyGrid(points, classes, frame_starts, cameras, world_to_floor);
        const rtvm::WallParams params;
        const auto [walls, other] = rtvm::splitManhattan(rtvm::extractWalls(
            rtvm::wallCandidates(grid, params.min_height, params.boundary_only), params));
        if (walls.empty()) break;
        const double axis = std::fmod(walls.front().angle_deg, 90.0);   // as "Room axes"
        const double turn_deg = axis > 45.0 ? 90.0 - axis : -axis;
        if (std::abs(turn_deg) < 1.0) break;
        world_to_floor = Eigen::Isometry3d(Eigen::AngleAxisd(turn_deg * EIGEN_PI / 180.0,
                                                             Eigen::Vector3d::UnitZ())) *
                         world_to_floor;
        total_deg += turn_deg;
    }
    std::cout << std::fixed << std::setprecision(1) << "Straighten: map turned by " << total_deg
              << " deg\n";
    return world_to_floor;
}

// Builds the reference map and a second map from other poses of the same frames and pixels,
// on one grid: the reference's floor frame for both (a tilt in the other poses shows up as a
// difference instead of being fitted away) and bounds covering both. Saves the second map's
// images (<grid>_compare*.png) and the difference image (<grid>_diff.png), and prints the
// comparison. Returns the reference grid, or nothing if an image could not be written.
std::optional<rtvm::OccupancyGrid> compareMaps(
    const std::vector<Eigen::Vector3d>& points, const std::vector<Eigen::Vector3d>& other_points,
    const std::vector<std::uint8_t>& classes, const std::vector<std::size_t>& frame_starts,
    const std::vector<Eigen::Vector3d>& cameras, const std::vector<Eigen::Vector3d>& other_cameras,
    const Eigen::Isometry3d& world_to_floor, const std::filesystem::path& grid_path, bool labels);

// Saves the grid as an image; with labels, also the furniture label image
// (<path stem>_labels.png) and a legend.
bool saveOccupancyGrid(const rtvm::OccupancyGrid& grid, const std::filesystem::path& path,
                       bool labels) {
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
    // The height layer: a colored image to look at and the raw millimeters (16-bit PNG).
    auto withSuffix = [&](const std::string& suffix) {
        std::filesystem::path p = path;
        p.replace_filename(path.stem().string() + suffix + path.extension().string());
        return p;
    };
    const std::filesystem::path height_path = withSuffix("_height");
    const std::filesystem::path height_mm_path = withSuffix("_height_mm");
    if (!cv::imwrite(height_path.string(), grid.toHeightImage()) ||
        !cv::imwrite(height_mm_path.string(), grid.toHeightMillimeters())) {
        std::cerr << "Could not write " << height_path.string() << '\n';
        return false;
    }

    std::cout << std::fixed << std::setprecision(2) << "\nGrid: " << grid.width() << " x "
              << grid.height() << " cells of " << grid.resolution() * 100.0 << " cm ("
              << grid.width() * grid.resolution() << " m x " << grid.height() * grid.resolution()
              << " m)\n"
              << "Cells: " << occupied << " occupied, " << free << " free, " << unknown
              << " unknown\n"
              << "Saved " << path.string() << '\n';

    // Max height of the occupied cells, in 10 cm bins: desks should pile up near 0.75 m.
    constexpr double kBin = 0.10;
    constexpr int kBins = 30;   // 0 - 3 m
    std::vector<int> height_counts(kBins, 0);
    for (int y = 0; y < grid.height(); ++y) {
        for (int x = 0; x < grid.width(); ++x) {
            if (grid.logOdds({x, y}) < 0.1f) continue;   // occupied cells only
            if (const auto h = grid.maxHeight({x, y})) {
                height_counts[std::min(kBins - 1, static_cast<int>(*h / kBin))]++;
            }
        }
    }
    const int largest = *std::max_element(height_counts.begin(), height_counts.end());
    std::cout << "\nMax height of occupied cells (m)   cells\n";
    for (int b = 0; b < kBins; ++b) {
        const int bar = largest > 0 ? (height_counts[b] * 50 + largest - 1) / largest : 0;
        std::cout << "  [" << std::setw(4) << b * kBin << ", " << std::setw(4) << (b + 1) * kBin
                  << ")  " << std::setw(6) << height_counts[b] << ' ' << std::string(bar, '#')
                  << '\n';
    }
    std::cout << "Saved " << height_path.string() << " (viridis, 0 m purple - 2.5 m yellow)\n"
              << "Saved " << height_mm_path.string() << " (16-bit, millimeters, 0 = none)\n";

    if (labels) {
        std::filesystem::path label_path = path;
        label_path.replace_filename(path.stem().string() + "_labels" + path.extension().string());
        if (!cv::imwrite(label_path.string(), grid.toLabelImage())) {
            std::cerr << "Could not write " << label_path.string() << '\n';
            return false;
        }

        std::array<int, rtvm::kNumCellLabels> counts{};
        for (int y = 0; y < grid.height(); ++y) {
            for (int x = 0; x < grid.width(); ++x) {
                if (const auto label = grid.label({x, y})) ++counts[static_cast<int>(*label)];
            }
        }
        std::cout << "\nOccupied cells by label (colors in " << label_path.string() << "):\n";
        const char* color_names[] = {"black", "red", "blue", "green", "magenta", "amber"};
        for (int k = 0; k < rtvm::kNumCellLabels; ++k) {
            const auto label = static_cast<rtvm::CellLabel>(k);
            std::cout << "  " << std::left << std::setw(9) << rtvm::labelName(label)
                      << std::setw(8) << color_names[k] << std::right << std::setw(6) << counts[k]
                      << '\n';
        }
        std::cout << "Saved " << label_path.string() << '\n';
    }
    return true;
}

std::filesystem::path withSuffix(const std::filesystem::path& path, const std::string& suffix) {
    std::filesystem::path p = path;
    p.replace_filename(path.stem().string() + suffix + path.extension().string());
    return p;
}

// Pixels per cell in the overlay images (walls, path, wall comparison): --grid-scale.
int g_grid_scale = 4;

// The map as a BGR image, g_grid_scale pixels per cell, for drawing walls on.
cv::Mat wallCanvas(const rtvm::OccupancyGrid& grid, bool labels) {
    cv::Mat base;
    if (labels) {
        base = grid.toLabelImage();
    } else {
        cv::cvtColor(grid.toImage(), base, cv::COLOR_GRAY2BGR);
    }
    cv::Mat big;
    cv::resize(base, big, cv::Size(), g_grid_scale, g_grid_scale, cv::INTER_NEAREST);
    return big;
}

cv::Point wallPixel(const rtvm::OccupancyGrid& grid, const Eigen::Vector2d& p) {
    const Eigen::Vector2d c = (p - grid.origin()) / grid.resolution();   // in cells
    return {static_cast<int>(std::lround(c.x() * g_grid_scale)),
            static_cast<int>(std::lround((grid.height() - c.y()) * g_grid_scale))};
}

void drawWalls(cv::Mat& image, const rtvm::OccupancyGrid& grid,
               const std::vector<rtvm::WallSegment>& walls, const cv::Scalar& fixed_color,
               bool numbers) {
    static const cv::Scalar kColors[] = {{230, 160, 0},  {0, 140, 255}, {200, 0, 200},
                                         {0, 200, 0},    {255, 0, 0},   {0, 0, 230},
                                         {150, 150, 0},  {0, 200, 200}};
    for (std::size_t i = 0; i < walls.size(); ++i) {
        const cv::Scalar color = fixed_color[0] >= 0 ? fixed_color : kColors[i % 8];
        const cv::Point a = wallPixel(grid, walls[i].a), b = wallPixel(grid, walls[i].b);
        cv::line(image, a, b, color, 3, cv::LINE_AA);
        if (numbers) {
            const cv::Point m = wallPixel(grid, walls[i].middle()) + cv::Point(4, -4);
            cv::putText(image, std::to_string(i + 1), m, cv::FONT_HERSHEY_SIMPLEX, 0.5,
                        cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
            cv::putText(image, std::to_string(i + 1), m, cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
                        cv::LINE_AA);
        }
    }
}

// Finds the walls (the faces of tall occupied cells -> line segments), prints them and the
// room size, and saves them drawn over the map as <path stem>_walls.png. Walls assume a
// right-angled room: segments that don't snap to its axes are printed as "other structure"
// and left out of the walls, the image, the room size and the matching.
std::vector<rtvm::WallSegment> saveWalls(const rtvm::OccupancyGrid& grid,
                                         const std::filesystem::path& path, bool labels) {
    const rtvm::WallParams params;
    const std::vector<Eigen::Vector2d> candidates =
        rtvm::wallCandidates(grid, params.min_height, params.boundary_only);
    const std::vector<rtvm::WallSegment> segments = rtvm::extractWalls(candidates, params);
    const auto [walls, other] = rtvm::splitManhattan(segments);

    std::cout << "\nWalls: " << walls.size() << " (+ " << other.size()
              << " other structure) from " << candidates.size() << " face cells at least "
              << params.min_height << " m tall\n";
    if (!walls.empty()) {   // the axes the walls were snapped to
        const double theta = std::fmod(walls.front().angle_deg, 90.0);
        std::cout << std::fixed << std::setprecision(1) << "Room axes: " << theta << " and "
                  << theta + 90.0 << " deg\n";
    }
    auto printList = [](const std::vector<rtvm::WallSegment>& list) {
        std::cout << "   #  length   angle fitted -> snapped    from (x, y)        to (x, y)\n";
        for (std::size_t i = 0; i < list.size(); ++i) {
            const rtvm::WallSegment& w = list[i];
            std::cout << std::fixed << std::setw(4) << i + 1 << std::setprecision(2)
                      << std::setw(7) << w.length() << " m " << std::setprecision(1)
                      << std::setw(7) << w.raw_angle_deg << " -> ";
            if (w.snapped) {
                std::cout << std::setw(5) << w.angle_deg << " deg";
            } else {
                std::cout << "  not snapped";
            }
            std::cout << std::setprecision(2) << "   (" << std::setw(5) << w.a.x() << ", "
                      << std::setw(5) << w.a.y() << ")  (" << std::setw(5) << w.b.x() << ", "
                      << std::setw(5) << w.b.y() << ")\n";
        }
    };
    printList(walls);
    if (!other.empty()) {
        std::cout << "Other structure (not at the room's angles: furniture, not walls):\n";
        printList(other);
    }
    const rtvm::RoomSize size = rtvm::roomSize(walls);
    std::cout << "Room size: ";
    if (size.along_main) std::cout << *size.along_main << " m";
    else std::cout << "?";
    std::cout << " x ";
    if (size.across) std::cout << *size.across << " m";
    else std::cout << "?";
    std::cout << " (between the main pairs of parallel walls)\n";

    cv::Mat image = wallCanvas(grid, labels);
    drawWalls(image, grid, walls, cv::Scalar(-1, 0, 0), true);
    const std::filesystem::path out = withSuffix(path, "_walls");
    cv::imwrite(out.string(), image);
    std::cout << "Saved " << out.string() << '\n';
    return walls;
}

// Plans a path for a round robot of radius meters and saves it over the label map as
// <path stem>_path.png: the inflated zone (free, but too close to an obstacle for the robot's
// body) light orange, the path green, start and goal circles. start / goal are floor
// coordinates in meters; without a goal, the free cell farthest from start (by path).
// Also finds the widest robot that could get from start to goal (the bottleneck of the widest
// route) and what narrows it there, prints it and marks it on the image.
// What savePath drew, for the Rerun recording.
struct PathResult {
    cv::Mat image;                          // <path stem>_path.png
    std::vector<Eigen::Vector2d> route;     // cell centers (floor x, y); empty: no path
    std::vector<rtvm::WallSegment> walls;
    cv::Mat zone;                           // CV_8U, row = y: free, but too close for the robot
    std::optional<Eigen::Vector2d> neck;    // the narrowest point (floor x, y), if any
    double neck_radius = 0.0;               // the widest robot that fits there (meters)
    std::string neck_label;                 // e.g. "narrowest: r <= 0.141 m (unseen floor)"
};

PathResult savePath(const rtvm::OccupancyGrid& grid, const std::filesystem::path& path,
                    bool labels, double radius, const Eigen::Vector2d& start,
                    std::optional<Eigen::Vector2d> goal) {
    PathResult result;
    const cv::Mat blocked = rtvm::blockedCells(grid);
    const cv::Mat inflated = rtvm::inflate(blocked, radius / grid.resolution());
    const double res = grid.resolution();
    std::cout << std::fixed << std::setprecision(2) << "\nPath for a robot of radius " << radius
              << " m (unknown cells count as blocked):\n";
    // Explicit return type: with auto, the lambda would return an unevaluated Eigen expression
    // that refers to grid.origin()'s temporary, which is gone by the time it's evaluated.
    auto center = [&](rtvm::Cell c) -> Eigen::Vector2d {
        return grid.origin() + res * Eigen::Vector2d(c.x + 0.5, c.y + 0.5);
    };

    // Snap a point onto the nearest open cell of mask (within 0.5 m).
    const int snap_cells = static_cast<int>(std::lround(0.5 / res));
    auto snapTo = [&](const cv::Mat& mask, const Eigen::Vector2d& p) -> std::optional<rtvm::Cell> {
        const auto cell = grid.worldToCell(p.x(), p.y());
        return cell ? rtvm::nearestFree(mask, *cell, snap_cells) : std::nullopt;
    };
    // For the robot: cells its body fits in.
    const auto s = snapTo(inflated, start);
    if (!s) std::cout << "  the robot doesn't fit within 0.5 m of the start\n";
    std::optional<rtvm::Cell> g;
    if (goal) {
        g = snapTo(inflated, *goal);
        if (!g) std::cout << "  the robot doesn't fit within 0.5 m of the goal\n";
    } else if (s) {
        g = rtvm::farthestReachable(inflated, *s);
        std::cout << "  goal: the free cell farthest from the start by path\n";
    }
    std::optional<std::vector<rtvm::Cell>> route;
    if (s && g) {
        const Eigen::Vector2d sp = center(*s), gp = center(*g);
        std::cout << "  start (" << sp.x() << ", " << sp.y() << "), goal (" << gp.x() << ", "
                  << gp.y() << "), straight line " << (gp - sp).norm() << " m\n";
        route = rtvm::planPath(inflated, *s, *g);
        if (route) {
            std::cout << "  path: " << route->size() << " cells, "
                      << rtvm::pathLength(*route) * res << " m\n";
        } else {
            std::cout << "  no path: the robot doesn't fit through\n";
        }
    }

    // The widest robot that fits: on the map without inflation, between the free cells nearest
    // to start and goal (the robot's own start and goal may not exist).
    const auto s0 = s ? s : snapTo(blocked, start);
    const auto g0 = g ? g : (goal ? snapTo(blocked, *goal) : std::nullopt);
    std::optional<rtvm::Bottleneck> neck;
    rtvm::Cell blocker{};
    std::string blocker_kind;
    if (s0 && g0) neck = rtvm::widestPath(blocked, *s0, *g0);
    if (neck) {
        // What narrows it: the blocked cell nearest to the narrowest point.
        const int reach = static_cast<int>(std::ceil(neck->clearance)) + 1;
        double best = std::numeric_limits<double>::max();
        for (int dy = -reach; dy <= reach; ++dy) {
            for (int dx = -reach; dx <= reach; ++dx) {
                const rtvm::Cell c{neck->where.x + dx, neck->where.y + dy};
                if (c.x < 0 || c.y < 0 || c.x >= grid.width() || c.y >= grid.height()) continue;
                if (blocked.at<unsigned char>(c.y, c.x) == 0) continue;
                const double d = std::hypot(dx, dy);
                if (d < best) {
                    best = d;
                    blocker = c;
                    blocker_kind = grid.logOdds(c) >= 0.1f ? "an obstacle" : "unseen floor";
                }
            }
        }
        const Eigen::Vector2d w = center(neck->where);
        std::cout << std::setprecision(3)
                  << "  widest robot that fits from start to goal: radius <= "
                  << neck->clearance * res << " m\n"
                  << "  narrowest point (" << std::setprecision(2) << w.x() << ", " << w.y()
                  << "): " << std::setprecision(3) << neck->clearance * res << " m from "
                  << blocker_kind << '\n';
    } else if (s0 && g0) {
        std::cout << "  no route between start and goal at all, for any robot\n";
    }

    // Draw.
    cv::Mat image = wallCanvas(grid, labels);
    cv::Mat zone = (inflated != 0) & (blocked == 0);   // free, but blocked for the robot's body
    result.zone = zone.clone();
    cv::flip(zone, zone, 0);   // masks have row = y; images have +y up
    cv::resize(zone, zone, image.size(), 0, 0, cv::INTER_NEAREST);
    image.setTo(cv::Scalar(170, 215, 255), zone);
    {   // the walls, as in <grid>_walls.png
        const rtvm::WallParams wp;
        result.walls = rtvm::splitManhattan(rtvm::extractWalls(
                                                rtvm::wallCandidates(grid, wp.min_height), wp))
                           .walls;
        drawWalls(image, grid, result.walls, cv::Scalar(160, 160, 0), false);   // teal
    }
    if (route) {
        std::vector<cv::Point> pts;
        for (const rtvm::Cell& c : *route) {
            pts.push_back(wallPixel(grid, center(c)));
            result.route.push_back(center(c));
        }
        cv::polylines(image, pts, false, cv::Scalar(0, 170, 0), 3, cv::LINE_AA);
    }
    if (neck) {   // the widest robot at the narrowest point, and what stops a wider one
        const cv::Point np = wallPixel(grid, center(neck->where));
        const cv::Point bp = wallPixel(grid, center(blocker));
        const cv::Scalar magenta(200, 0, 200);
        const int ring = static_cast<int>(std::lround(neck->clearance * g_grid_scale));
        cv::circle(image, np, ring, magenta, 2, cv::LINE_AA);
        cv::line(image, np, bp, magenta, 2, cv::LINE_AA);
        std::ostringstream text;
        text << "narrowest: r <= " << std::fixed << std::setprecision(3)
             << neck->clearance * res << " m (" << blocker_kind << ")";
        // Centered under the ring, clear of the path's start and goal markers. Large, with a
        // thick white halo, so it stays readable over black obstacles and when scaled down.
        constexpr double kFont = 0.8;
        int baseline = 0;
        const cv::Size ts =
            cv::getTextSize(text.str(), cv::FONT_HERSHEY_SIMPLEX, kFont, 2, &baseline);
        const cv::Point tp = np + cv::Point(-ts.width / 2, ring + 10 + ts.height);
        cv::putText(image, text.str(), tp, cv::FONT_HERSHEY_SIMPLEX, kFont,
                    cv::Scalar(255, 255, 255), 8, cv::LINE_AA);
        cv::putText(image, text.str(), tp, cv::FONT_HERSHEY_SIMPLEX, kFont, magenta, 2,
                    cv::LINE_AA);
        result.neck = center(neck->where);
        result.neck_radius = neck->clearance * res;
        result.neck_label = text.str();
    }
    if (s) cv::circle(image, wallPixel(grid, center(*s)), 7, cv::Scalar(255, 120, 0), cv::FILLED);
    if (g) cv::circle(image, wallPixel(grid, center(*g)), 7, cv::Scalar(0, 0, 230), cv::FILLED);
    const std::filesystem::path out = withSuffix(path, "_path");
    cv::imwrite(out.string(), image);
    std::cout << "Saved " << out.string() << " (green path, blue start, red goal, teal walls, light"
              << " orange: too close for the robot, magenta ring: the widest robot at the"
              << " narrowest point)\n";
    result.image = image;
    return result;
}

// Prints how the compared map's walls match the reference walls, both ways.
void reportWallMatches(const std::vector<rtvm::WallSegment>& reference,
                       const std::vector<rtvm::WallSegment>& other) {
    const std::vector<rtvm::WallMatch> matches = rtvm::matchWalls(reference, other);
    const std::vector<rtvm::WallMatch> reverse = rtvm::matchWalls(other, reference);
    const auto matched_reference = std::count_if(reverse.begin(), reverse.end(),
                                                 [](const auto& m) { return m.reference >= 0; });
    std::cout << "\nWalls, compared vs reference (nearest wall within 10 deg and 0.5 m):\n"
              << "  compared #  -> reference #   angle diff   offset\n";
    std::vector<double> angles, offsets;
    for (const rtvm::WallMatch& m : matches) {
        std::cout << "  " << std::setw(10) << m.other + 1 << "  -> ";
        if (m.reference < 0) {
            std::cout << "  none\n";
            continue;
        }
        std::cout << std::setw(11) << m.reference + 1 << std::fixed << std::setprecision(2)
                  << std::setw(10) << m.angle_diff_deg << " deg" << std::setprecision(1)
                  << std::setw(7) << 100.0 * m.offset << " cm\n";
        angles.push_back(m.angle_diff_deg);
        offsets.push_back(m.offset);
    }
    std::cout << "Compared walls with a reference match (precision): " << angles.size() << " of "
              << other.size() << '\n'
              << "Reference walls with a compared match (recall):    " << matched_reference
              << " of " << reference.size() << '\n';
    if (angles.empty()) return;
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        const std::size_t n = v.size();
        return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    };
    std::cout << "Matched walls: median "
              << std::setprecision(1) << 100.0 * median(offsets) << " cm / "
              << std::setprecision(2) << median(angles) << " deg, max " << std::setprecision(1)
              << 100.0 * *std::max_element(offsets.begin(), offsets.end()) << " cm / "
              << std::setprecision(2) << *std::max_element(angles.begin(), angles.end())
              << " deg\n";
}

std::optional<rtvm::OccupancyGrid> compareMaps(
    const std::vector<Eigen::Vector3d>& points, const std::vector<Eigen::Vector3d>& other_points,
    const std::vector<std::uint8_t>& classes, const std::vector<std::size_t>& frame_starts,
    const std::vector<Eigen::Vector3d>& cameras, const std::vector<Eigen::Vector3d>& other_cameras,
    const Eigen::Isometry3d& world_to_floor, const std::filesystem::path& grid_path, bool labels) {
    const auto ref_points = transformAll(points, world_to_floor);
    const auto ref_cameras = transformAll(cameras, world_to_floor);
    const auto oth_points = transformAll(other_points, world_to_floor);
    const auto oth_cameras = transformAll(other_cameras, world_to_floor);

    // One grid for both: bounds over all points and cameras of both pose sets.
    std::vector<Eigen::Vector3d> all = ref_points;
    for (const auto* v : {&ref_cameras, &oth_points, &oth_cameras}) {
        all.insert(all.end(), v->begin(), v->end());
    }
    const rtvm::OccupancyGrid empty = rtvm::OccupancyGrid::covering(all);
    rtvm::OccupancyGrid reference = empty;
    rtvm::OccupancyGrid other = empty;
    integrateFrames(reference, ref_points, classes, frame_starts, ref_cameras);
    integrateFrames(other, oth_points, classes, frame_starts, oth_cameras);

    std::cout << "\n==== Reference map ====";
    if (!saveOccupancyGrid(reference, grid_path, labels)) return std::nullopt;
    std::filesystem::path other_path = grid_path, diff_path = grid_path;
    other_path.replace_filename(grid_path.stem().string() + "_compare" +
                                grid_path.extension().string());
    diff_path.replace_filename(grid_path.stem().string() + "_diff" +
                               grid_path.extension().string());
    std::cout << "\n==== Compared map (same grid, same floor) ====";
    if (!saveOccupancyGrid(other, other_path, labels)) return std::nullopt;
    if (!cv::imwrite(diff_path.string(), rtvm::comparisonImage(reference, other))) {
        std::cerr << "Could not write " << diff_path.string() << '\n';
        return std::nullopt;
    }

    std::cout << "\n==== Walls: reference ====";
    const auto ref_walls = saveWalls(reference, grid_path, labels);
    std::cout << "\n==== Walls: compared ====";
    const auto oth_walls = saveWalls(other, other_path, labels);
    cv::Mat both = wallCanvas(reference, labels);
    drawWalls(both, reference, ref_walls, cv::Scalar(0, 170, 0), false);    // green: reference
    drawWalls(both, reference, oth_walls, cv::Scalar(200, 0, 200), false);  // magenta: compared
    const std::filesystem::path both_path = withSuffix(grid_path, "_walls_compare");
    cv::imwrite(both_path.string(), both);

    const rtvm::GridComparison strict = rtvm::compareGrids(reference, other, 0);
    const rtvm::GridComparison near = rtvm::compareGrids(reference, other, 1);
    std::cout << "\n==== Comparison: compared map vs reference ====\n"
              << std::fixed << std::setprecision(3)
              << "Occupied cells: reference " << strict.occupied_reference << ", compared "
              << strict.occupied_other << ", both " << strict.occupied_both << '\n'
              << "IoU occupied (exact cells):    " << strict.occupied_iou << '\n'
              << "IoU free (exact cells):        " << strict.free_iou << "  (" << strict.free_both
              << " of " << strict.free_either << ")\n"
              << "Within 1 cell (5 cm): precision " << near.precision << ", recall "
              << near.recall << ", IoU " << near.tolerant_iou << '\n';
    if (labels) {
        std::cout << "Labels: " << strict.labels_agree << " of " << strict.labeled_both
                  << " cells labeled in both agree (" << std::setprecision(1)
                  << 100.0 * strict.label_agreement << "%)\n";
    }
    std::cout << std::setprecision(3) << "Max height: median |difference| "
              << strict.median_height_diff << " m over " << strict.height_cells
              << " cells occupied in both\n"
              << "Saved " << diff_path.string()
              << " (black both, red reference only, blue compared only, white free in both)\n";
    reportWallMatches(ref_walls, oth_walls);
    std::cout << "Saved " << both_path.string()
              << " (green: reference walls, magenta: compared walls)\n";
    return reference;
}

// For each label (and for people, who are left out of the map): the frames whose points voted
// most for cells that ended up with that label. Each image: the camera frame with the class's
// pixels tinted and the voting points dotted | the label map with those cells and the camera.
void saveLabelExamples(const rtvm::OccupancyGrid& grid, const Eigen::Isometry3d& world_to_floor,
                       const std::vector<ColoredPoint>& points,
                       const std::vector<std::size_t>& frame_starts,
                       const std::vector<Eigen::Vector3d>& cameras,
                       const std::vector<FrameInfo>& frames, const std::filesystem::path& dir,
                       int per_label = 3) {
    struct Kind {
        std::uint8_t voc_class;
        std::string name;
        std::optional<rtvm::CellLabel> label;   // nothing: people (not in the map)
    };
    const std::vector<Kind> kinds{
        {rtvm::voc::kChair, "chair", rtvm::CellLabel::kChair},
        {rtvm::voc::kDiningTable, "table", rtvm::CellLabel::kTable},
        {rtvm::voc::kPottedPlant, "plant", rtvm::CellLabel::kPlant},
        {rtvm::voc::kSofa, "sofa", rtvm::CellLabel::kSofa},
        {rtvm::voc::kTvMonitor, "monitor", rtvm::CellLabel::kMonitor},
        {rtvm::voc::kPerson, "person", std::nullopt},
    };
    constexpr int kMinPoints = 5;    // fewer voting points: not worth showing
    constexpr int kMinGap = 10;      // chosen frames at least this many used frames apart

    std::filesystem::create_directories(dir);
    const cv::Mat label_map = grid.toLabelImage();
    const int panel_h = 480;
    const double scale = static_cast<double>(panel_h) / grid.height();
    auto mapPixel = [&](rtvm::Cell c) {
        return cv::Point(static_cast<int>((c.x + 0.5) * scale),
                         static_cast<int>((grid.height() - 1 - c.y + 0.5) * scale));
    };

    std::cout << "\nLabel examples in " << dir.string() << ":\n";
    for (const Kind& kind : kinds) {
        const cv::Vec3b color = kind.label ? rtvm::labelColor(*kind.label) : cv::Vec3b(255, 0, 255);

        // Per frame: the points of this class that landed in a cell with this label.
        std::vector<std::vector<std::size_t>> voting(frames.size());
        for (std::size_t f = 0; f < frames.size(); ++f) {
            for (std::size_t i = frame_starts[f]; i < frame_starts[f + 1]; ++i) {
                const ColoredPoint& p = points[i];
                if (frames[f].classes.at<std::uint8_t>(p.v, p.u) != kind.voc_class) continue;
                if (kind.label) {
                    const Eigen::Vector3d q = world_to_floor * p.position;
                    const auto cell = grid.worldToCell(q.x(), q.y());
                    if (!cell || grid.label(*cell) != kind.label) continue;
                }
                voting[f].push_back(i);
            }
        }

        std::vector<std::size_t> order(frames.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return voting[a].size() > voting[b].size();
        });
        std::vector<std::size_t> chosen;
        for (std::size_t f : order) {
            if (static_cast<int>(chosen.size()) == per_label) break;
            if (static_cast<int>(voting[f].size()) < kMinPoints) break;
            const bool far_enough = std::all_of(chosen.begin(), chosen.end(), [&](std::size_t c) {
                return std::abs(static_cast<long>(c) - static_cast<long>(f)) >= kMinGap;
            });
            if (far_enough) chosen.push_back(f);
        }

        for (std::size_t n = 0; n < chosen.size(); ++n) {
            const std::size_t f = chosen[n];
            cv::Mat rgb = cv::imread(frames[f].rgb_path, cv::IMREAD_COLOR);
            if (rgb.empty()) continue;

            // Left: outline the class's pixels and mark the voting points with small dots, leaving
            // the object itself visible so the label can be judged.
            const cv::Mat mask = frames[f].classes == kind.voc_class;
            std::vector<std::vector<cv::Point>> contours;
            cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
            cv::drawContours(rgb, contours, -1, cv::Scalar(0, 0, 0), 4);   // dark halo
            cv::drawContours(rgb, contours, -1, cv::Scalar(color[0], color[1], color[2]), 2);
            for (std::size_t i : voting[f]) {
                cv::circle(rgb, cv::Point(points[i].u, points[i].v), 1,
                           cv::Scalar(color[0], color[1], color[2]), cv::FILLED);
            }
            if (rgb.rows != panel_h) {
                cv::resize(rgb, rgb, cv::Size(rgb.cols * panel_h / rgb.rows, panel_h));
            }

            // Right: the label map, the cells these points voted for, and the camera with a line
            // to them.
            cv::Mat map;
            cv::resize(label_map, map, cv::Size(static_cast<int>(grid.width() * scale), panel_h), 0,
                       0, cv::INTER_NEAREST);
            Eigen::Vector2d centroid = Eigen::Vector2d::Zero();
            int in_grid = 0;
            for (std::size_t i : voting[f]) {
                const Eigen::Vector3d q = world_to_floor * points[i].position;
                const auto cell = grid.worldToCell(q.x(), q.y());
                if (!cell) continue;
                cv::circle(map, mapPixel(*cell), 4, cv::Scalar(255, 0, 255), 1);   // magenta ring
                centroid += Eigen::Vector2d(cell->x, cell->y);
                ++in_grid;
            }
            const Eigen::Vector3d cam = world_to_floor * cameras[f];
            if (const auto cam_cell = grid.worldToCell(cam.x(), cam.y())) {
                const cv::Point cam_px = mapPixel(*cam_cell);
                if (in_grid > 0) {
                    centroid /= in_grid;
                    const rtvm::Cell target{static_cast<int>(centroid.x()),
                                            static_cast<int>(centroid.y())};
                    cv::line(map, cam_px, mapPixel(target), cv::Scalar(255, 0, 255), 1);
                }
                cv::circle(map, cam_px, 6, cv::Scalar(255, 0, 255), cv::FILLED);
            }

            cv::Mat canvas;
            cv::hconcat(rgb, map, canvas);
            cv::Mat caption(32, canvas.cols, CV_8UC3, cv::Scalar(30, 30, 30));
            std::ostringstream text;
            text << kind.name << "  |  frame " << std::fixed << std::setprecision(2)
                 << frames[f].timestamp << "  |  " << voting[f].size()
                 << (kind.label ? " points in " + kind.name + " cells" : " points on people");
            cv::putText(caption, text.str(), cv::Point(10, 22), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                        cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
            cv::vconcat(caption, canvas, canvas);

            const std::filesystem::path out =
                dir / (kind.name + "_" + std::to_string(n + 1) + ".png");
            cv::imwrite(out.string(), canvas);
            std::cout << "  " << out.filename().string() << ": " << text.str() << '\n';
        }
        if (chosen.empty()) std::cout << "  " << kind.name << ": no frame with enough points\n";
    }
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
    bool straighten = false;   // turn the map so the walls run along x and y
    std::filesystem::path grid_path;   // empty = no occupancy grid
    std::string model_path;            // empty = no segmentation
    std::filesystem::path examples_dir;   // empty = no label examples
    std::string compare_path;             // empty = no second map
    std::optional<Eigen::Vector4d> path_ends;   // x0 y0 x1 y1 from --path
    double robot_radius = 0.2;            // meters (a robot vacuum)
    std::string rrd_path;                 // empty = no Rerun recording
    bool use_gravity = false;             // --gravity: up from the accelerometer
    bool level = false;                   // --level: level the compared map with gravity
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool takes_value =
            arg == "--poses" || arg == "--depth-dir" || arg == "--out" || arg == "--every" ||
            arg == "--step" || arg == "--max-depth" || arg == "--grid" || arg == "--segment" ||
            arg == "--label-examples" || arg == "--compare-poses" ||
            arg == "--robot-radius" || arg == "--grid-scale" || arg == "--rrd";
        if (arg == "--path") {   // four values
            if (i + 4 >= argc) {
                printUsage(argv[0]);
                return 1;
            }
            path_ends = Eigen::Vector4d(std::stod(argv[i + 1]), std::stod(argv[i + 2]),
                                        std::stod(argv[i + 3]), std::stod(argv[i + 4]));
            i += 4;
            continue;
        }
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
        else if (arg == "--straighten") straighten = true;
        else if (arg == "--gravity") use_gravity = true;
        else if (arg == "--level") level = true;
        else if (arg == "--grid") grid_path = argv[++i];
        else if (arg == "--segment") model_path = argv[++i];
        else if (arg == "--label-examples") examples_dir = argv[++i];
        else if (arg == "--compare-poses") compare_path = argv[++i];
        else if (arg == "--robot-radius") robot_radius = std::stod(argv[++i]);
        else if (arg == "--grid-scale") g_grid_scale = std::stoi(argv[++i]);
        else if (arg == "--rrd") rrd_path = argv[++i];
        else positional.push_back(arg);
    }
    if (positional.size() != 2 || every < 1 || step < 1 || max_depth <= 0.0 ||
        (!examples_dir.empty() && (grid_path.empty() || model_path.empty())) ||
        (!compare_path.empty() && grid_path.empty()) || (!rrd_path.empty() && grid_path.empty()) ||
        (level && (!use_gravity || compare_path.empty())) ||
        robot_radius < 0.0 ||
        g_grid_scale < 1 || g_grid_scale > 20) {
        printUsage(argv[0]);
        return 1;
    }

#ifndef RTVM_WITH_RERUN
    if (!rrd_path.empty()) {
        std::cerr << "--rrd: built without Rerun (configure with -DRTVM_WITH_RERUN=ON)\n";
        return 1;
    }
#endif
    if (!depth_dir.empty() && !std::filesystem::is_directory(depth_dir)) {
        std::cerr << "Depth folder " << depth_dir << " does not exist\n";
        return 1;
    }

    const std::string dir = positional[0];
    const rtvm::PinholeCamera camera = rtvm::loadCameraFromYaml(positional[1]);
    // --gravity: the accelerometer, turned into camera axes with the yaml's R_cam_acc.
    std::unique_ptr<rtvm::GravitySource> gravity;
    if (use_gravity) {
        const std::optional<Eigen::Matrix3d> R_cam_acc =
            rtvm::loadAccelerometerRotation(positional[1]);
        if (!R_cam_acc) {
            std::cerr << "--gravity: " << positional[1] << " has no R_cam_acc\n";
            return 1;
        }
        auto accel = std::make_unique<rtvm::AccelerometerGravity>(
            rtvm::readTumAccelerometer(dir + "/accelerometer.txt"), *R_cam_acc);
        if (accel->keptSamples() == 0) {
            std::cerr << "--gravity: no usable accelerometer samples in " << dir << '\n';
            return 1;
        }
        std::cout << "Gravity: " << accel->keptSamples() << " accelerometer samples\n";
        gravity = std::move(accel);
    }
    // With --poses, groundtruth.txt is not read at all: the cloud comes from the RGB-D images
    // and the given poses only (e.g. SLAM's trajectory.txt, in SLAM's own frame).
    const auto frames = rtvm::associateTum(
        rtvm::readTumFileList(dir + "/rgb.txt"), rtvm::readTumFileList(dir + "/depth.txt"),
        poses_path.empty() ? rtvm::readTumGroundTruth(dir + "/groundtruth.txt")
                           : std::vector<rtvm::TimedPose>{});

    // Poses from a trajectory file (same format as groundtruth.txt), if given.
    std::vector<rtvm::TimedPose> trajectory;
    if (!poses_path.empty()) trajectory = rtvm::readTumGroundTruth(poses_path);
    std::vector<rtvm::TimedPose> compare_trajectory;
    if (!compare_path.empty()) {
        compare_trajectory = rtvm::readTumGroundTruth(compare_path);
        std::cout << "Compared poses: " << compare_path << '\n';
    }
    std::cout << "Poses: " << (poses_path.empty() ? "ground truth" : poses_path) << '\n'
              << "Depth: " << (depth_dir.empty() ? "sequence (Kinect)" : depth_dir) << '\n'
              << "Every " << every << " frames, every " << step << " pixels, depth up to "
              << max_depth << " m\n";

    // The segmenter (optional), and the kernel that enlarges person masks as in run_vo: the
    // model's edges are imprecise, and depth at a person's border is often the person.
    std::unique_ptr<rtvm::PersonSegmenter> segmenter;
    if (!model_path.empty()) {
        std::cout << "Segmenting with " << model_path << '\n';
        segmenter = std::make_unique<rtvm::PersonSegmenter>(model_path);
    }
    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(15, 15));
    double segment_seconds = 0.0;
    long person_points = 0;

    std::vector<FrameInfo> frame_infos;   // only filled for --label-examples
    std::optional<rtvm::DepthBackprojector> backproject;   // from the first image's size
    std::vector<ColoredPoint> points;
    Eigen::Vector3d up_sum = Eigen::Vector3d::Zero();   // sum of the cameras' up in the world
    std::vector<Eigen::Vector3d> gravity_ups;           // --gravity: each frame's up in the world
    std::vector<Eigen::Vector3d> compare_gravity_ups;   // the same with the compared poses
    std::vector<Eigen::Vector3d> cameras;       // each used frame's camera position (world)
    std::vector<std::size_t> frame_starts{0};   // frame f's points: [frame_starts[f], [f + 1])
    std::vector<Eigen::Vector3d> compare_positions;   // the same points with the compared poses
    std::vector<Eigen::Vector3d> compare_cameras;
    int no_compare_pose = 0;   // frames skipped because the compared poses have none
    int used_frames = 0;
    int missing_depth = 0;   // frames with a pose but no readable 16-bit depth image
    for (std::size_t i = 0; i < frames.size(); i += static_cast<std::size_t>(every)) {
        const rtvm::Frame& frame = frames[i];

        const std::optional<rtvm::Pose> pose =
            poses_path.empty() ? frame.ground_truth : closestPose(trajectory, frame.timestamp);
        if (!pose) continue;   // no pose for this frame (e.g. a ground-truth gap)
        // Comparing: use only frames both pose sets have, so the maps differ only in the poses.
        std::optional<rtvm::Pose> compare_pose;
        if (!compare_path.empty()) {
            compare_pose = closestPose(compare_trajectory, frame.timestamp);
            if (!compare_pose) {
                ++no_compare_pose;
                continue;
            }
        }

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
        if (!backproject) backproject.emplace(camera, depth.cols, depth.rows, step);

        // Class map: every pixel's VOC class, with person spread over the dilated person mask.
        // TUM depth is registered to RGB, so the depth pixel (u, v) has the class at (u, v).
        cv::Mat classes(color.size(), CV_8U, cv::Scalar(rtvm::voc::kBackground));
        if (segmenter) {
            const auto t0 = std::chrono::steady_clock::now();
            classes = segmenter->classify(color);
            segment_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (!examples_dir.empty()) {
                frame_infos.push_back(
                    {dir + "/" + frame.rgb_path, frame.timestamp, classes.clone()});
            }
            cv::Mat person = classes == rtvm::voc::kPerson;
            cv::dilate(person, person, kernel);
            classes.setTo(rtvm::voc::kPerson, person);
        }

        for (const rtvm::DensePoint& p : (*backproject)(depth, color, max_depth)) {
            const std::uint8_t voc_class = classes.at<std::uint8_t>(p.v, p.u);
            if (voc_class == rtvm::voc::kPerson) ++person_points;
            points.push_back({*pose * p.position, p.bgr, voc_class, p.u, p.v});
            if (compare_pose) compare_positions.push_back(*compare_pose * p.position);
        }
        up_sum += pose->rotation() * Eigen::Vector3d(0.0, -1.0, 0.0);   // camera y points down
        if (gravity) {
            if (const auto up = gravity->upInCamera(frame.timestamp)) {
                gravity_ups.push_back(pose->rotation() * *up);
                if (compare_pose) compare_gravity_ups.push_back(compare_pose->rotation() * *up);
            }
        }
        cameras.push_back(pose->translation());
        if (compare_pose) compare_cameras.push_back(compare_pose->translation());
        frame_starts.push_back(points.size());
        ++used_frames;
    }

    if (no_compare_pose > 0) {
        std::cerr << "Warning: " << no_compare_pose
                  << " frames skipped: no compared pose within 20 ms\n";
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
    if (segmenter) {
        std::cout << std::fixed << std::setprecision(1) << "Segmentation: "
                  << 1000.0 * segment_seconds / used_frames << " ms per frame, "
                  << person_points << " points on or near people (left out of the grid)\n";
    }

    if (floor || !grid_path.empty()) {
        std::vector<Eigen::Vector3d> positions;
        positions.reserve(points.size());
        std::vector<std::uint8_t> classes;
        classes.reserve(points.size());
        for (const ColoredPoint& p : points) {
            positions.push_back(p.position);
            classes.push_back(p.voc_class);
        }

        Eigen::Vector3d up_hint = up_sum / used_frames;
        double max_angle_deg = rtvm::FloorParams{}.max_angle_deg;
        if (gravity) {
            const std::optional<rtvm::WorldUp> up = rtvm::combineWorldUp(gravity_ups);
            if (!up) {
                std::cerr << "--gravity: no frame has accelerometer data\n";
                return 1;
            }
            std::cout << std::fixed << std::setprecision(4) << "\nGravity up: (" << up->up.x()
                      << ", " << up->up.y() << ", " << up->up.z() << ") from " << up->used
                      << " of " << up->total << " frames (" << used_frames - up->total
                      << " without data), spread " << std::setprecision(2) << up->spread_deg
                      << " deg; " << std::setprecision(2)
                      << std::acos(std::clamp(up->up.dot(up_hint.normalized()), -1.0, 1.0)) *
                             180.0 / EIGEN_PI
                      << " deg from the cameras' average up\n";
            up_hint = up->up;
            max_angle_deg = kGravityFloorAngleDeg;
            if (level) {
                const std::optional<rtvm::WorldUp> other = rtvm::combineWorldUp(compare_gravity_ups);
                if (!other) {
                    std::cerr << "--level: no compared frame has accelerometer data\n";
                    return 1;
                }
                const Eigen::Matrix3d R = rtvm::levelRotation(other->up, up->up);
                Eigen::Vector3d center = Eigen::Vector3d::Zero();
                for (const Eigen::Vector3d& c : compare_cameras) center += c;
                center /= static_cast<double>(compare_cameras.size());
                for (auto* v : {&compare_positions, &compare_cameras}) {
                    for (Eigen::Vector3d& p : *v) p = R * (p - center) + center;
                }
                std::cout << "Level: compared map turned by " << std::setprecision(2)
                          << Eigen::AngleAxisd(R).angle() * 180.0 / EIGEN_PI
                          << " deg (its gravity up onto the reference's)\n";
            }
        }
        const std::optional<rtvm::Plane> plane =
            fitAndPrintFloor(positions, up_hint, max_angle_deg);
        if (!plane) return 1;
        if (floor) printHeightHistogram(positions, *plane);
        if (!grid_path.empty()) {
            Eigen::Isometry3d world_to_floor = rtvm::floorFrame(*plane);
            if (straighten) {
                world_to_floor = straightenFloorFrame(positions, classes, frame_starts, cameras,
                                                      world_to_floor);
            }
            std::optional<rtvm::OccupancyGrid> built;
            if (compare_path.empty()) {
                built = buildOccupancyGrid(positions, classes, frame_starts, cameras,
                                           world_to_floor);
                if (!saveOccupancyGrid(*built, grid_path, segmenter != nullptr)) return 1;
                saveWalls(*built, grid_path, segmenter != nullptr);
            } else {
                built = compareMaps(positions, compare_positions, classes, frame_starts, cameras,
                                    compare_cameras, world_to_floor, grid_path,
                                    segmenter != nullptr);
                if (!built) return 1;
            }
            const rtvm::OccupancyGrid& grid = *built;
            const Eigen::Vector3d first_camera = world_to_floor * cameras.front();
            const Eigen::Vector2d start =
                path_ends ? Eigen::Vector2d(path_ends->x(), path_ends->y())
                          : Eigen::Vector2d(first_camera.x(), first_camera.y());
            std::optional<Eigen::Vector2d> goal;
            if (path_ends) goal = Eigen::Vector2d(path_ends->z(), path_ends->w());
            const PathResult planned =
                savePath(grid, grid_path, segmenter != nullptr, robot_radius, start, goal);
#ifdef RTVM_WITH_RERUN
            if (!rrd_path.empty()) {
                // Everything in the floor frame: the map lies on z = 0.
                rtvm::MapRecorder recorder(rrd_path);
                std::vector<Eigen::Vector3d> floor_points;
                std::vector<std::array<std::uint8_t, 3>> rgb;
                floor_points.reserve(points.size());
                rgb.reserve(points.size());
                for (const ColoredPoint& p : points) {
                    floor_points.push_back(world_to_floor * p.position);
                    rgb.push_back({p.bgr[2], p.bgr[1], p.bgr[0]});
                }
                recorder.logCloud(floor_points, rgb);
                recorder.logCameraPath(transformAll(cameras, world_to_floor));
                recorder.logGrid(grid, {}, planned.zone);
                recorder.logWalls(planned.walls);
                if (!planned.route.empty()) recorder.logPath(planned.route);
                if (planned.neck) {
                    recorder.logBottleneck(*planned.neck, planned.neck_radius, planned.neck_label);
                }
                recorder.logMapImage(planned.image);
                std::cout << "Saved " << rrd_path << " (Rerun recording of the map)\n";
            }
#else
            static_cast<void>(planned);
#endif
            if (!examples_dir.empty()) {
                saveLabelExamples(grid, world_to_floor, points, frame_starts, cameras,
                                  frame_infos, examples_dir);
            }
        }
    }
    return 0;
}
