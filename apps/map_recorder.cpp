#include "map_recorder.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rerun.hpp>

namespace rtvm {

namespace {

// A label's color for 3D. Unlabeled obstacles (black in the 2D map) are a dark blue-gray: it
// reads as "obstacle" in 3D and lets the furniture colors stand out.
rerun::Color labelRgb(CellLabel label) {
    if (label == CellLabel::kObstacle) return {75, 85, 105};
    const cv::Vec3b c = labelColor(label);   // BGR
    return {c[2], c[1], c[0]};
}

rerun::Position3D toRerun(const Eigen::Vector3d& p) {
    return {static_cast<float>(p.x()), static_cast<float>(p.y()), static_cast<float>(p.z())};
}

}  // namespace

struct MapRecorder::Impl {
    rerun::RecordingStream rec{"rtvm"};
};

MapRecorder::MapRecorder(const std::string& rrd_path) : impl_(std::make_unique<Impl>()) {
    if (rrd_path.empty()) {
        impl_->rec.spawn().exit_on_failure();
    } else {
        impl_->rec.save(rrd_path).exit_on_failure();
    }
    impl_->rec.log_static("world", rerun::ViewCoordinates::RIGHT_HAND_Z_UP);
}

MapRecorder::~MapRecorder() = default;

void MapRecorder::logCloud(const std::vector<Eigen::Vector3d>& points,
                           const std::vector<std::array<std::uint8_t, 3>>& rgb) {
    std::vector<rerun::Position3D> positions;
    std::vector<rerun::Color> colors;
    positions.reserve(points.size());
    colors.reserve(rgb.size());
    for (const Eigen::Vector3d& p : points) positions.push_back(toRerun(p));
    for (const auto& c : rgb) colors.emplace_back(c[0], c[1], c[2]);
    impl_->rec.log_static("world/cloud",
                          rerun::Points3D(positions).with_colors(colors).with_radii({0.006f}));
}

void MapRecorder::logCameraPath(const std::vector<Eigen::Vector3d>& cameras) {
    std::vector<rerun::datatypes::Vec3D> line;
    line.reserve(cameras.size());
    for (const Eigen::Vector3d& p : cameras) {
        line.push_back({static_cast<float>(p.x()), static_cast<float>(p.y()),
                        static_cast<float>(p.z())});
    }
    impl_->rec.log_static("world/cameras",
                          rerun::LineStrips3D(rerun::components::LineStrip3D(line))
                              .with_colors(rerun::Color(40, 110, 255))
                              .with_radii(0.008f));
}

void MapRecorder::logGrid(const OccupancyGrid& grid, const GridParams& params,
                          const cv::Mat& zone) {
    const double res = grid.resolution();
    const Eigen::Vector2d o = grid.origin();
    const float x0 = static_cast<float>(o.x());
    const float y0 = static_cast<float>(o.y());

    // The floor: one colored square per seen cell. Unknown cells are left out (not drawn gray),
    // so the room's real shape shows instead of a rectangle around the whole grid. Free cells
    // are off-white (white would vanish against the viewer's background), the robot's no-go
    // zone light orange, occupied cells their label color (under the boxes).
    std::vector<rerun::Position3D> vertices;
    std::vector<rerun::Color> vertex_colors;
    std::vector<rerun::datatypes::UVec3D> triangles;
    for (int y = 0; y < grid.height(); ++y) {
        for (int x = 0; x < grid.width(); ++x) {
            const Cell cell{x, y};
            const float l = grid.logOdds(cell);
            if (std::abs(l) < 0.1f) continue;   // unknown
            rerun::Color color(236, 236, 230);
            if (l >= 0.1f) {
                const std::optional<CellLabel> label = grid.label(cell, params);
                color = label ? labelRgb(*label) : rerun::Color(75, 85, 105);
            } else if (!zone.empty() && zone.at<std::uint8_t>(y, x) != 0) {
                color = rerun::Color(255, 215, 170);
            }
            const float ax = x0 + static_cast<float>(x * res);
            const float ay = y0 + static_cast<float>(y * res);
            const float bx = ax + static_cast<float>(res);
            const float by = ay + static_cast<float>(res);
            const auto first = static_cast<std::uint32_t>(vertices.size());
            vertices.insert(vertices.end(), {{ax, ay, 0.0f}, {bx, ay, 0.0f}, {bx, by, 0.0f},
                                             {ax, by, 0.0f}});
            vertex_colors.insert(vertex_colors.end(), 4, color);
            triangles.push_back({first, first + 1, first + 2});
            triangles.push_back({first, first + 2, first + 3});
        }
    }
    impl_->rec.log_static("world/floor_map", rerun::Mesh3D(vertices)
                                                 .with_vertex_colors(vertex_colors)
                                                 .with_triangle_indices(triangles));

    // Heights: one box per occupied cell with a max height, from the floor up to it, capped at
    // kMaxBox: walls and tall shelves reach ~2.5 m and would wall the room in; capped, they're a
    // low rim you can look over, while desks (~0.75 m) and chairs still rise out of the floor.
    constexpr float kMaxBox = 1.2f;
    std::vector<rerun::Position3D> centers;
    std::vector<rerun::HalfSize3D> half_sizes;
    std::vector<rerun::Color> colors;
    const float half = static_cast<float>(0.5 * res);
    for (int y = 0; y < grid.height(); ++y) {
        for (int x = 0; x < grid.width(); ++x) {
            const Cell cell{x, y};
            const std::optional<CellLabel> label = grid.label(cell, params);
            const std::optional<float> top = grid.maxHeight(cell);
            if (!label || !top || *top <= 0.0f) continue;
            const float box = std::min(*top, kMaxBox);
            centers.emplace_back(x0 + static_cast<float>((x + 0.5) * res),
                                 y0 + static_cast<float>((y + 0.5) * res), 0.5f * box);
            half_sizes.emplace_back(half, half, 0.5f * box);
            colors.push_back(labelRgb(*label));
        }
    }
    impl_->rec.log_static("world/heights", rerun::Boxes3D::from_centers_and_half_sizes(
                                               centers, half_sizes)
                                               .with_colors(colors)
                                               .with_fill_mode(rerun::FillMode::Solid));
}

void MapRecorder::logWalls(const std::vector<WallSegment>& walls, double height) {
    std::vector<rerun::components::LineStrip3D> outlines;
    const float h = static_cast<float>(height);
    constexpr float kLift = 0.02f;   // bottom edge just above the floor mesh (no z-fighting)
    for (const WallSegment& wall : walls) {
        const float ax = static_cast<float>(wall.a.x()), ay = static_cast<float>(wall.a.y());
        const float bx = static_cast<float>(wall.b.x()), by = static_cast<float>(wall.b.y());
        outlines.emplace_back(std::vector<rerun::datatypes::Vec3D>{
            {ax, ay, kLift}, {bx, by, kLift}, {bx, by, h}, {ax, ay, h}, {ax, ay, kLift}});
    }
    impl_->rec.log_static("world/walls", rerun::LineStrips3D(outlines)
                                             .with_colors(rerun::Color(0, 160, 160))
                                             .with_radii(0.01f));
}

void MapRecorder::logPath(const std::vector<Eigen::Vector2d>& route) {
    std::vector<rerun::datatypes::Vec3D> line;
    line.reserve(route.size());
    for (const Eigen::Vector2d& p : route) {
        // 5 cm up: on the floor's height it flickers against the floor mesh (z-fighting).
        line.push_back({static_cast<float>(p.x()), static_cast<float>(p.y()), 0.05f});
    }
    impl_->rec.log_static("world/path",
                          rerun::LineStrips3D(rerun::components::LineStrip3D(line))
                              .with_colors(rerun::Color(0, 170, 0))
                              .with_radii(0.02f));
}

void MapRecorder::logBottleneck(const Eigen::Vector2d& center, double radius,
                                const std::string& label) {
    constexpr int kSegments = 48;
    constexpr float kZ = 0.06f;   // just above the path
    std::vector<rerun::datatypes::Vec3D> ring;
    for (int i = 0; i <= kSegments; ++i) {
        const double a = 2.0 * EIGEN_PI * i / kSegments;
        ring.push_back({static_cast<float>(center.x() + radius * std::cos(a)),
                        static_cast<float>(center.y() + radius * std::sin(a)), kZ});
    }
    const rerun::Color magenta(200, 0, 200);
    impl_->rec.log_static("world/bottleneck",
                          rerun::LineStrips3D(rerun::components::LineStrip3D(ring))
                              .with_colors(magenta)
                              .with_radii(0.012f));
    impl_->rec.log_static("world/bottleneck/label",
                          rerun::Points3D({{static_cast<float>(center.x()),
                                            static_cast<float>(center.y()), kZ}})
                              .with_colors(magenta)
                              .with_radii({0.02f})
                              .with_labels({label}));
}

void MapRecorder::logMapImage(const cv::Mat& bgr) {
    // PNG: lossless (thin lines and text stay sharp) and small for a mostly flat image.
    std::vector<std::uint8_t> png;
    cv::imencode(".png", bgr, png);
    impl_->rec.log_static("map", rerun::EncodedImage::from_bytes(
                                     std::move(png), rerun::components::MediaType::png()));
}

}  // namespace rtvm
