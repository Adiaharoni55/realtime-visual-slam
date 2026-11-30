#include "map_recorder.hpp"

#include <algorithm>
#include <utility>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rerun.hpp>

namespace rtvm {

namespace {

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

void MapRecorder::logGrid(const OccupancyGrid& grid, const GridParams& params) {
    const double res = grid.resolution();
    const Eigen::Vector2d o = grid.origin();
    const float x0 = static_cast<float>(o.x());
    const float y0 = static_cast<float>(o.y());
    const float x1 = static_cast<float>(o.x() + grid.width() * res);
    const float y1 = static_cast<float>(o.y() + grid.height() * res);

    // The label map as a texture on a quad at z = 0. toLabelImage has +y up (row 0 = the
    // largest y), so the image's top-left corner goes to (x0, y1). Enlarged 4x with nearest
    // neighbor, so the viewer's texture filtering doesn't blur the cells together.
    cv::Mat bgr;
    cv::resize(grid.toLabelImage(params), bgr, cv::Size(), 4.0, 4.0, cv::INTER_NEAREST);
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    const auto w = static_cast<std::uint32_t>(rgb.cols);
    const auto h = static_cast<std::uint32_t>(rgb.rows);
    const std::vector<std::uint8_t> pixels(rgb.datastart, rgb.dataend);
    impl_->rec.log_static(
        "world/floor_map",
        rerun::Mesh3D({{x0, y1, 0.0f}, {x1, y1, 0.0f}, {x1, y0, 0.0f}, {x0, y0, 0.0f}})
            .with_vertex_texcoords({{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}})
            .with_triangle_indices({{0, 2, 1}, {0, 3, 2}})
            .with_albedo_texture_buffer(rerun::components::ImageBuffer(
                rerun::Collection<std::uint8_t>(pixels)))
            .with_albedo_texture_format(rerun::components::ImageFormat(
                {w, h}, rerun::datatypes::ColorModel::RGB, rerun::datatypes::ChannelDatatype::U8)));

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
            const cv::Vec3b c = labelColor(*label);   // BGR; unlabeled obstacles are black
            if (*label == CellLabel::kObstacle) {
                colors.emplace_back(110, 110, 110);   // gray reads better than black in 3D
            } else {
                colors.emplace_back(c[2], c[1], c[0]);
            }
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
    for (const WallSegment& wall : walls) {
        const float ax = static_cast<float>(wall.a.x()), ay = static_cast<float>(wall.a.y());
        const float bx = static_cast<float>(wall.b.x()), by = static_cast<float>(wall.b.y());
        outlines.emplace_back(std::vector<rerun::datatypes::Vec3D>{
            {ax, ay, 0.0f}, {bx, by, 0.0f}, {bx, by, h}, {ax, ay, h}, {ax, ay, 0.0f}});
    }
    impl_->rec.log_static("world/walls", rerun::LineStrips3D(outlines)
                                             .with_colors(rerun::Color(0, 160, 160))
                                             .with_radii(0.01f));
}

void MapRecorder::logPath(const std::vector<Eigen::Vector2d>& route) {
    std::vector<rerun::datatypes::Vec3D> line;
    line.reserve(route.size());
    for (const Eigen::Vector2d& p : route) {
        line.push_back({static_cast<float>(p.x()), static_cast<float>(p.y()), 0.03f});
    }
    impl_->rec.log_static("world/path",
                          rerun::LineStrips3D(rerun::components::LineStrip3D(line))
                              .with_colors(rerun::Color(0, 170, 0))
                              .with_radii(0.02f));
}

void MapRecorder::logMapImage(const cv::Mat& bgr) {
    // PNG: lossless (thin lines and text stay sharp) and small for a mostly flat image.
    std::vector<std::uint8_t> png;
    cv::imencode(".png", bgr, png);
    impl_->rec.log_static("map", rerun::EncodedImage::from_bytes(
                                     std::move(png), rerun::components::MediaType::png()));
}

}  // namespace rtvm
