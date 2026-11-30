#include "visualizer.hpp"

#include <array>
#include <cstdint>
#include <utility>

#include <opencv2/imgcodecs.hpp>
#include <rerun.hpp>

namespace rtvm {

namespace {

std::vector<rerun::datatypes::Vec3D> toRerun(const std::vector<Eigen::Vector3d>& positions) {
    std::vector<rerun::datatypes::Vec3D> points;
    points.reserve(positions.size());
    for (const Eigen::Vector3d& p : positions) {
        points.push_back({static_cast<float>(p.x()), static_cast<float>(p.y()),
                          static_cast<float>(p.z())});
    }
    return points;
}

}  // namespace

struct Visualizer::Impl {
    rerun::RecordingStream rec{"rtvm"};
    PinholeCamera camera;
    bool pinhole_logged = false;   // the pinhole needs the image size, known at the first frame

    explicit Impl(const PinholeCamera& cam) : camera(cam) {}
};

Visualizer::Visualizer(const PinholeCamera& camera, const std::string& rrd_path)
    : impl_(std::make_unique<Impl>(camera)) {
    if (rrd_path.empty()) {
        impl_->rec.spawn().exit_on_failure();
    } else {
        impl_->rec.save(rrd_path).exit_on_failure();
    }
    // Static: true at every time, so the world stays Z-up while scrubbing.
    impl_->rec.log_static("world", rerun::ViewCoordinates::RIGHT_HAND_Z_UP);
}

Visualizer::~Visualizer() = default;

void Visualizer::setFrame(int index, double timestamp) {
    impl_->rec.set_time_sequence("frame", index);
    impl_->rec.set_time_timestamp_secs_since_epoch("time", timestamp);   // TUM: Unix time
}

void Visualizer::logFrame(const cv::Mat& bgr, const Pose& T_wc) {
    auto& rec = impl_->rec;

    // Rerun matrices are column-major: the three columns of R, one after the other.
    const Eigen::Matrix3d R = T_wc.rotation();
    const Eigen::Vector3d t = T_wc.translation();
    std::array<float, 9> columns{};
    for (int c = 0; c < 3; ++c) {
        for (int r = 0; r < 3; ++r) {
            columns[3 * c + r] = static_cast<float>(R(r, c));
        }
    }
    rec.log("world/camera",
            rerun::Transform3D::from_translation_mat3x3(
                {static_cast<float>(t.x()), static_cast<float>(t.y()), static_cast<float>(t.z())},
                rerun::components::TransformMat3x3(columns)));

    if (!impl_->pinhole_logged) {
        // K in column-major order: [fx 0 0 | 0 fy 0 | cx cy 1]. camera_xyz = RDF: OpenCV's
        // x right, y down, z forward (without it the frustum would point backwards).
        const PinholeCamera& cam = impl_->camera;
        const std::array<float, 9> K{static_cast<float>(cam.fx), 0.0f, 0.0f,
                                     0.0f, static_cast<float>(cam.fy), 0.0f,
                                     static_cast<float>(cam.cx), static_cast<float>(cam.cy), 1.0f};
        rec.log_static("world/camera/image",
                       rerun::Pinhole(rerun::components::PinholeProjection(K))
                           .with_resolution(static_cast<float>(bgr.cols),
                                            static_cast<float>(bgr.rows))
                           .with_camera_xyz(rerun::components::ViewCoordinates::RDF)
                           .with_image_plane_distance(0.2f));   // frustum depth in meters
        impl_->pinhole_logged = true;
    }

    // JPEG instead of raw pixels: ~50 KB per frame instead of ~900 KB. The viewer decodes it
    // (JPEG keeps the channel order right: imencode expects BGR, the viewer shows RGB).
    std::vector<std::uint8_t> jpeg;
    cv::imencode(".jpg", bgr, jpeg, {cv::IMWRITE_JPEG_QUALITY, 85});
    rec.log("world/camera/image",
            rerun::EncodedImage::from_bytes(std::move(jpeg), rerun::components::MediaType::jpeg()));
}

void Visualizer::logTrajectory(const std::vector<Eigen::Vector3d>& positions) {
    impl_->rec.log("world/trajectory",
                   rerun::LineStrips3D(rerun::components::LineStrip3D(toRerun(positions)))
                       .with_colors(rerun::Color(40, 110, 255))
                       .with_radii(0.005f));
}

void Visualizer::logGroundTruth(const std::vector<Eigen::Vector3d>& positions) {
    impl_->rec.log_static("world/ground_truth",
                          rerun::LineStrips3D(rerun::components::LineStrip3D(toRerun(positions)))
                              .with_colors(rerun::Color(150, 150, 150))
                              .with_radii(0.004f));
}

void Visualizer::logCloud(const std::vector<Eigen::Vector3f>& points,
                          const std::vector<std::array<std::uint8_t, 3>>& colors) {
    std::vector<rerun::Position3D> positions;
    std::vector<rerun::Color> rgb;
    positions.reserve(points.size());
    rgb.reserve(colors.size());
    for (const Eigen::Vector3f& p : points) positions.emplace_back(p.x(), p.y(), p.z());
    for (const auto& c : colors) rgb.emplace_back(c[0], c[1], c[2]);
    impl_->rec.log_static("world/cloud",
                          rerun::Points3D(positions).with_colors(rgb).with_radii({0.005f}));
}

}  // namespace rtvm
