#include "visualizer.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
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

// A pose as a Rerun transform (Rerun matrices are column-major: the three columns of R, one
// after the other).
rerun::Transform3D toTransform(const Pose& T) {
    const Eigen::Matrix3d R = T.rotation();
    const Eigen::Vector3d t = T.translation();
    std::array<float, 9> columns{};
    for (int c = 0; c < 3; ++c) {
        for (int r = 0; r < 3; ++r) {
            columns[3 * c + r] = static_cast<float>(R(r, c));
        }
    }
    return rerun::Transform3D::from_translation_mat3x3(
        {static_cast<float>(t.x()), static_cast<float>(t.y()), static_cast<float>(t.z())},
        rerun::components::TransformMat3x3(columns));
}

}  // namespace

struct Visualizer::Impl {
    rerun::RecordingStream rec{"rtvm"};
    PinholeCamera camera;
    bool pinhole_logged = false;   // the pinhole needs the image size, known at the first frame
    bool mask_classes_logged = false;
    std::size_t trajectory_points = 0;   // path length at the last logTrajectory()

    double image_scale;
    int jpeg_quality;

    // camera: already scaled to the logged image size.
    Impl(const PinholeCamera& cam, double scale, int quality)
        : camera(cam), image_scale(scale), jpeg_quality(quality) {}
};

Visualizer::Visualizer(const PinholeCamera& camera, const std::string& rrd_path,
                       const VizSettings& settings)
    : impl_(std::make_unique<Impl>(camera.scaled(settings.image_scale), settings.image_scale,
                                   settings.jpeg_quality)) {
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

void Visualizer::setStep(std::int64_t step) {
    impl_->rec.set_time_sequence("playback", step);
}

void Visualizer::logCameraPose(const Pose& T_wc) {
    impl_->rec.log("world/camera", toTransform(T_wc));
}

void Visualizer::logFrame(const cv::Mat& bgr, const Pose& T_wc) {
    logCameraPose(T_wc);
    logImage(bgr);
}

void Visualizer::logImage(const cv::Mat& full_bgr) {
    auto& rec = impl_->rec;
    // Downscale with area averaging (smooth, no aliasing). The pinhole was scaled to match.
    cv::Mat bgr = full_bgr;
    if (impl_->image_scale != 1.0) {
        cv::resize(full_bgr, bgr, cv::Size(), impl_->image_scale, impl_->image_scale,
                   cv::INTER_AREA);
    }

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
    cv::imencode(".jpg", bgr, jpeg, {cv::IMWRITE_JPEG_QUALITY, impl_->jpeg_quality});
    rec.log("world/camera/image",
            rerun::EncodedImage::from_bytes(std::move(jpeg), rerun::components::MediaType::jpeg()));
}

void Visualizer::logTrajectory(const std::vector<Eigen::Vector3d>& positions, bool all_segments) {
    // Segment k: points k*S .. (k+1)*S, so neighbors share an end point and the line is joined.
    // Re-logging the whole path each frame would cost O(frames^2) bytes (fr2/desk: ~10 MB).
    constexpr std::size_t S = 100;
    const std::size_t n = positions.size();
    if (n < 2) return;
    const std::size_t last = (n - 2) / S;   // the segment holding the newest point
    std::size_t first = 0;                  // the first segment that changed
    if (!all_segments && impl_->trajectory_points >= 2) {
        first = std::min(last, (impl_->trajectory_points - 2) / S);
    }
    for (std::size_t k = first; k <= last; ++k) {
        const std::vector<Eigen::Vector3d> segment(positions.begin() + k * S,
                                                   positions.begin() + std::min(n, (k + 1) * S + 1));
        impl_->rec.log("world/trajectory/" + std::to_string(k),
                       rerun::LineStrips3D(rerun::components::LineStrip3D(toRerun(segment)))
                           .with_colors(rerun::Color(40, 110, 255))
                           .with_radii(0.005f));
    }
    impl_->trajectory_points = n;
}

void Visualizer::logGroundTruth(const std::vector<Eigen::Vector3d>& positions) {
    impl_->rec.log_static("world/ground_truth",
                          rerun::LineStrips3D(rerun::components::LineStrip3D(toRerun(positions)))
                              .with_colors(rerun::Color(150, 150, 150))
                              .with_radii(0.004f));
}

void Visualizer::logDensePatch(int k, const std::vector<Eigen::Vector3f>& points,
                               const std::vector<std::array<std::uint8_t, 3>>& colors) {
    std::vector<rerun::Position3D> positions;
    std::vector<rerun::Color> rgb;
    positions.reserve(points.size());
    rgb.reserve(colors.size());
    for (const Eigen::Vector3f& p : points) positions.emplace_back(p.x(), p.y(), p.z());
    for (const auto& c : colors) rgb.emplace_back(c[0], c[1], c[2]);
    impl_->rec.log("world/dense/kf_" + std::to_string(k) + "/points",
                   rerun::Points3D(positions).with_colors(rgb).with_radii({0.006f}));
}

void Visualizer::logDensePose(int k, const Pose& T_wk) {
    impl_->rec.log("world/dense/kf_" + std::to_string(k), toTransform(T_wk));
}

}  // namespace rtvm

namespace rtvm {

void Visualizer::logKeypoints(const FrameKeypoints& full_keypoints) {
    const FrameKeypoints keypoints = scaled(full_keypoints, impl_->image_scale);
    std::vector<rerun::Position2D> positions;
    std::vector<rerun::Color> colors;
    positions.reserve(keypoints.pixels.size());
    colors.reserve(keypoints.pixels.size());
    for (std::size_t i = 0; i < keypoints.pixels.size(); ++i) {
        positions.emplace_back(keypoints.pixels[i].x, keypoints.pixels[i].y);
        switch (keypoints.roles[i]) {
            case KeypointRole::Inlier:    colors.emplace_back(40, 220, 60);   break;
            case KeypointRole::Outlier:   colors.emplace_back(240, 40, 40);   break;
            case KeypointRole::Unmatched: colors.emplace_back(170, 170, 170); break;
        }
    }
    // Radius in pixels: points under a pinhole live in the image's 2D space. Scaled with the
    // image, so the dots look the same size on a half-size image.
    const float radius = 2.5f * static_cast<float>(impl_->image_scale);
    impl_->rec.log("world/camera/image/keypoints",
                   rerun::Points2D(positions).with_colors(colors).with_radii({radius}));
}

void Visualizer::logPersonMask(const cv::Mat& full_mask) {
    // Nearest neighbor: a pixel keeps one class id instead of a blend of two.
    cv::Mat mask = full_mask;
    if (impl_->image_scale != 1.0) {
        cv::resize(full_mask, mask, cv::Size(), impl_->image_scale, impl_->image_scale,
                   cv::INTER_NEAREST);
    }
    constexpr std::uint8_t kPersonClass = 15;   // Pascal VOC id, as the segmenter uses
    if (!impl_->mask_classes_logged) {
        // Class id -> name and color. Background must be listed too (fully transparent),
        // otherwise the viewer gives it a color of its own.
        impl_->rec.log_static(
            "world/camera/image/mask",
            rerun::AnnotationContext({
                rerun::AnnotationInfo(0, "background", rerun::Rgba32(0, 0, 0, 0)),
                rerun::AnnotationInfo(kPersonClass, "person", rerun::Rgba32(255, 0, 200, 140)),
            }));
        impl_->mask_classes_logged = true;
    }
    cv::Mat classes(mask.size(), CV_8U, cv::Scalar(0));
    classes.setTo(kPersonClass, mask);   // continuous, so its data can be passed as one block
    const std::vector<std::uint8_t> pixels(classes.datastart, classes.dataend);
    impl_->rec.log("world/camera/image/mask",
                   rerun::SegmentationImage(rerun::Collection<std::uint8_t>(pixels),
                                            {static_cast<std::uint32_t>(classes.cols),
                                             static_cast<std::uint32_t>(classes.rows)}));
}

void Visualizer::logScalar(const std::string& name, double value) {
    impl_->rec.log("plots/" + name, rerun::Scalars(value));
}

void Visualizer::logEvent(const std::string& text, Level level) {
    const rerun::TextLogLevel rerun_level = level == Level::Error     ? rerun::TextLogLevel::Error
                                            : level == Level::Warning ? rerun::TextLogLevel::Warning
                                                                      : rerun::TextLogLevel::Info;
    impl_->rec.log("events", rerun::TextLog(text).with_level(rerun_level));
}

void Visualizer::logTrajectoryBefore(const std::vector<Eigen::Vector3d>& positions) {
    impl_->rec.log("world/trajectory_before",
                   rerun::LineStrips3D(rerun::components::LineStrip3D(toRerun(positions)))
                       .with_colors(rerun::Color(150, 180, 235))   // a light, faded blue
                       .with_radii(0.003f));
}

void Visualizer::logKeyframes(const std::vector<Pose>& T_wk) {
    constexpr double kArrowLength = 0.08;   // meters
    std::vector<rerun::Position3D> positions;
    std::vector<rerun::Vector3D> directions;
    positions.reserve(T_wk.size());
    directions.reserve(T_wk.size());
    for (const Pose& T : T_wk) {
        const Eigen::Vector3d p = T.translation();
        const Eigen::Vector3d d = kArrowLength * T.rotation().col(2);   // camera z: viewing direction
        positions.emplace_back(static_cast<float>(p.x()), static_cast<float>(p.y()),
                               static_cast<float>(p.z()));
        directions.emplace_back(static_cast<float>(d.x()), static_cast<float>(d.y()),
                                static_cast<float>(d.z()));
    }
    const rerun::Color color(255, 140, 0);   // orange
    impl_->rec.log("world/keyframes",
                   rerun::Points3D(positions).with_colors(color).with_radii({0.008f}));
    impl_->rec.log("world/keyframes/directions",
                   rerun::Arrows3D::from_vectors(directions)
                       .with_origins(positions)
                       .with_colors(color)
                       .with_radii({0.002f}));
}

void Visualizer::logMap(const std::vector<Eigen::Vector3d>& points,
                        const std::vector<std::array<std::uint8_t, 3>>& colors) {
    std::vector<rerun::Position3D> positions;
    std::vector<rerun::Color> rgb;
    positions.reserve(points.size());
    rgb.reserve(colors.size());
    for (const Eigen::Vector3d& p : points) {
        positions.emplace_back(static_cast<float>(p.x()), static_cast<float>(p.y()),
                               static_cast<float>(p.z()));
    }
    for (const auto& c : colors) rgb.emplace_back(c[0], c[1], c[2]);
    impl_->rec.log("world/map", rerun::Points3D(positions).with_colors(rgb).with_radii({0.004f}));
}

void Visualizer::logLoops(const std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>>& loops) {
    std::vector<rerun::components::LineStrip3D> strips;
    strips.reserve(loops.size());
    for (const auto& [a, b] : loops) {
        strips.emplace_back(toRerun({a, b}));
    }
    impl_->rec.log("world/loops",
                   rerun::LineStrips3D(strips).with_colors(rerun::Color(255, 220, 0)).with_radii(
                       0.004f));
}

}  // namespace rtvm
