#include <algorithm>

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include "rtvm/pose.hpp"
#include "rtvm/visual_odometry.hpp"

namespace {

// A pose rotated by angle_deg around axis, then shifted by t.
rtvm::Pose makePose(const Eigen::Vector3d& t, const Eigen::Vector3d& axis, double angle_deg) {
    rtvm::Pose pose = rtvm::Pose::Identity();
    pose.linear() = Eigen::AngleAxisd(angle_deg * EIGEN_PI / 180.0, axis.normalized()).toRotationMatrix();
    pose.translation() = t;
    return pose;
}

// Odometry's prediction in all tests: not the identity, so the check must compare the two poses,
// not just look at the measured one.
const rtvm::Pose kPredicted = makePose({0.5, -0.2, 1.0}, {0, 1, 0}, 30.0);

// The measured loop = the prediction, off by a known disagreement.
rtvm::Pose measuredWith(const rtvm::Pose& disagreement) { return kPredicted * disagreement; }

}  // namespace

// PnP and odometry agree exactly -> accepted, even with no path in between.
TEST(LoopConsistencyTest, IdenticalPoseIsAccepted) {
    EXPECT_TRUE(rtvm::loopConsistentWithOdometry(kPredicted, kPredicted, 0.0, rtvm::VoParams{}));
}

// The false loop 74 -> 106 on structure_texture_far: 2.37 m and 46.6° off after ~2 m of path
// (limits there: 0.4 m and 16°) -> rejected.
TEST(LoopConsistencyTest, FalseLoopFromRepeatingTextureIsRejected) {
    const rtvm::Pose measured = measuredWith(makePose({2.37, 0.0, 0.0}, {0.3, 1, 0.2}, 46.6));
    EXPECT_FALSE(rtvm::loopConsistentWithOdometry(kPredicted, measured, 2.0, rtvm::VoParams{}));
}

// fr2/desk: after an 18 m loop, odometry has drifted 30 cm and ~7° (limits: 2.0 m and 64°) -> accepted.
TEST(LoopConsistencyTest, DriftAfterLongLoopIsAccepted) {
    const rtvm::Pose measured = measuredWith(makePose({0.2, 0.1, 0.2}, {0, 0, 1}, 7.0));   // 0.30 m
    EXPECT_TRUE(rtvm::loopConsistentWithOdometry(kPredicted, measured, 18.0, rtvm::VoParams{}));
}

// The tolerance grows with the path: the same 30 cm is too much right after the old keyframe.
TEST(LoopConsistencyTest, SameDriftAfterShortPathIsRejected) {
    const rtvm::Pose measured = measuredWith(makePose({0.2, 0.1, 0.2}, {0, 0, 1}, 7.0));
    EXPECT_FALSE(rtvm::loopConsistentWithOdometry(kPredicted, measured, 0.5, rtvm::VoParams{}));
}

// Translation and rotation are checked separately: either one alone can reject a loop.
TEST(LoopConsistencyTest, RotationAloneCanReject) {
    const rtvm::Pose measured = measuredWith(makePose({0.05, 0.0, 0.0}, {1, 0, 0}, 25.0));
    EXPECT_FALSE(rtvm::loopConsistentWithOdometry(kPredicted, measured, 2.0, rtvm::VoParams{}));
}

TEST(LoopConsistencyTest, TranslationAloneCanReject) {
    const rtvm::Pose measured = measuredWith(makePose({0.6, 0.0, 0.0}, {1, 0, 0}, 1.0));
    EXPECT_FALSE(rtvm::loopConsistentWithOdometry(kPredicted, measured, 2.0, rtvm::VoParams{}));
}

namespace {

// A textured image (blurred noise: lots of ORB corners) and a flat wall 1 m away.
cv::Mat texturedImage() {
    cv::Mat image(480, 640, CV_8U);
    cv::RNG rng(7);
    rng.fill(image, cv::RNG::UNIFORM, 0, 256);
    cv::GaussianBlur(image, image, cv::Size(5, 5), 1.5);
    return image;
}

cv::Mat flatDepth() { return cv::Mat(480, 640, CV_16U, cv::Scalar(5000)); }   // TUM: 5000 = 1 m

}  // namespace

// The keypoint record describes the last frame and agrees with its stats.
TEST(VisualOdometryKeypointsTest, RolesMatchStats) {
    rtvm::VisualOdometry vo(rtvm::PinholeCamera(525.0, 525.0, 319.5, 239.5));
    const cv::Mat gray = texturedImage();
    const cv::Mat depth = flatDepth();

    // First frame: nothing to match against yet.
    vo.track(gray, depth);
    const rtvm::FrameKeypoints& first = vo.lastKeypoints();
    ASSERT_FALSE(first.pixels.empty());
    ASSERT_EQ(first.roles.size(), first.pixels.size());
    for (rtvm::KeypointRole role : first.roles) EXPECT_EQ(role, rtvm::KeypointRole::Unmatched);

    // Same image again: matched against the keyframe, the inliers are the ones PnP counted.
    vo.track(gray, depth);
    const rtvm::FrameKeypoints& second = vo.lastKeypoints();
    const rtvm::TrackStats& stats = vo.lastStats();
    ASSERT_TRUE(stats.success);
    ASSERT_EQ(second.roles.size(), second.pixels.size());
    const auto count = [&](rtvm::KeypointRole role) {
        return static_cast<int>(std::count(second.roles.begin(), second.roles.end(), role));
    };
    EXPECT_EQ(count(rtvm::KeypointRole::Inlier), stats.inliers);
    EXPECT_EQ(count(rtvm::KeypointRole::Inlier) + count(rtvm::KeypointRole::Outlier), stats.matches);
    EXPECT_GE(stats.inliers, 20);
}

// The map view and the trajectory from a graph copy are read-only views of the same state.
TEST(VisualOdometryKeypointsTest, MapPointsAndTrajectoryFromGraphCopy) {
    rtvm::VisualOdometry vo(rtvm::PinholeCamera(525.0, 525.0, 319.5, 239.5));
    const cv::Mat gray = texturedImage();
    vo.track(gray, flatDepth());
    vo.track(gray, flatDepth());

    // The first keyframe creates a point for every keypoint with depth (the whole wall).
    const std::vector<rtvm::MapPointView> map = vo.mapPoints();
    ASSERT_FALSE(map.empty());
    for (const rtvm::MapPointView& mp : map) {
        EXPECT_EQ(mp.first_keyframe, 0);
        EXPECT_GE(mp.observations, 1);
        EXPECT_NEAR(mp.position.z(), 1.0, 1e-6);   // on the wall, 1 m in front of camera 0
        EXPECT_GE(mp.first_pixel.x, 0.0f);
        EXPECT_LT(mp.first_pixel.x, 640.0f);
    }

    // An unchanged copy of the graph gives exactly trajectory().
    const std::vector<rtvm::Pose> direct = vo.trajectory();
    const std::vector<rtvm::Pose> from_copy = vo.trajectory(rtvm::PoseGraph(vo.graph()));
    ASSERT_EQ(direct.size(), from_copy.size());
    for (std::size_t i = 0; i < direct.size(); ++i) {
        EXPECT_TRUE(direct[i].isApprox(from_copy[i]));
    }
    EXPECT_THROW(vo.trajectory(rtvm::PoseGraph()), std::invalid_argument);
}

// Keypoints for a half-size image: coordinates halved, roles unchanged.
TEST(VisualOdometryKeypointsTest, ScaledKeypointsAreHalved) {
    rtvm::FrameKeypoints keypoints;
    keypoints.pixels = {{100.0f, 50.0f}, {639.0f, 479.0f}};
    keypoints.roles = {rtvm::KeypointRole::Inlier, rtvm::KeypointRole::Outlier};

    const rtvm::FrameKeypoints half = rtvm::scaled(keypoints, 0.5);
    ASSERT_EQ(half.pixels.size(), 2u);
    EXPECT_FLOAT_EQ(half.pixels[0].x, 50.0f);
    EXPECT_FLOAT_EQ(half.pixels[0].y, 25.0f);
    EXPECT_FLOAT_EQ(half.pixels[1].x, 319.5f);
    EXPECT_FLOAT_EQ(half.pixels[1].y, 239.5f);
    EXPECT_EQ(half.roles, keypoints.roles);
}
