#include <gtest/gtest.h>

#include <cmath>
#include "rtvm/pose.hpp"

// TUM quaternion (0, 0, 0, 1) means "no rotation": the pose is just a shift to (1, 2, 3).
TEST(PoseTest, PoseFromTumWithoutRotation) {
    // 1. Call: position (1, 2, 3), quaternion qx=0 qy=0 qz=0 qw=1
    rtvm::Pose pose = rtvm::poseFromTum(1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0);

    // 2. Check: rotation is the identity matrix, position is (1, 2, 3)
    EXPECT_TRUE(pose.linear().isApprox(Eigen::Matrix3d::Identity()));
    EXPECT_NEAR(pose.translation().x(), 1.0, 1e-9);
    EXPECT_NEAR(pose.translation().y(), 2.0, 1e-9);
    EXPECT_NEAR(pose.translation().z(), 3.0, 1e-9);
}

TEST(PoseTest, RelativePoseOfPureShift) {
    // a at origin - no rotation
    rtvm::Pose a = rtvm::poseFromTum(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0);

    // b moved 1 m along x, no rotation.
    rtvm::Pose b = rtvm::poseFromTum(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0);

    // Calculate motion
    rtvm::Pose motion = rtvm::relativePose(a, b);
    
    // Check: rotation is the identity matrix and translation is (1, 0, 0)
    EXPECT_TRUE(motion.linear().isApprox(Eigen::Matrix3d::Identity()));
    EXPECT_NEAR(motion.translation().x(), 1.0, 1e-9);
    EXPECT_NEAR(motion.translation().y(), 0.0, 1e-9);
    EXPECT_NEAR(motion.translation().z(), 0.0, 1e-9);

}

TEST(PoseTest, PoseFromTumRotatesCorrectly){
    // Make a pose of 90° around Z in TUM format: position (0, 0, 0), quaternion qx=0, qy=0, qz=0.70710678, qw=0.70710678
    rtvm::Pose pose = rtvm::poseFromTum(0.0, 0.0, 0.0, 0.0, 0.0, 0.70710678, 0.70710678);
    Eigen::Vector3d result = pose.linear() * Eigen::Vector3d(1, 0, 0);
    EXPECT_NEAR(result.x(), 0.0, 1e-9);
    EXPECT_NEAR(result.y(), 1.0, 1e-9);
    EXPECT_NEAR(result.z(), 0.0, 1e-9);
}

// followKeyframe: the current pose keeps its pose relative to the keyframe when the keyframe moves.

TEST(PoseTest, FollowKeyframeThatDidNotMove) {
    const rtvm::Pose kf = rtvm::poseFromTum(1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 0.9);
    const rtvm::Pose cur = rtvm::poseFromTum(1.5, 2.0, 2.0, 0.0, 0.3, 0.1, 0.95);
    const rtvm::Pose result = rtvm::followKeyframe(kf, kf, cur);
    EXPECT_TRUE(result.isApprox(cur, 1e-12));
}

TEST(PoseTest, FollowKeyframeThatMovedByATranslation) {
    // The keyframe shifts by t (no rotation): the current pose shifts by the same t.
    const rtvm::Pose kf_old = rtvm::poseFromTum(1.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.95);
    rtvm::Pose kf_new = kf_old;
    const Eigen::Vector3d t(0.1, -0.2, 0.05);
    kf_new.translation() += t;
    const rtvm::Pose cur_old = rtvm::poseFromTum(2.0, 1.0, 0.5, 0.1, 0.0, 0.0, 0.99);

    const rtvm::Pose cur_new = rtvm::followKeyframe(kf_old, kf_new, cur_old);
    EXPECT_TRUE(cur_new.linear().isApprox(cur_old.linear(), 1e-12));
    EXPECT_TRUE(cur_new.translation().isApprox(cur_old.translation() + t, 1e-12));
}

TEST(PoseTest, FollowKeyframeThatRotated) {
    // The keyframe at (1, 0, 0) turns 90 degrees about z; the current camera is 1 m in front
    // of it along x, at (2, 0, 0). It swings around the keyframe to (1, 1, 0) and turns too.
    const rtvm::Pose kf_old = rtvm::poseFromTum(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    const double s = std::sqrt(0.5);
    const rtvm::Pose kf_new = rtvm::poseFromTum(1.0, 0.0, 0.0, 0.0, 0.0, s, s);   // 90 deg about z
    const rtvm::Pose cur_old = rtvm::poseFromTum(2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0);

    const rtvm::Pose cur_new = rtvm::followKeyframe(kf_old, kf_new, cur_old);
    EXPECT_TRUE(cur_new.translation().isApprox(Eigen::Vector3d(1.0, 1.0, 0.0), 1e-12));
    EXPECT_TRUE(cur_new.linear().isApprox(kf_new.linear(), 1e-12));
    // Unchanged relative to the keyframe.
    EXPECT_TRUE(rtvm::relativePose(kf_new, cur_new)
                    .isApprox(rtvm::relativePose(kf_old, cur_old), 1e-12));
}

TEST(PoseTest, FollowKeyframeIsExactWhenTheFrameIsTheKeyframe) {
    const rtvm::Pose kf_old = rtvm::poseFromTum(1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 0.9);
    const rtvm::Pose kf_new = rtvm::poseFromTum(1.1, 2.0, 3.0, 0.1, 0.2, 0.3, 0.9);
    EXPECT_EQ(rtvm::followKeyframe(kf_old, kf_new, kf_old).matrix(), kf_new.matrix());
}

TEST(PoseTest, MovedPosesFindsOnlyChangesAboveTheThresholds) {
    const rtvm::Pose a = rtvm::Pose::Identity();
    rtvm::Pose shifted = a;
    shifted.translation() = Eigen::Vector3d(0.0005, 0.0, 0.0);   // 0.5 mm: below 1 mm
    rtvm::Pose moved = a;
    moved.translation() = Eigen::Vector3d(0.0, 0.002, 0.0);      // 2 mm
    rtvm::Pose turned = a;
    turned.linear() = Eigen::AngleAxisd(0.2 * EIGEN_PI / 180.0, Eigen::Vector3d::UnitZ())
                          .toRotationMatrix();                   // 0.2 degrees
    const std::vector<rtvm::Pose> shown = {a, a, a, a};
    const std::vector<rtvm::Pose> now = {a, shifted, moved, turned, a};   // the last: new
    EXPECT_EQ(rtvm::movedPoses(shown, now, 0.001, 0.1), (std::vector<int>{2, 3, 4}));
}
