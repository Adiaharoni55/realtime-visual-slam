#include <gtest/gtest.h>

#include "rtvm/local_map.hpp"

namespace {

const rtvm::PinholeCamera kCamera(500.0, 500.0, 320.0, 240.0);

// A 1x32 descriptor with all bytes = value, and the first `flipped` bits flipped
// (Hamming distance to makeDescriptor(value, 0) = flipped).
cv::Mat makeDescriptor(unsigned char value, int flipped = 0) {
    cv::Mat d(1, 32, CV_8U, cv::Scalar(value));
    for (int b = 0; b < flipped; ++b) d.at<unsigned char>(0, b / 8) ^= (1u << (b % 8));
    return d;
}

// Keypoint descriptors stacked into one matrix (one row each).
cv::Mat stack(const std::vector<cv::Mat>& rows) {
    cv::Mat m;
    cv::vconcat(rows, m);
    return m;
}

// The world point the camera at the origin sees at pixel (u, v), depth z.
Eigen::Vector3d at(double u, double v, double z) {
    return kCamera.backproject(Eigen::Vector2d(u, v), z);
}

}  // namespace

// Hand-built map: point A seen by 0, 1, 2; point B by 1, 2; point C by 2, 3.
// Weights: 0-1 = 1, 0-2 = 1, 1-2 = 2, 2-3 = 1.
TEST(CovisibilityTest, WeightsCountSharedPoints) {
    rtvm::CovisibilityGraph g;
    g.addObservation(0, {});            // A created in 0
    g.addObservation(1, {0});           // A seen again in 1
    g.addObservation(2, {0, 1});        // A in 2
    g.addObservation(1, {});            // B created in 1
    g.addObservation(2, {1});           // B in 2
    g.addObservation(2, {});            // C created in 2
    g.addObservation(3, {2});           // C in 3

    EXPECT_EQ(g.weight(0, 1), 1);
    EXPECT_EQ(g.weight(1, 2), 2);
    EXPECT_EQ(g.weight(2, 1), 2);       // symmetric
    EXPECT_EQ(g.weight(0, 3), 0);

    const auto cov = g.covisibleKeyframes(2);   // sorted: most shared first, then by id
    ASSERT_EQ(cov.size(), 3u);
    EXPECT_EQ(cov[0], std::make_pair(1, 2));
    EXPECT_EQ(cov[1], std::make_pair(0, 1));
    EXPECT_EQ(cov[2], std::make_pair(3, 1));
    EXPECT_EQ(g.covisibleKeyframes(2, 2).size(), 1u);   // min_shared filters

    g.removeObservation(2, {0, 1});     // A's observation in 2 removed
    EXPECT_EQ(g.weight(1, 2), 1);
    EXPECT_EQ(g.weight(0, 2), 0);
    EXPECT_EQ(g.covisibleKeyframes(0).size(), 1u);      // the 0-2 edge is gone
}

TEST(LocalMapTest, SelectsCurrentCovisibleAndRecentOnce) {
    rtvm::CovisibilityGraph g;
    for (int i = 0; i < 4; ++i) g.addObservation(5, {1});   // 5-1: 4 shared
    for (int i = 0; i < 2; ++i) g.addObservation(5, {2});   // 5-2: 2 shared
    g.addObservation(5, {3});                               // 5-3: 1 shared
    // current 5, the 2 most covisible (1, 2), the 3 newest of 8 (7, 6, 5: 5 already in).
    const std::vector<int> ids = rtvm::selectLocalKeyframes(g, 5, 2, 3, 8);
    EXPECT_EQ(ids, (std::vector<int>{5, 1, 2, 7, 6}));
}

TEST(LocalMapTest, BaWindowIsNewestCovisibleAndRecentWithoutTheFirstTwo) {
    rtvm::CovisibilityGraph g;
    for (int i = 0; i < 5; ++i) g.addObservation(9, {0});   // 9-0: 5 shared (most)
    for (int i = 0; i < 4; ++i) g.addObservation(9, {1});   // 9-1: 4
    for (int i = 0; i < 3; ++i) g.addObservation(9, {4});   // 9-4: 3
    for (int i = 0; i < 2; ++i) g.addObservation(9, {6});   // 9-6: 2
    // newest 9, the 3 most covisible (0, 1, 4), the 2 newest (9, 8); 0 and 1 never free.
    EXPECT_EQ(rtvm::selectBaWindow(g, 3, 2, 10), (std::vector<int>{4, 8, 9}));
    // Asking for more covisible keyframes than there are: all of them, sorted.
    EXPECT_EQ(rtvm::selectBaWindow(g, 10, 1, 10), (std::vector<int>{4, 6, 9}));
    // Only keyframes 0 and 1 exist: nothing may move.
    EXPECT_TRUE(rtvm::selectBaWindow(rtvm::CovisibilityGraph{}, 3, 2, 2).empty());
}

TEST(LocalMapTest, PointProjectsWhereExpected) {
    rtvm::Pose pose = rtvm::Pose::Identity();
    pose.translation() = Eigen::Vector3d(0.1, 0.0, 0.0);    // camera moved 10 cm right
    const std::vector<rtvm::LocalMapPoint> points = {
        {7, Eigen::Vector3d(0.1, 0.0, 2.0), makeDescriptor(1)},    // straight ahead
        {8, Eigen::Vector3d(0.0, 0.0, -1.0), makeDescriptor(1)},   // behind: skipped
        {9, Eigen::Vector3d(5.0, 0.0, 1.0), makeDescriptor(1)},    // far right: outside
    };
    const auto projected = rtvm::projectMapPoints(points, pose, kCamera, 640, 480);
    ASSERT_EQ(projected.size(), 1u);
    EXPECT_EQ(projected[0].index, 0);
    EXPECT_NEAR(projected[0].pixel.x(), 320.0, 1e-9);
    EXPECT_NEAR(projected[0].pixel.y(), 240.0, 1e-9);
    EXPECT_NEAR(projected[0].depth, 2.0, 1e-9);
}

TEST(LocalMapTest, MatchesOnlyInsideTheWindow) {
    const std::vector<rtvm::LocalMapPoint> points = {{0, at(100, 100, 2), makeDescriptor(1)}};
    const auto projected =
        rtvm::projectMapPoints(points, rtvm::Pose::Identity(), kCamera, 640, 480);
    // Same descriptor 5 px away -> matched; 20 px away -> not searched.
    auto near = rtvm::matchByProjection(projected, points, {{105, 100}},
                                        stack({makeDescriptor(1)}));
    ASSERT_EQ(near.size(), 1u);
    EXPECT_EQ(near[0].keypoint, 0);
    EXPECT_EQ(near[0].distance, 0);
    EXPECT_TRUE(rtvm::matchByProjection(projected, points, {{120, 100}},
                                        stack({makeDescriptor(1)})).empty());
    // Inside, but too different (Hamming 60 >= 50) -> not matched.
    EXPECT_TRUE(rtvm::matchByProjection(projected, points, {{101, 100}},
                                        stack({makeDescriptor(1, 60)})).empty());
    // Skipped keypoint -> not matched.
    EXPECT_TRUE(rtvm::matchByProjection(projected, points, {{101, 100}},
                                        stack({makeDescriptor(1)}), {}, {true}).empty());
}

TEST(LocalMapTest, KeypointNeverGetsTwoPoints) {
    // Two points project 2 px apart; one keypoint between them. The closer descriptor wins.
    const std::vector<rtvm::LocalMapPoint> points = {
        {0, at(200, 200, 2), makeDescriptor(1, 10)},
        {1, at(202, 200, 2), makeDescriptor(1, 3)},
    };
    const auto projected =
        rtvm::projectMapPoints(points, rtvm::Pose::Identity(), kCamera, 640, 480);
    const auto matches = rtvm::matchByProjection(projected, points, {{201, 200}},
                                                 stack({makeDescriptor(1)}));
    ASSERT_EQ(matches.size(), 1u);
    EXPECT_EQ(matches[0].point, 1);
    EXPECT_EQ(matches[0].distance, 3);
}

TEST(LocalMapTest, PointGetsAtMostOneMatchAndNeedsAClearWinner) {
    const std::vector<rtvm::LocalMapPoint> points = {{0, at(300, 300, 2), makeDescriptor(1)}};
    const auto projected =
        rtvm::projectMapPoints(points, rtvm::Pose::Identity(), kCamera, 640, 480);
    // Two keypoints in the window: distance 2 and 20 -> one match, the closer one.
    auto matches = rtvm::matchByProjection(projected, points, {{298, 300}, {303, 300}},
                                           stack({makeDescriptor(1, 20), makeDescriptor(1, 2)}));
    ASSERT_EQ(matches.size(), 1u);
    EXPECT_EQ(matches[0].keypoint, 1);
    // Distance 10 and 11: not clearly better (10 >= 0.8 * 11) -> no match.
    matches = rtvm::matchByProjection(projected, points, {{298, 300}, {303, 300}},
                                      stack({makeDescriptor(1, 10), makeDescriptor(1, 11)}));
    EXPECT_TRUE(matches.empty());
}
