#include <gtest/gtest.h>

#include "rtvm/dense.hpp"

namespace {

const rtvm::PinholeCamera kCamera(500.0, 500.0, 320.0, 240.0);

// A 640x480 depth image at `meters` everywhere (TUM: 5000 = 1 m) and a gray color image.
cv::Mat flatDepth(double meters) {
    return cv::Mat(480, 640, CV_16U, cv::Scalar(static_cast<int>(meters * 5000.0)));
}
cv::Mat grayColor() { return cv::Mat(480, 640, CV_8UC3, cv::Scalar(100, 150, 200)); }

}  // namespace

TEST(DenseTest, FlatDepthGivesAFlatPatchAtThatDistance) {
    const rtvm::DepthBackprojector backproject(kCamera, 640, 480, 8);
    const auto points = backproject(flatDepth(2.0), grayColor(), 4.0);
    ASSERT_EQ(points.size(), static_cast<std::size_t>((640 / 8) * (480 / 8)));
    for (const rtvm::DensePoint& p : points) {
        EXPECT_DOUBLE_EQ(p.position.z(), 2.0);
        EXPECT_NEAR(p.position.x(), (p.u - 320.0) * 2.0 / 500.0, 1e-9);   // no distortion
        EXPECT_NEAR(p.position.y(), (p.v - 240.0) * 2.0 / 500.0, 1e-9);
        EXPECT_EQ(p.bgr, cv::Vec3b(100, 150, 200));
    }
}

TEST(DenseTest, SkipsMissingTooFarAndMaskedPixels) {
    cv::Mat depth = flatDepth(1.0);
    depth(cv::Rect(0, 0, 320, 480)).setTo(0);                      // left half: no depth
    depth(cv::Rect(320, 0, 320, 240)).setTo(5.0 * 5000.0);         // top right: beyond 4 m
    cv::Mat mask(480, 640, CV_8U, cv::Scalar(0));
    mask(cv::Rect(320, 240, 160, 240)).setTo(255);                 // bottom right, left part
    const rtvm::DepthBackprojector backproject(kCamera, 640, 480, 8);
    const auto points = backproject(depth, grayColor(), 4.0, mask);
    ASSERT_EQ(points.size(), static_cast<std::size_t>((160 / 8) * (240 / 8)));
    for (const rtvm::DensePoint& p : points) {
        EXPECT_GE(p.u, 480);   // only the unmasked bottom-right quarter is left
        EXPECT_GE(p.v, 240);
        EXPECT_DOUBLE_EQ(p.position.z(), 1.0);
    }
}

TEST(DenseTest, RejectsImagesOfAnotherSize) {
    const rtvm::DepthBackprojector backproject(kCamera, 640, 480, 8);
    EXPECT_THROW(backproject(cv::Mat(240, 320, CV_16U, cv::Scalar(5000)),
                             cv::Mat(240, 320, CV_8UC3), 4.0),
                 std::invalid_argument);
}
