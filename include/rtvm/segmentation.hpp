#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace rtvm {

// Prepare a BGR image for the model: BGR -> RGB, scaled to 0-1, ImageNet normalization.
// Returns planar CHW values: all red, then all green, then all blue.
std::vector<float> toModelInput(const cv::Mat& bgr);

// Pascal VOC class ids, as the model outputs them (0 = background).
namespace voc {
constexpr std::uint8_t kBackground = 0;
constexpr std::uint8_t kChair = 9;
constexpr std::uint8_t kDiningTable = 11;
constexpr std::uint8_t kPerson = 15;
constexpr std::uint8_t kPottedPlant = 16;
constexpr std::uint8_t kSofa = 18;
constexpr std::uint8_t kTvMonitor = 20;
}  // namespace voc

// Turn the model's raw output (classes x height x width) into a class map:
// CV_8U, each pixel = the class with the highest score (ties: the lowest id). classes <= 256.
cv::Mat classMapFromLogits(const float* logits, int classes, int height, int width);

// Turn the model's raw output (classes x height x width) into a mask:
// CV_8U, 255 where person_class has the highest score, 0 elsewhere.
cv::Mat personMaskFromLogits(const float* logits, int classes, int height, int width,
                             int person_class = 15);

// Finds people in an image with a segmentation network (DeepLabV3 + MobileNetV3, ONNX).
class PersonSegmenter {
public:
    // Loads the model. use_coreml: run on Apple's Core ML. num_threads: CPU threads ONNX Runtime
    // may use inside one inference (intra-op), 0 = its default (one per physical core).
    // Throws std::runtime_error if the file doesn't exist.
    explicit PersonSegmenter(const std::string& model_path, bool use_coreml = false,
                             int num_threads = 0);
    ~PersonSegmenter();

    // Returns a CV_8U class map of the image's size: each pixel's Pascal VOC class (0-20).
    cv::Mat classify(const cv::Mat& bgr);

    // Returns a CV_8U mask of the image's size: 255 on people, 0 elsewhere.
    cv::Mat segment(const cv::Mat& bgr);

private:
    struct Impl;                    // holds the ONNX Runtime objects, defined in the .cpp
    std::unique_ptr<Impl> impl_;
};

}  // namespace rtvm
