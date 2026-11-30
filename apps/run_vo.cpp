#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "rtvm/camera.hpp"
#include "rtvm/tum_dataset.hpp"
#include "rtvm/visual_odometry.hpp"
#include "rtvm/segmentation.hpp"

#ifdef RTVM_WITH_RERUN
#include "ply_reader.hpp"
#include "visualizer.hpp"
#endif

namespace {

void printUsage(const char* program) {
    std::cerr << "Usage: " << program
              << " <TUM folder> <camera yaml>"
              << " [max_translation_m] [max_rotation_deg] [min_inliers]"
              << " [--vocab <file>] [--ba]"
              << " [--mask <model.onnx>] [--start <frame>] [--viz] [--rrd <file>] [--cloud <file.ply>]\n";
}

}  // namespace

int main(int argc, char** argv) {
    // Split the arguments: "--vocab <file>", "--mask <file>", "--start <frame>", "--rrd <file>",
    // "--cloud <file>", "--ba" and "--viz" are named (anywhere), all others are positional, in order.
    std::vector<std::string> positional;
    std::string vocab_path;   // empty = no loop detection
    std::string mask_path;    // empty = no masking
    bool local_ba = false;    // --ba: local bundle adjustment after each keyframe
    int start_frame = 0;      // --start: skip the frames before this one (for repeated runs)
    bool viz = false;         // --viz: show the run live in the Rerun viewer
    std::string rrd_path;     // --rrd: save the run as a Rerun recording instead
    std::string cloud_path;   // --cloud: with --viz/--rrd, show this PLY (world frame) as backdrop
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--vocab") {
            if (i + 1 >= argc) {   // no file after --vocab
                printUsage(argv[0]);
                return 1;
            }
            vocab_path = argv[++i];   // ++i: the path is consumed here, not as a positional
        } else if (arg == "--mask") {
            if (i + 1 >= argc) {   // no file after --mask
                printUsage(argv[0]);
                return 1;
            }
            mask_path = argv[++i];
        } else if (arg == "--start") {
            if (i + 1 >= argc) {   // no frame after --start
                printUsage(argv[0]);
                return 1;
            }
            start_frame = std::stoi(argv[++i]);
        } else if (arg == "--rrd") {
            if (i + 1 >= argc) {   // no file after --rrd
                printUsage(argv[0]);
                return 1;
            }
            rrd_path = argv[++i];
        } else if (arg == "--cloud") {
            if (i + 1 >= argc) {   // no file after --cloud
                printUsage(argv[0]);
                return 1;
            }
            cloud_path = argv[++i];
        } else if (arg == "--ba") {
            local_ba = true;          // a flag: no value follows
        } else if (arg == "--viz") {
            viz = true;
        } else {
            positional.push_back(arg);
        }
    }

    // 2 required arguments + up to 3 optional ones.
    if (positional.size() < 2 || positional.size() > 5) {
        printUsage(argv[0]);
        return 1;
    }
    if (!vocab_path.empty() && !std::filesystem::exists(vocab_path)) {
        std::cerr << "Vocabulary not found: " << vocab_path << '\n';
        return 1;
    }

    if (!mask_path.empty() && !std::filesystem::exists(mask_path)) {
        std::cerr << "Mask not found: " << mask_path << '\n';
        return 1;
    }
    if (!cloud_path.empty() && !std::filesystem::exists(cloud_path)) {
        std::cerr << "Cloud not found: " << cloud_path << '\n';
        return 1;
    }
#ifndef RTVM_WITH_RERUN
    if (viz || !rrd_path.empty() || !cloud_path.empty()) {
        std::cerr << "--viz / --rrd / --cloud: built without Rerun (configure with -DRTVM_WITH_RERUN=ON)\n";
        return 1;
    }
#endif

    const std::filesystem::path output_dir = "output";
    std::filesystem::create_directories(output_dir);

    std::string dir = positional[0];
    rtvm::PinholeCamera camera = rtvm::loadCameraFromYaml(positional[1]);

    // Optional thresholds: use the given value if it's there, otherwise the default.
    rtvm::VoParams params;   // starts with the defaults from the struct
    if (positional.size() > 2) params.max_translation  = std::stod(positional[2]);
    if (positional.size() > 3) params.max_rotation_deg = std::stod(positional[3]);
    if (positional.size() > 4) params.min_inliers      = std::stoi(positional[4]);
    params.local_ba = local_ba;

    std::cout << "Keyframe thresholds: " << params.max_translation << " m, "
              << params.max_rotation_deg << " deg, " << params.min_inliers << " inliers\n";
    std::cout << "Local BA: "
              << (params.local_ba ? "on (window " + std::to_string(params.ba_window) + ")" : "off")
              << '\n';

    auto frames = rtvm::associateTum(rtvm::readTumFileList(dir + "/rgb.txt"),
                                     rtvm::readTumFileList(dir + "/depth.txt"),
                                     rtvm::readTumGroundTruth(dir + "/groundtruth.txt"));
    // A later start gives different keyframes on almost the same data: repeated runs with
    // start 0..4 show how much the results vary by chance.
    if (start_frame < 0 || start_frame >= static_cast<int>(frames.size())) {
        std::cerr << "Start frame " << start_frame << " is outside the sequence (" << frames.size()
                  << " frames)\n";
        return 1;
    }
    frames.erase(frames.begin(), frames.begin() + start_frame);
    std::cout << "Start frame: " << start_frame << '\n';
    std::cout << "Frames: " << frames.size() << '\n';

    rtvm::VisualOdometry vo(camera, params);
    if (!vocab_path.empty()) {
        std::cout << "Loading vocabulary " << vocab_path << "...\n";
        vo.enableLoopDetection(vocab_path);
    }

    std::vector<rtvm::TimedPose> trajectory;
    std::ofstream csv(output_dir / "stats.csv");
    if (!csv) {
        std::cerr << "Could not open " << (output_dir / "stats.csv") << '\n';
        return 1;
    }
    // The person segmenter (optional) and the kernel that enlarges its mask: the model's edges
    // are imprecise, and keypoints right at a person's border are the most likely to be wrong.
    std::unique_ptr<rtvm::PersonSegmenter> segmenter;
    if (!mask_path.empty()) {
        std::cout << "Masking people with " << mask_path << '\n';
        segmenter = std::make_unique<rtvm::PersonSegmenter>(mask_path);
    }
    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(15, 15));

#ifdef RTVM_WITH_RERUN
    // The viewer (optional). VO poses are relative to the first frame; the viewer's world is
    // the ground-truth frame (Z up), so VO is anchored at the first frame that has a true pose
    // (in some sequences, e.g. fr3/walking_xyz, ground truth starts a few frames late; those
    // first frames aren't shown). Without any ground truth, only turn the camera axes
    // (x right, y down, z forward) to Z up, from frame 0.
    std::unique_ptr<rtvm::Visualizer> visualizer;
    rtvm::Pose T_world_vo = rtvm::Pose::Identity();   // VO's frame (first camera) -> world
    bool anchored = false;                            // T_world_vo known yet?
    std::vector<Eigen::Vector3d> viz_positions;   // estimated path so far, in the world frame
    double viz_seconds = 0.0;                     // time spent logging (part of the time per frame)
    if (viz || !rrd_path.empty()) {
        if (!rrd_path.empty()) {
            std::cout << "Saving Rerun recording to " << rrd_path << '\n';
        }
        visualizer = std::make_unique<rtvm::Visualizer>(camera, rrd_path);
        std::vector<Eigen::Vector3d> truth;
        for (const rtvm::Frame& f : frames) {
            if (f.ground_truth) truth.push_back(f.ground_truth->translation());
        }
        if (!truth.empty()) {
            visualizer->logGroundTruth(truth);
        } else {
            Eigen::Matrix3d R;   // columns: where the camera's x, y, z axes point in the world
            R << 1, 0,  0,
                 0, 0,  1,
                 0, -1, 0;
            T_world_vo.linear() = R;
            anchored = true;
        }
        if (!cloud_path.empty()) {
            const rtvm::ColoredCloud cloud = rtvm::readPly(cloud_path);
            visualizer->logCloud(cloud.points, cloud.colors);
            std::cout << "Cloud: " << cloud.points.size() << " points from " << cloud_path << '\n';
        }
        viz_positions.reserve(frames.size());
    }
#endif

    csv << std::fixed << std::setprecision(6);
    csv << "timestamp,matches,inliers,success,new_keyframe,loop_candidate,loop_score,loop_inliers,loop_accepted,rejected,masked,loop_inconsistent\n";

    auto start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < frames.size(); ++i) {
        cv::Mat gray = cv::imread(dir + "/" + frames[i].rgb_path, cv::IMREAD_GRAYSCALE);
        cv::Mat depth = cv::imread(dir + "/" + frames[i].depth_path, cv::IMREAD_UNCHANGED);

        // The color image, only if something needs it (masking or the viewer).
        cv::Mat color;
        bool need_color = static_cast<bool>(segmenter);
#ifdef RTVM_WITH_RERUN
        need_color = need_color || visualizer;
#endif
        if (need_color) {
            color = cv::imread(dir + "/" + frames[i].rgb_path, cv::IMREAD_COLOR);
        }

        // Processing time of this frame: masking + tracking (not loading or visualization).
        const auto frame_start = std::chrono::steady_clock::now();
        cv::Mat static_mask;   // empty = features everywhere
        cv::Mat person;        // 255 = masked person (dilated), empty without --mask
        double masked = 0.0;   // fraction of the image that is masked
        if (segmenter) {
            person = segmenter->segment(color);               // 255 = person
            cv::dilate(person, person, kernel);               // cover the edges too
            static_mask = 255 - person;                       // 255 = static background
            masked = 1.0 - static_cast<double>(cv::countNonZero(static_mask)) / static_mask.total();
        }
        rtvm::Pose pose = vo.track(gray, depth, static_mask);
        const double frame_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - frame_start).count();

        const auto& s = vo.lastStats();
        double timestamp = frames[i].timestamp;
        csv << timestamp        << ','
            << s.matches        << ','
            << s.inliers        << ','
            << s.success        << ','
            << s.new_keyframe   << ','
            << s.loop_candidate << ','
            << s.loop_score     << ','
            << s.loop_inliers   << ','
            << s.loop_accepted  << ','
            << s.rejected       << ','
            << masked           << ','
            << s.loop_inconsistent << '\n';

        trajectory.push_back({timestamp, pose});

#ifdef RTVM_WITH_RERUN
        if (visualizer && !anchored && frames[i].ground_truth) {
            // This frame's VO pose lands exactly on its true pose: world <- camera <- VO frame.
            T_world_vo = *frames[i].ground_truth * pose.inverse();
            anchored = true;
        }
        if (visualizer && anchored) {
            const auto viz_start = std::chrono::steady_clock::now();
            const rtvm::Pose T_wc = T_world_vo * pose;
            viz_positions.push_back(T_wc.translation());
            visualizer->setFrame(static_cast<int>(i) + start_frame, timestamp);
            visualizer->logFrame(color, T_wc);
            visualizer->logTrajectory(viz_positions);
            visualizer->logKeypoints(vo.lastKeypoints());
            if (!person.empty()) visualizer->logPersonMask(person);

            visualizer->logScalar("inliers", s.inliers);
            visualizer->logScalar("frame_ms", frame_ms);
            if (frames[i].ground_truth) {
                // Both in the world frame, VO anchored at the first true pose (see above).
                const double error_m =
                    (T_wc.translation() - frames[i].ground_truth->translation()).norm();
                visualizer->logScalar("position_error_cm", 100.0 * error_m);
            }

            using Level = rtvm::Visualizer::Level;
            if (!s.success) {
                visualizer->logEvent(
                    s.rejected ? "Tracking: estimate rejected by the sanity check (" +
                                     std::to_string(s.inliers) + " inliers)"
                               : "Tracking failed: PnP found no pose (" +
                                     std::to_string(s.matches) + " matches)",
                    Level::Error);
            }
            if (s.new_keyframe) {
                visualizer->logEvent("New keyframe " + std::to_string(vo.keyframes() - 1) +
                                     " (" + std::to_string(s.inliers) + " inliers)");
            }
            if (s.loop_accepted) {
                visualizer->logEvent("Loop accepted: keyframe " + std::to_string(s.loop_candidate) +
                                     " (" + std::to_string(s.loop_inliers) + " inliers)");
            } else if (s.loop_candidate >= 0) {
                const std::string reason =
                    s.loop_inconsistent
                        ? "disagrees with odometry (consistency check)"
                        : "PnP verification failed (" + std::to_string(s.loop_inliers) + " inliers)";
                visualizer->logEvent("Loop rejected: keyframe " + std::to_string(s.loop_candidate) +
                                     ", " + reason, Level::Warning);
            }
            viz_seconds += std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - viz_start).count();
        }
#endif

        if (i % 100 == 0) {
            std::cout << "Frame " << i << " / " << frames.size() << '\n';
        }
    }
    auto end = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    rtvm::writeTumTrajectory((output_dir / "trajectory_vo.txt").string(), trajectory);

    // Check: the poses rebuilt from the graph must match the ones track() returned
    // (nothing was optimized yet, so any difference means the bookkeeping is wrong).
    // With local BA, keyframes move after they were tracked, so the difference is BA's correction.
    const std::vector<rtvm::Pose> from_graph = vo.trajectory();
    if (from_graph.size() != trajectory.size()) {
        std::cerr << "Graph trajectory has " << from_graph.size() << " poses, expected "
                  << trajectory.size() << '\n';
        return 1;
    }
    double max_diff = 0.0;
    for (std::size_t i = 0; i < trajectory.size(); ++i) {
        const double diff =
            (from_graph[i].translation() - trajectory[i].pose.translation()).norm();
        max_diff = std::max(max_diff, diff);
    }

    // Optimize the pose graph: the loop edges pull the drifted poses back.
    if (vo.loopEdges() > 0) {
        std::cout << "Optimizing pose graph...\n";
        vo.optimize();
    }

    // The corrected trajectory: poses from the (optimized) graph, with the original timestamps.
    const std::vector<rtvm::Pose> optimized = vo.trajectory();
    std::vector<rtvm::TimedPose> optimized_trajectory;
    optimized_trajectory.reserve(trajectory.size());
    for (std::size_t i = 0; i < trajectory.size(); ++i) {
        optimized_trajectory.push_back({trajectory[i].timestamp, optimized[i]});
    }
    rtvm::writeTumTrajectory((output_dir / "trajectory.txt").string(), optimized_trajectory);

    // Every accepted loop edge, to compare with the ground truth (scripts/check_loops.py).
    std::ofstream loops_csv(output_dir / "loops.csv");
    loops_csv << std::fixed << std::setprecision(6);
    loops_csv << "from,to,inliers,tx,ty,tz,qx,qy,qz,qw\n";
    for (const rtvm::LoopRecord& loop : vo.loops()) {
        const Eigen::Vector3d t = loop.measured.translation();
        const Eigen::Quaterniond q(loop.measured.rotation());
        loops_csv << loop.from << ',' << loop.to << ',' << loop.inliers << ','
                  << t.x() << ',' << t.y() << ',' << t.z() << ','
                  << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w() << '\n';
    }

    const rtvm::MapStats map = vo.mapStats();

    std::cout << "Graph: " << vo.graph().numNodes() << " nodes, " << vo.graph().numEdges() << " edges ("
              << vo.loopEdges() << " loops)\n"
              << (params.local_ba ? "Max BA correction (graph vs. tracked): "
                                  : "Max difference graph vs. tracked: ")
              << max_diff << " m\n"
              << "Failed frames: " << vo.failures() << '\n'
              << "Average time per frame: " << ms / frames.size() << " ms\n";
#ifdef RTVM_WITH_RERUN
    if (visualizer) {
        std::cout << "  of which visualization: " << 1000.0 * viz_seconds / frames.size()
                  << " ms\n";
    }
#endif
    if (params.local_ba) {
        // BA runs inside track() (synchronously), so it's part of the time per frame above.
        std::cout << "Local BA: " << vo.baRuns() << " runs, " << vo.baSeconds() << " s total ("
                  << (vo.baRuns() > 0 ? 1000.0 * vo.baSeconds() / vo.baRuns() : 0.0)
                  << " ms per run, " << 1000.0 * vo.baSeconds() / frames.size()
                  << " ms per frame on average)\n";
    }
    std::cout
              << "Saved " << (output_dir / "trajectory_vo.txt").string() << ", "
              << (output_dir / "trajectory.txt").string() << " and "
              << (output_dir / "stats.csv").string() << '\n'
              << "Map: " << map.points << " points, " << map.observations << " observations ("
              << (map.points > 0 ? double(map.observations) / map.points : 0.0)
              << " per point), " << map.points_3plus << " seen by 3+ keyframes\n";

    return 0;
}
