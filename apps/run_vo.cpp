#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "rtvm/camera.hpp"
#include "rtvm/tum_dataset.hpp"
#include "rtvm/visual_odometry.hpp"
#include "rtvm/segmentation.hpp"
#include "rtvm/timing.hpp"

#ifdef RTVM_WITH_RERUN
#include "live_view.hpp"
#endif

namespace {

void printUsage(const char* program) {
    std::cerr << "Usage: " << program
              << " <TUM folder> <camera yaml>"
              << " [max_translation_m] [max_rotation_deg] [min_inliers]"
              << " [--vocab <file>] [--ba]"
              << " [--mask <model.onnx>] [--start <frame>] [--viz] [--rrd <file>] [--cloud <file.ply>] [--viz-light]"
              << " [--ceres-threads <n>] [--ort-threads <n>] [--cv-threads <n>]\n";
}

}  // namespace

int main(int argc, char** argv) {
    // Split the arguments: "--vocab <file>", "--mask <file>", "--start <frame>", "--rrd <file>",
    // "--cloud <file>", "--ba", "--viz" and "--viz-light" are named (anywhere), all others are positional, in order.
    std::vector<std::string> positional;
    std::string vocab_path;   // empty = no loop detection
    std::string mask_path;    // empty = no masking
    bool local_ba = false;    // --ba: local bundle adjustment after each keyframe
    int start_frame = 0;      // --start: skip the frames before this one (for repeated runs)
    bool viz = false;         // --viz: show the run live in the Rerun viewer
    bool viz_light = false;   // --viz-light: log less (smaller images, fewer map updates), for
                              // recordings to publish
    std::string rrd_path;     // --rrd: save the run as a Rerun recording instead
    std::string cloud_path;   // --cloud: with --viz/--rrd, show this PLY (world frame) as backdrop
    // Threads inside the libraries (each task gets faster, but they still run one after another):
    int ceres_threads = 4;    // --ceres-threads: local BA and the pose graph (4: BA p95 111 -> 63 ms)
    int ort_threads = 0;      // --ort-threads: segmentation, 0 = ONNX Runtime's default
    int cv_threads = -1;      // --cv-threads: OpenCV's parallel loops, -1 = OpenCV's default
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
        } else if (arg == "--ceres-threads" || arg == "--ort-threads" || arg == "--cv-threads") {
            if (i + 1 >= argc) {   // no number after the flag
                printUsage(argv[0]);
                return 1;
            }
            const int n = std::stoi(argv[++i]);
            if (arg == "--ceres-threads") ceres_threads = n;
            else if (arg == "--ort-threads") ort_threads = n;
            else cv_threads = n;
        } else if (arg == "--ba") {
            local_ba = true;          // a flag: no value follows
        } else if (arg == "--viz") {
            viz = true;
        } else if (arg == "--viz-light") {
            viz_light = true;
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
    if (viz || viz_light || !rrd_path.empty() || !cloud_path.empty()) {
        std::cerr << "--viz / --rrd / --cloud / --viz-light: built without Rerun "
                     "(configure with -DRTVM_WITH_RERUN=ON)\n";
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
    params.ceres_threads = ceres_threads;
    if (cv_threads >= 0) cv::setNumThreads(cv_threads);   // 0 or 1: OpenCV runs single-threaded

    std::cout << "Threads: Ceres " << ceres_threads << ", ONNX Runtime "
              << (ort_threads > 0 ? std::to_string(ort_threads) : "default") << ", OpenCV "
              << cv::getNumThreads() << '\n';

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
        segmenter = std::make_unique<rtvm::PersonSegmenter>(mask_path, /*use_coreml=*/false,
                                                            ort_threads);
    }
    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(15, 15));

#ifdef RTVM_WITH_RERUN
    // The viewer (optional): see LiveView for what it shows and in which frame.
    std::unique_ptr<rtvm::LiveView> live_view;
    if (viz || !rrd_path.empty()) {
        if (!rrd_path.empty()) {
            std::cout << "Saving Rerun recording to " << rrd_path << '\n';
        }
        live_view = std::make_unique<rtvm::LiveView>(
            camera, rrd_path, frames, cloud_path,
            viz_light ? rtvm::VizSettings::light() : rtvm::VizSettings::full());
    }
#endif

    csv << std::fixed << std::setprecision(6);
    csv << "timestamp,matches,inliers,success,new_keyframe,loop_candidate,loop_score,loop_inliers,loop_accepted,rejected,masked,loop_inconsistent"
        // Where the frame's time went (ms). ms_total is the whole frame: every stage below,
        // plus whatever isn't timed separately. ms_track holds ms_orb ... ms_ba.
        << ",ms_load,ms_segment,ms_track,ms_orb,ms_match,ms_pnp,ms_keyframe,ms_loop_detect"
           ",ms_loop_verify,ms_ba,ms_viz,ms_total\n";

    auto start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const auto frame_start = std::chrono::steady_clock::now();   // for ms_total
        double ms_load = 0.0, ms_segment = 0.0, ms_track = 0.0, ms_viz = 0.0;

        cv::Mat gray, depth, color;
        {
            rtvm::ScopedTimer timer(ms_load);
            gray = cv::imread(dir + "/" + frames[i].rgb_path, cv::IMREAD_GRAYSCALE);
            depth = cv::imread(dir + "/" + frames[i].depth_path, cv::IMREAD_UNCHANGED);

            // The color image, only if something needs it (masking or the viewer).
            bool need_color = static_cast<bool>(segmenter);
#ifdef RTVM_WITH_RERUN
            need_color = need_color || live_view;
#endif
            if (need_color) {
                color = cv::imread(dir + "/" + frames[i].rgb_path, cv::IMREAD_COLOR);
            }
        }

        cv::Mat static_mask;   // empty = features everywhere
        cv::Mat person;        // 255 = masked person (dilated), empty without --mask
        double masked = 0.0;   // fraction of the image that is masked
        if (segmenter) {
            rtvm::ScopedTimer timer(ms_segment);
            person = segmenter->segment(color);               // 255 = person
            cv::dilate(person, person, kernel);               // cover the edges too
            static_mask = 255 - person;                       // 255 = static background
            masked = 1.0 - static_cast<double>(cv::countNonZero(static_mask)) / static_mask.total();
        }
        rtvm::Pose pose;
        {
            rtvm::ScopedTimer timer(ms_track);
            pose = vo.track(gray, depth, static_mask);
        }

        const auto& s = vo.lastStats();
        trajectory.push_back({frames[i].timestamp, pose});

#ifdef RTVM_WITH_RERUN
        if (live_view) {
            rtvm::ScopedTimer timer(ms_viz);
            // Processing time shown in the viewer: masking + tracking (not loading or the viewer).
            live_view->addFrame(static_cast<int>(i) + start_frame, frames[i], color, person, pose,
                                vo, ms_segment + ms_track);
        }
#endif
        const double ms_total = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - frame_start).count();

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
            << s.loop_inconsistent << ','
            << ms_load          << ','
            << ms_segment       << ','
            << ms_track         << ','
            << s.ms_orb         << ','
            << s.ms_match       << ','
            << s.ms_pnp         << ','
            << s.ms_keyframe    << ','
            << s.ms_loop_detect << ','
            << s.ms_loop_verify << ','
            << s.ms_ba          << ','
            << ms_viz           << ','
            << ms_total         << '\n';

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
        const rtvm::PoseGraph before = vo.graph();   // for the viewer's before/after
        double ms_optimize = 0.0;
        {
            rtvm::ScopedTimer timer(ms_optimize);
            vo.optimize();
        }
        std::cout << "Pose graph optimization: " << ms_optimize << " ms (once, after the last frame)\n";
#ifdef RTVM_WITH_RERUN
        if (live_view) live_view->showFinalCorrection(vo, before);
#endif
        static_cast<void>(before);   // unused without Rerun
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
    if (live_view) {
        std::cout << "  of which visualization: " << 1000.0 * live_view->seconds() / frames.size()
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
