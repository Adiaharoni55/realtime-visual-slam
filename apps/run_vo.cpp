#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "rtvm/camera.hpp"
#include "rtvm/pipeline.hpp"
#include "rtvm/tum_dataset.hpp"
#include "rtvm/visual_odometry.hpp"
#include "rtvm/segmentation.hpp"
#include "rtvm/timing.hpp"

#ifdef RTVM_WITH_RERUN
#include "live_view.hpp"
#endif

namespace {

void printUsage(const char* program) {
    std::cerr << "Usage: " << program << " <TUM folder> <camera yaml> [options]\n"
              << "By default: local bundle adjustment, and loop closure if <models>/orb_vocab.bin\n"
              << "exists. Options:\n"
              << "  --realtime        a simulated 30 FPS camera: frames at their timestamps, the\n"
              << "                    oldest dropped when behind; threaded, BA in the background\n"
              << "  --mask            ignore keypoints on people (<models>/deeplabv3_mobilenet.onnx)\n"
              << "  --no-ba           no local bundle adjustment\n"
              << "  --no-loops        no loop closure\n"
              << "  --viz             show the run live in Rerun\n"
              << "  --rrd <file>      save a Rerun recording instead\n"
              << "  --start <n>       skip the first n frames (for repeated runs)\n"
              << "  --out <dir>       output folder (default: output)\n"
              << "  --models <dir>    vocabulary and segmentation model (default: models)\n";
}

// One frame on its way through the stages: load -> segment -> track. In --pipeline mode the
// stages run on different threads, and the packet is moved from one to the next, never shared.
struct FramePacket {
    std::size_t index = 0;   // into the frame list
    cv::Mat gray;            // for tracking
    cv::Mat depth;           // 16-bit TUM depth
    cv::Mat color;           // only if masking or the viewer needs it, else empty
    cv::Mat person;          // 255 = masked person (dilated), empty without --mask
    cv::Mat static_mask;     // 255 = static background, empty = features everywhere
    double masked = 0.0;     // fraction of the image that is masked
    double ms_load = 0.0;
    double ms_segment = 0.0;
    std::chrono::steady_clock::time_point t_start;   // when loading began: for the latency
};

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> positional;   // <TUM folder> <camera yaml>
    bool local_ba = true;      // --no-ba: off
    bool loops = true;         // --no-loops: off (also off without a vocabulary)
    bool mask = false;         // --mask: ignore keypoints on people
    bool realtime = false;     // --realtime: the simulated camera (see printUsage)
    bool viz = false;          // --viz: show the run live in the Rerun viewer
    std::string rrd_path;      // --rrd: save the run as a Rerun recording instead
    int start_frame = 0;       // --start: skip the frames before this one (for repeated runs)
    std::filesystem::path output_dir = "output";
    std::filesystem::path models_dir = "models";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool takes_value =
            arg == "--rrd" || arg == "--start" || arg == "--out" || arg == "--models";
        if (takes_value && i + 1 >= argc) {   // no value after the flag
            printUsage(argv[0]);
            return 1;
        }
        if (arg == "--no-ba") local_ba = false;
        else if (arg == "--no-loops") loops = false;
        else if (arg == "--mask") mask = true;
        else if (arg == "--realtime") realtime = true;
        else if (arg == "--viz") viz = true;
        else if (arg == "--rrd") rrd_path = argv[++i];
        else if (arg == "--start") start_frame = std::stoi(argv[++i]);
        else if (arg == "--out") output_dir = argv[++i];
        else if (arg == "--models") models_dir = argv[++i];
        else if (arg.rfind("--", 0) == 0) {
            std::cerr << "Unknown option " << arg << '\n';
            printUsage(argv[0]);
            return 1;
        } else positional.push_back(arg);
    }
    if (positional.size() != 2) {
        printUsage(argv[0]);
        return 1;
    }
    // Loop closure needs the vocabulary: without one, it's off (said so below).
    const std::filesystem::path vocab_path = models_dir / "orb_vocab.bin";
    const bool have_vocab = std::filesystem::exists(vocab_path);
    loops = loops && have_vocab;
    const std::filesystem::path mask_path = models_dir / "deeplabv3_mobilenet.onnx";
    if (mask && !std::filesystem::exists(mask_path)) {
        std::cerr << "--mask: " << mask_path.string()
                  << " not found (python scripts/export_segmentation.py makes it)\n";
        return 1;
    }
#ifndef RTVM_WITH_RERUN
    if (viz || !rrd_path.empty()) {
        std::cerr << "--viz / --rrd: built without Rerun (configure with -DRTVM_WITH_RERUN=ON)\n";
        return 1;
    }
#endif
    std::filesystem::create_directories(output_dir);

    const std::string dir = positional[0];
    const rtvm::PinholeCamera camera = rtvm::loadCameraFromYaml(positional[1]);

    rtvm::VoParams params;
    params.local_ba = local_ba;
    params.ceres_threads = 4;   // BA p95 111 -> 63 ms; the results don't depend on it
    // Real time: BA on a background thread, so tracking never waits for it.
    params.async_ba = realtime;
    // Real time: the loader, the segmenter and tracking on their own threads.
    const bool pipeline = realtime;
    // Queue capacity 1: the same throughput as 4 on fr2 and fr3, half the latency.
    constexpr std::size_t kQueueSize = 1;

    std::cout << "Mode: "
              << (realtime ? "real time (simulated 30 FPS camera, pipeline, async BA)"
                           : "sequential")
              << "\nLocal BA: " << (local_ba ? "on" : "off")
              << "\nLoop closure: "
              << (loops ? "on (" + vocab_path.string() + ")"
                        : have_vocab ? std::string("off")
                                     : "off (" + vocab_path.string() + " not found)")
              << "\nMasking people: " << (mask ? "on" : "off") << '\n';

    // Ground truth isn't needed: if the sequence has it, the viewer shows it for comparison.
    const std::string truth_path = dir + "/groundtruth.txt";
    auto frames = rtvm::associateTum(rtvm::readTumFileList(dir + "/rgb.txt"),
                                     rtvm::readTumFileList(dir + "/depth.txt"),
                                     std::filesystem::exists(truth_path)
                                         ? rtvm::readTumGroundTruth(truth_path)
                                         : std::vector<rtvm::TimedPose>{});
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
    if (loops) {
        std::cout << "Loading vocabulary " << vocab_path.string() << "...\n";
        vo.enableLoopDetection(vocab_path.string());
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
    if (mask) segmenter = std::make_unique<rtvm::PersonSegmenter>(mask_path.string());
    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(15, 15));

#ifdef RTVM_WITH_RERUN
    // The viewer (optional): see LiveView for what it shows and in which frame.
    std::unique_ptr<rtvm::LiveView> live_view;
    if (viz || !rrd_path.empty()) {
        if (!rrd_path.empty()) {
            std::cout << "Saving Rerun recording to " << rrd_path << '\n';
        }
        // People are left out of the dense map whenever the model is there.
        const bool have_model = std::filesystem::exists(mask_path);
        std::cout << "Dense map: people " << (have_model ? "left out" : "kept (no model)") << '\n';
        live_view = std::make_unique<rtvm::LiveView>(
            camera, rrd_path, frames,
            // A recording logs less (smaller images, fewer map updates), to be shared.
            rrd_path.empty() ? rtvm::VizSettings::full() : rtvm::VizSettings::light(),
            have_model ? mask_path.string() : std::string());
    }
#endif

    csv << std::fixed << std::setprecision(6);
    csv << "timestamp,matches,inliers,success,new_keyframe,loop_candidate,loop_score,loop_inliers,loop_accepted,rejected,masked,loop_inconsistent"
        // Where the frame's time went (ms). ms_track holds ms_orb ... ms_ba.
        // ms_total: the frame's latency, from the start of its loading to the end of its
        // tracking and logging. Sequential: the sum of the stages (plus anything untimed).
        // Pipeline: also the time it waited in the queues.
        // ms_done: when the frame was finished, since the first frame started loading
        // (throughput = frames / last ms_done; the gaps between frames are the stalls).
        // q1, q2: how many frames waited in each queue when this one reached tracking
        // (pipeline only, 0 otherwise).
        << ",ms_load,ms_segment,ms_track,ms_orb,ms_match,ms_pnp,ms_keyframe,ms_loop_detect"
           ",ms_loop_verify,ms_ba,ms_viz,ms_total,ms_done,q1,q2"
        // Async BA: ba_delay = a result was applied this frame, made this many frames ago
        // (-1 = none); ba_dropped = this frame's BA job replaced one that was still waiting.
        // frames_dropped (--realtime): camera frames dropped so far, before tracking saw them.
           ",ba_delay,ba_dropped,frames_dropped\n";

    // The color image is needed only for masking or the viewer.
    bool need_color = static_cast<bool>(segmenter);
#ifdef RTVM_WITH_RERUN
    need_color = need_color || live_view;
#endif

    // The three stages. In --pipeline mode each runs on its own thread, so each may use only
    // its own objects (plus read-only ones):
    //   load:    the image files                      (loader thread)
    //   segment: segmenter (the ONNX session), kernel (segmenter thread)
    //   track:   vo, csv, trajectory, live_view       (main thread)
    // frames, dir and need_color are only read, by all of them. The packet itself is moved
    // from stage to stage: after push(std::move(p)) the sending thread no longer has it.
    auto load = [&](std::size_t i) {
        FramePacket p;
        p.index = i;
        p.t_start = std::chrono::steady_clock::now();
        rtvm::ScopedTimer timer(p.ms_load);
        p.gray = cv::imread(dir + "/" + frames[i].rgb_path, cv::IMREAD_GRAYSCALE);
        p.depth = cv::imread(dir + "/" + frames[i].depth_path, cv::IMREAD_UNCHANGED);
        if (need_color) {
            p.color = cv::imread(dir + "/" + frames[i].rgb_path, cv::IMREAD_COLOR);
        }
        return p;
    };

    auto segment = [&](FramePacket& p) {
        if (!segmenter) return;   // no --mask: the packet passes through unchanged
        rtvm::ScopedTimer timer(p.ms_segment);
        p.person = segmenter->segment(p.color);           // 255 = person
        cv::dilate(p.person, p.person, kernel);           // cover the edges too
        p.static_mask = 255 - p.person;                   // 255 = static background
        p.masked = 1.0 - static_cast<double>(cv::countNonZero(p.static_mask)) /
                             static_cast<double>(p.static_mask.total());
    };

    const auto run_start = std::chrono::steady_clock::now();
    auto track = [&](FramePacket&& p, rtvm::PipelineFill fill) {
        const std::size_t i = p.index;
        double ms_track = 0.0, ms_viz = 0.0;
        rtvm::Pose pose;
        {
            rtvm::ScopedTimer timer(ms_track);
            pose = vo.track(p.gray, p.depth, p.static_mask);
        }

        const auto& s = vo.lastStats();
        trajectory.push_back({frames[i].timestamp, pose});

#ifdef RTVM_WITH_RERUN
        if (live_view) {
            rtvm::ScopedTimer timer(ms_viz);
            // Processing time shown in the viewer: masking + tracking (not loading or the viewer).
            live_view->addFrame(static_cast<int>(i) + start_frame, frames[i], p.color, p.depth,
                                p.person, pose, vo, p.ms_segment + ms_track);
        }
#endif
        const auto now = std::chrono::steady_clock::now();
        const double ms_total = std::chrono::duration<double, std::milli>(now - p.t_start).count();
        const double ms_done = std::chrono::duration<double, std::milli>(now - run_start).count();

        csv << frames[i].timestamp << ','
            << s.matches        << ','
            << s.inliers        << ','
            << s.success        << ','
            << s.new_keyframe   << ','
            << s.loop_candidate << ','
            << s.loop_score     << ','
            << s.loop_inliers   << ','
            << s.loop_accepted  << ','
            << s.rejected       << ','
            << p.masked         << ','
            << s.loop_inconsistent << ','
            << p.ms_load        << ','
            << p.ms_segment     << ','
            << ms_track         << ','
            << s.ms_orb         << ','
            << s.ms_match       << ','
            << s.ms_pnp         << ','
            << s.ms_keyframe    << ','
            << s.ms_loop_detect << ','
            << s.ms_loop_verify << ','
            << s.ms_ba          << ','
            << ms_viz           << ','
            << ms_total         << ','
            << ms_done          << ','
            << fill.q1          << ','
            << fill.q2          << ','
            << s.ba_applied_delay << ','
            << s.ba_job_dropped << ','
            << fill.dropped     << '\n';

        if (i % 100 == 0) {
            std::cout << "Frame " << i << " / " << frames.size() << '\n';
        }
        return true;   // keep going (false would stop the pipeline early)
    };

    auto start = run_start;
    if (pipeline) {
        // Queue capacity: every frame waits behind the frames in the queues, so latency ~
        // (frames in flight) / throughput: small queues give lower latency at the same
        // throughput, as long as no stage varies much in speed.
        std::size_t next = 0;
        rtvm::runPipeline<FramePacket>(
            kQueueSize,
            [&]() -> std::optional<FramePacket> {   // loader thread
                if (next == frames.size()) return std::nullopt;
                if (realtime) {
                    // The simulated camera: frame i is ready at run_start + (its timestamp - the
                    // first one's), not as soon as the previous one is pushed.
                    const auto due = run_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                        std::chrono::duration<double>(frames[next].timestamp - frames[0].timestamp));
                    std::this_thread::sleep_until(due);
                }
                return load(next++);   // load() starts the frame's latency clock: from capture
            },
            segment,                                 // segmenter thread
            track,                                   // this thread
            /*drop_oldest=*/realtime);
    } else {
        for (std::size_t i = 0; i < frames.size(); ++i) {
            FramePacket p = load(i);
            segment(p);
            track(std::move(p), rtvm::PipelineFill{});
        }
    }
    // Async BA: wait for the last job and apply it (no-op in sync mode).
    vo.finish();
    auto end = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    const std::size_t processed = trajectory.size();   // < frames.size() if --realtime dropped some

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
    const rtvm::PoseGraph before = vo.graph();   // for the viewer's before/after
    if (vo.loopEdges() > 0) {
        std::cout << "Optimizing pose graph...\n";
        double ms_optimize = 0.0;
        {
            rtvm::ScopedTimer timer(ms_optimize);
            vo.optimize();
        }
        std::cout << "Pose graph optimization: " << ms_optimize << " ms (once, after the last frame)\n";
    }
#ifdef RTVM_WITH_RERUN
    // The final poses (the ones trajectory.txt is built from), with or without loops: the last
    // BA results and the pose graph move the path and the dense map one last time.
    if (live_view) live_view->showFinalCorrection(vo, before);
#endif
    static_cast<void>(before);   // unused without Rerun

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

    // Every applied local BA: problem size and solve time.
    if (params.local_ba) {
        std::ofstream ba_csv(output_dir / "ba.csv");
        ba_csv << "frame,poses,free,points,observations,ms\n";
        for (const rtvm::BaRunRecord& r : vo.baLog()) {
            ba_csv << r.frame << ',' << r.poses << ',' << r.free << ',' << r.points << ','
                   << r.observations << ',' << 1000.0 * r.seconds << '\n';
        }
    }

    const rtvm::MapStats map = vo.mapStats();

    std::cout << "Graph: " << vo.graph().numNodes() << " nodes, " << vo.graph().numEdges() << " edges ("
              << vo.loopEdges() << " loops)\n"
              << (params.local_ba ? "Max BA correction (graph vs. tracked): "
                                  : "Max difference graph vs. tracked: ")
              << max_diff << " m\n"
              << "Failed frames: " << vo.failures() << '\n'
              // Per tracked frame: with --realtime, dropped frames were never tracked.
              << "Average time per frame: " << ms / processed << " ms ("
              << 1000.0 * processed / ms << " FPS)\n";
    if (realtime) {
        const std::size_t dropped = frames.size() - processed;
        std::cout << "Realtime: " << processed << " of " << frames.size() << " frames tracked, "
                  << dropped << " dropped (" << 100.0 * dropped / frames.size() << "%)\n";
    }
#ifdef RTVM_WITH_RERUN
    if (live_view) {
        std::cout << "  of which visualization: " << 1000.0 * live_view->seconds() / processed
                  << " ms\n";
    }
#endif
    if (params.local_ba) {
        // Sync: BA runs inside track(), so it's part of the time per frame above.
        // Async: it runs on the back end, next to tracking.
        std::cout << "Local BA: " << vo.baRuns() << " runs, " << vo.baSeconds() << " s total ("
                  << (vo.baRuns() > 0 ? 1000.0 * vo.baSeconds() / vo.baRuns() : 0.0)
                  << " ms per run, " << 1000.0 * vo.baSeconds() / processed
                  << " ms per frame on average)\n";
        if (params.async_ba) {
            std::cout << "  async: " << vo.baJobsDropped() << " jobs dropped (replaced by a newer one), "
                      << "results applied on average "
                      << (vo.baRuns() > 0 ? static_cast<double>(vo.baDelayFrames()) / vo.baRuns() : 0.0)
                      << " frames after their keyframe\n";
        }
    }
    std::cout
              << "Saved " << (output_dir / "trajectory_vo.txt").string() << ", "
              << (output_dir / "trajectory.txt").string() << " and "
              << (output_dir / "stats.csv").string() << '\n'
              << "Map: " << map.points << " points, " << map.observations << " observations ("
              << (map.points > 0 ? double(map.observations) / map.points : 0.0)
              << " per point), " << map.points_3plus << " seen by 3+ keyframes ("
              << (map.points > 0 ? 100.0 * map.points_3plus / map.points : 0.0) << "%)\n";

    return 0;
}
