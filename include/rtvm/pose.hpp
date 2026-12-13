#pragma once

#include <vector>

#include <Eigen/Geometry>

namespace rtvm {

// A pose = rotation + translation (where the camera is and which way it faces).
// Eigen::Isometry3d stores it as a 4x4 transform matrix.
using Pose = Eigen::Isometry3d;

// Build a pose from the TUM dataset format: translation (tx, ty, tz)
// and quaternion (qx, qy, qz, qw) -- note: TUM puts w LAST.
Pose poseFromTum(double tx, double ty, double tz,
                 double qx, double qy, double qz, double qw);

// How the camera moved from pose a to pose b, seen from a: a^-1 * b
Pose relativePose(const Pose& a, const Pose& b);

// A pose tracked relative to a keyframe, after that keyframe moved (e.g. bundle adjustment
// refined it): keeps the same pose relative to the keyframe, so it moves along with it.
//   kf_new * kf_old^-1 * cur_old
// If cur_old is exactly kf_old (the current frame is the keyframe itself), returns kf_new
// exactly, without round-off.
Pose followKeyframe(const Pose& kf_old, const Pose& kf_new, const Pose& cur_old);

// The indices i where now[i] differs from shown[i] by more than max_translation (meters) or
// max_rotation_deg, and those with no shown pose yet (i >= shown.size()). Used by the viewer
// to re-log only the keyframes that bundle adjustment or the pose graph actually moved.
std::vector<int> movedPoses(const std::vector<Pose>& shown, const std::vector<Pose>& now,
                            double max_translation, double max_rotation_deg);

}  // namespace rtvm