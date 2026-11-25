/// @file external_ids.h
/// @brief Segmentation-first front end (2026-11-25): association of detections to coarse trackers by an id carried in the detection message.
///
/// With tracker_node/EXTERNAL_IDS true the detector (segfirst_node.py) assigns a persistent track id to every box and publishes it in
/// BoundingBoxes3D.box_ids. The coarse node then does not run IoU + Munkres: a detection updates the tracker whose id equals its box id, and a
/// detection whose id no tracker holds births a tracker with that id (nextAvailableTrackerId is not used). A tracker without a detection this frame
/// is unmatched and coasts exactly as under the IoU association. An id that disappears and comes back after its tracker was removed (age) gets a
/// NEW tracker object: the latch and the KF state are lost (the detector never reuses an id after its own death, so this only happens for an id that
/// the coarse tracker removed earlier than the detector did).
///
/// Duplicate detection ids within one frame: the first occurrence is paired / born, later ones are dropped (neither paired nor unmatched), so two
/// trackers never share an id.
///
/// Header-only and free of ROS so the logic is unit-tested (test/external_ids_test.cpp).
#pragma once

#include <cstddef>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

namespace umap {
namespace extids {

struct IdPairing {
    std::vector<std::pair<int, int>> pairs;   // (tracker idx, detection idx), ordered by detection idx
    std::vector<int> unmatched;               // detection idx without a tracker holding its id (births), ascending, duplicates removed
};

/// @param track_ids  id of each tracker (index = tracker idx)
/// @param det_ids    id of each detection (index = detection idx)
inline IdPairing pairsById(const std::vector<int>& track_ids, const std::vector<int>& det_ids) {
    IdPairing out;
    std::unordered_map<int, int> by_id;
    for (size_t i = 0; i < track_ids.size(); ++i) by_id.emplace(track_ids[i], static_cast<int>(i));   // first tracker wins on a (never expected) repeat
    std::set<int> seen;
    for (size_t j = 0; j < det_ids.size(); ++j) {
        if (!seen.insert(det_ids[j]).second) continue;   // duplicate detection id in this frame
        auto it = by_id.find(det_ids[j]);
        if (it != by_id.end()) out.pairs.emplace_back(it->second, static_cast<int>(j));
        else out.unmatched.push_back(static_cast<int>(j));
    }
    return out;
}

}  // namespace extids
}  // namespace umap
