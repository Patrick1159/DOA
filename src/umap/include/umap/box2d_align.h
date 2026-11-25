/// @file box2d_align.h
/// @brief Alignment of the latest 2-D box message with the kept 3-D measurements of a coarse frame (coarse node, boxes3DCallback / publishVisualization).
///
/// The coarse node receives /umap/2D_bounding_boxes and /umap/3D_bounding_boxes on two separate topics, and a frame's 3-D message can be handled
/// before its 2-D message (two TCP connections, one callback queue). curr_boxes2D_raw_ is then the previous frame's message, or an empty one. Every
/// consumer indexes it with the kept-detection index, so each of its four arrays has to hold exactly one entry per kept detection, whatever the 2-D
/// message looked like. A missing entry is 0 (an empty box); an indexed read of an empty array is a null reference (SIGSEGV 2026-11-25, the
/// push_back(const uint32_t&) of box_x/y/width/height).
/// For a well-formed pair (every array of the 2-D message covers every kept index) the result is the same as before this header existed.
///
/// Header-only and free of ROS so the logic is unit-tested (test/box2d_align_test.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace umap {
namespace box2d {

/// `src[k]` for each kept index k, 0 where `src` has no entry k. The result always has kept.size() entries.
inline std::vector<uint32_t> pickKept(const std::vector<uint32_t>& src, const std::vector<size_t>& kept) {
    std::vector<uint32_t> out;
    out.reserve(kept.size());
    for (size_t k : kept) out.push_back(k < src.size() ? src[k] : 0u);
    return out;
}

/// `v[i]` or 0 if i is out of range (bounds-checked read for the consumers of the aligned arrays).
inline uint32_t at0(const std::vector<uint32_t>& v, size_t i) { return i < v.size() ? v[i] : 0u; }

}  // namespace box2d
}  // namespace umap
