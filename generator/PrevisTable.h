// Copyright (c) 2026 Asciimov. SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// Previs table schema 2: one camera area's view cells and, per view cell, the set of chunks it hides. Engine-free, shared by
// generator/VisibilityEstimate.cpp (writes it) and the precombine plugin (reads it), so both sides decode the same bytes.
//
// View cells: columns of size_xy units from `origin` (column = y * columnsX + x), layers of size_z units counted from z = 0
// (iz = floor(z / size_z)). A slot is one column and layer where a camera can stand, with the camera heights the bake
// sampled (z_low..z_high): a camera outside every slot finds none and nothing is hidden.
// Sets: a slot names a set (or kNoSet: it hides nothing). Identical sets are stored once; a set close to an earlier one is that
// keyframe plus the bits to toggle, when the toggles cost less than a quarter of a raw set. Decoding one set is a copy and a
// few toggles, done only when the camera moves into another slot.
// JSON: "grid" {"origin": [x, y], "size_xy", "size_z", "columns": [x, y]}, "slots" [[column, iz, z_low, z_high], ...] sorted
// by column then iz, "slot_sets" [set or -1 per slot], "sets" [[keyframe, first flip, flips], ...], "keyframes" base64 of
// little-endian u64 words (words per set each), "flips" base64 of little-endian u16 bit numbers, "bits".

#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace PrevisTable {
    inline constexpr uint32_t kNoSet = 0xFFFFFFFFu;
    inline constexpr uint32_t kMaxBits = 65536;       // flips are 16-bit bit numbers
    inline constexpr uint32_t kMaxColumns = 4096;     // per axis: a 4096-unit cell at one unit a column; more is refused
    inline constexpr size_t kKeyframesTried = 32;      // earlier keyframes a set may toggle from

    struct Slot {
        uint32_t column = 0;
        int32_t iz = 0;
        float zLow = 0.f, zHigh = 0.f;
    };
    struct SetRow {
        uint32_t keyframe = 0, firstFlip = 0, flipCount = 0;
    };
    struct Grid {
        double originX = 0, originY = 0, sizeXY = 0, sizeZ = 0;
        uint32_t columnsX = 0, columnsY = 0;
    };

    // The compressed sets of one table, and which set each slot names.
    struct Sets {
        uint32_t bits = 0, words = 0;
        std::vector<uint32_t> slotSet;     // per slot: index into rows, or kNoSet
        std::vector<SetRow> rows;
        std::vector<uint64_t> keyframes;   // words per keyframe
        std::vector<uint16_t> flips;
        uint32_t uniqueSets = 0;           // writer statistics
    };

    inline uint32_t WordsFor(uint32_t bits) { return static_cast<uint32_t>((uint64_t(bits) + 63) / 64); }

    // bitsets: `words` u64 per slot, bit k set = chunk k hidden from that slot.
    inline Sets Compress(const std::vector<uint64_t>& bitsets, size_t slotCount, uint32_t bits) {
        if (bits > kMaxBits) throw std::runtime_error("previs table: too many chunks");
        Sets out;
        out.bits = bits;
        out.words = WordsFor(bits);
        if (bitsets.size() != slotCount * out.words) throw std::runtime_error("previs table: bitset size mismatch");
        out.slotSet.assign(slotCount, kNoSet);
        std::unordered_map<std::string, uint32_t> seen;
        std::vector<size_t> uniqueSource;  // slot holding each unique set
        for (size_t s = 0; s < slotCount; ++s) {
            const uint64_t* set = bitsets.data() + s * out.words;
            bool any = false;
            for (uint32_t w = 0; w < out.words; ++w) any = any || set[w] != 0;
            if (!any) continue;
            std::string key(reinterpret_cast<const char*>(set), out.words * sizeof(uint64_t));
            const auto [it, added] = seen.try_emplace(std::move(key), static_cast<uint32_t>(uniqueSource.size()));
            if (added) uniqueSource.push_back(s);
            out.slotSet[s] = it->second;
        }
        out.uniqueSets = static_cast<uint32_t>(uniqueSource.size());
        std::vector<size_t> keyframeSource;
        for (const size_t source : uniqueSource) {
            const uint64_t* set = bitsets.data() + source * out.words;
            uint32_t best = kNoSet;
            uint64_t bestFlips = ~uint64_t{0};
            const size_t from = keyframeSource.size() > kKeyframesTried ? keyframeSource.size() - kKeyframesTried : 0;
            for (size_t k = from; k < keyframeSource.size(); ++k) {
                const uint64_t* base = bitsets.data() + keyframeSource[k] * out.words;
                uint64_t count = 0;
                for (uint32_t w = 0; w < out.words; ++w) count += static_cast<uint64_t>(std::popcount(set[w] ^ base[w]));
                if (count < bestFlips) { bestFlips = count; best = static_cast<uint32_t>(k); }
            }
            SetRow row;
            if (best != kNoSet && bestFlips * sizeof(uint16_t) * 4 <= out.words * sizeof(uint64_t)) {
                row.keyframe = best;
                row.firstFlip = static_cast<uint32_t>(out.flips.size());
                row.flipCount = static_cast<uint32_t>(bestFlips);
                const uint64_t* base = bitsets.data() + keyframeSource[best] * out.words;
                for (uint32_t w = 0; w < out.words; ++w)
                    for (uint64_t diff = set[w] ^ base[w]; diff; diff &= diff - 1)
                        out.flips.push_back(static_cast<uint16_t>(w * 64u + static_cast<uint32_t>(std::countr_zero(diff))));
            } else {
                row.keyframe = static_cast<uint32_t>(keyframeSource.size());
                keyframeSource.push_back(source);
                out.keyframes.insert(out.keyframes.end(), set, set + out.words);
            }
            out.rows.push_back(row);
        }
        return out;
    }

    // Writes set `set` (an index into rows, or kNoSet) into words[sets.words].
    inline void Decode(const Sets& sets, uint32_t set, uint64_t* words) {
        if (set == kNoSet) { std::memset(words, 0, sets.words * sizeof(uint64_t)); return; }
        const SetRow& row = sets.rows[set];
        std::memcpy(words, sets.keyframes.data() + size_t(row.keyframe) * sets.words, sets.words * sizeof(uint64_t));
        for (uint32_t i = 0; i < row.flipCount; ++i) {
            const uint32_t bit = sets.flips[row.firstFlip + i];
            words[bit >> 6] ^= uint64_t{1} << (bit & 63);
        }
    }

    // ---- base64 of little-endian arrays ----
    inline std::string Base64(const uint8_t* bytes, size_t size) {
        static constexpr char kTable[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        out.reserve((size + 2) / 3 * 4);
        for (size_t i = 0; i < size; i += 3) {
            const uint32_t b1 = i + 1 < size ? bytes[i + 1] : 0, b2 = i + 2 < size ? bytes[i + 2] : 0;
            const uint32_t v = (uint32_t(bytes[i]) << 16) | (b1 << 8) | b2;
            out += kTable[(v >> 18) & 63];
            out += kTable[(v >> 12) & 63];
            out += i + 1 < size ? kTable[(v >> 6) & 63] : '=';
            out += i + 2 < size ? kTable[v & 63] : '=';
        }
        return out;
    }
    inline std::vector<uint8_t> Unbase64(const std::string& text) {
        if (text.size() % 4 != 0) throw std::runtime_error("previs table: invalid base64");
        std::vector<uint8_t> out;
        out.reserve(text.size() / 4 * 3);
        uint32_t buffer = 0;
        int bits = 0;
        const size_t n = text.size();
        for (size_t i = 0; i < n; ++i) {
            const char c = text[i];
            if (c == '=') {
                // Padding is only valid as the final 1 or 2 characters of the last quartet.
                if (i + 2 < n) throw std::runtime_error("previs table: invalid base64");
                if (i + 2 == n && text[i + 1] != '=') throw std::runtime_error("previs table: invalid base64");
                if (bits == 0 || bits == 6) throw std::runtime_error("previs table: invalid base64");
                break;
            }
            int v;
            if (c >= 'A' && c <= 'Z') v = c - 'A';
            else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
            else if (c >= '0' && c <= '9') v = c - '0' + 52;
            else if (c == '+') v = 62;
            else if (c == '/') v = 63;
            else throw std::runtime_error("previs table: invalid base64");
            buffer = (buffer << 6) | uint32_t(v);
            bits += 6;
            if (bits >= 8) { bits -= 8; out.push_back(uint8_t((buffer >> bits) & 0xFF)); }
        }
        return out;
    }
    template <class T>
    std::string Base64Of(const std::vector<T>& values) {
        std::vector<uint8_t> bytes(values.size() * sizeof(T));
        for (size_t i = 0; i < values.size(); ++i)
            for (size_t b = 0; b < sizeof(T); ++b) bytes[i * sizeof(T) + b] = uint8_t(uint64_t(values[i]) >> (8 * b));
        return Base64(bytes.data(), bytes.size());
    }
    template <class T>
    std::vector<T> ArrayOf(const std::string& text) {
        const auto bytes = Unbase64(text);
        if (bytes.size() % sizeof(T)) throw std::runtime_error("previs table: array length");
        std::vector<T> out(bytes.size() / sizeof(T));
        for (size_t i = 0; i < out.size(); ++i) {
            uint64_t v = 0;
            for (size_t b = 0; b < sizeof(T); ++b) v |= uint64_t(bytes[i * sizeof(T) + b]) << (8 * b);
            out[i] = static_cast<T>(v);
        }
        return out;
    }

    // One table: the grid, its slots and its sets.
    struct Table {
        Grid grid;
        std::vector<Slot> slots;
        std::vector<std::pair<uint32_t, uint32_t>> columns;  // per column: first slot, slot count
        Sets sets;

        // The slot holding a camera, or -1 (no view cell there: hide nothing).
        int32_t FindSlot(double x, double y, double z) const {
            if (columns.empty()) return -1;
            const double fx = (x - grid.originX) / grid.sizeXY, fy = (y - grid.originY) / grid.sizeXY, fz = z / grid.sizeZ;
            if (!(fx >= 0.0) || !(fy >= 0.0) || fx >= double(grid.columnsX) || fy >= double(grid.columnsY)) return -1;
            if (!(fz > -2.0e9 && fz < 2.0e9)) return -1;
            const auto [first, count] = columns[size_t(uint32_t(fy)) * grid.columnsX + uint32_t(fx)];
            const int32_t iz = static_cast<int32_t>(std::floor(fz));
            for (uint32_t i = 0; i < count; ++i) {
                const Slot& s = slots[first + i];
                if (s.iz == iz) return z >= s.zLow && z <= s.zHigh ? static_cast<int32_t>(first + i) : -1;
            }
            return -1;
        }
        void DecodeSlot(int32_t slot, uint64_t* words) const { Decode(sets, sets.slotSet[size_t(slot)], words); }
    };

    inline nlohmann::json GridJson(const Grid& g) {
        return {{"origin", {g.originX, g.originY}}, {"size_xy", g.sizeXY}, {"size_z", g.sizeZ}, {"columns", {g.columnsX, g.columnsY}}};
    }
    inline nlohmann::json SlotsJson(const std::vector<Slot>& slots) {
        nlohmann::json out = nlohmann::json::array();
        for (const auto& s : slots) out.push_back({s.column, s.iz, s.zLow, s.zHigh});
        return out;
    }
    // The set part of a table: "bits", "slot_sets", "sets", "keyframes", "flips".
    inline nlohmann::json SetsJson(const Sets& s) {
        nlohmann::json slotSets = nlohmann::json::array(), rows = nlohmann::json::array();
        for (const uint32_t v : s.slotSet) slotSets.push_back(v == kNoSet ? int64_t(-1) : int64_t(v));
        for (const auto& r : s.rows) rows.push_back({r.keyframe, r.firstFlip, r.flipCount});
        return {{"bits", s.bits}, {"slot_sets", std::move(slotSets)}, {"sets", std::move(rows)},
                {"keyframes", Base64Of(s.keyframes)}, {"flips", Base64Of(s.flips)}};
    }

    // Reads and checks a table: anything out of range is refused (a wrong index would hide the wrong chunk).
    inline Table Parse(const nlohmann::json& j) {
        const auto need = [](bool ok, const char* why) { if (!ok) throw std::runtime_error(std::string("previs table: ") + why); };
        Table t;
        const auto& g = j.at("grid");
        need(g.is_object(), "invalid grid");
        const auto& origin = g.at("origin");
        const auto& cols = g.at("columns");
        need(origin.is_array() && origin.size() == 2, "invalid origin");
        need(cols.is_array() && cols.size() == 2, "invalid columns");
        t.grid.originX = origin.at(0).get<double>();
        t.grid.originY = origin.at(1).get<double>();
        t.grid.sizeXY = g.at("size_xy").get<double>();
        t.grid.sizeZ = g.at("size_z").get<double>();
        t.grid.columnsX = cols.at(0).get<uint32_t>();
        t.grid.columnsY = cols.at(1).get<uint32_t>();
        need(std::isfinite(t.grid.originX) && std::isfinite(t.grid.originY) && std::abs(t.grid.originX) < 1e7 && std::abs(t.grid.originY) < 1e7,
             "invalid origin");
        need(std::isfinite(t.grid.sizeXY) && t.grid.sizeXY >= 32 && t.grid.sizeXY <= 4096 && std::isfinite(t.grid.sizeZ) && t.grid.sizeZ >= 32 &&
                 t.grid.sizeZ <= 4096, "invalid view cell size");
        need(t.grid.columnsX >= 1 && t.grid.columnsY >= 1 && t.grid.columnsX <= kMaxColumns && t.grid.columnsY <= kMaxColumns, "invalid columns");
        const size_t columnCount = size_t(t.grid.columnsX) * t.grid.columnsY;
        t.columns.assign(columnCount, {0u, 0u});
        const auto& slotsJson = j.at("slots");
        need(slotsJson.is_array(), "invalid slots");
        for (const auto& row : slotsJson) {
            need(row.is_array() && row.size() == 4, "invalid slot");
            Slot s{row.at(0).get<uint32_t>(), row.at(1).get<int32_t>(), row.at(2).get<float>(), row.at(3).get<float>()};
            need(s.column < columnCount && std::isfinite(s.zLow) && std::isfinite(s.zHigh) && s.zLow <= s.zHigh, "invalid slot");
            if (!t.slots.empty()) {
                const Slot& p = t.slots.back();
                need(p.column < s.column || (p.column == s.column && p.iz < s.iz), "slots out of order");
            }
            auto& c = t.columns[s.column];
            if (c.second == 0) c.first = static_cast<uint32_t>(t.slots.size());
            ++c.second;
            t.slots.push_back(s);
        }
        Sets& s = t.sets;
        s.bits = j.at("bits").get<uint32_t>();
        need(s.bits >= 1 && s.bits <= kMaxBits, "invalid bit count");
        s.words = WordsFor(s.bits);
        const auto& setsJson = j.at("sets");
        need(setsJson.is_array(), "invalid sets");
        for (const auto& row : setsJson) {
            need(row.is_array() && row.size() == 3, "invalid set");
            s.rows.push_back({row.at(0).get<uint32_t>(), row.at(1).get<uint32_t>(), row.at(2).get<uint32_t>()});
        }
        s.keyframes = ArrayOf<uint64_t>(j.at("keyframes").get<std::string>());
        s.flips = ArrayOf<uint16_t>(j.at("flips").get<std::string>());
        need(s.keyframes.size() % s.words == 0, "keyframe size");
        const size_t keyframes = s.keyframes.size() / s.words;
        for (const auto& r : s.rows)
            need(r.keyframe < keyframes && uint64_t(r.firstFlip) + r.flipCount <= s.flips.size(), "set out of range");
        for (const uint16_t f : s.flips) need(f < s.bits, "flip out of range");
        // Keyframe bits past the chunk count must be clear: a decoded set is tested bit by bit against chunk indices.
        if (s.bits % 64)
            for (size_t k = 0; k < keyframes; ++k) need((s.keyframes[k * s.words + s.words - 1] >> (s.bits % 64)) == 0, "keyframe bits past the end");
        const auto& slotSets = j.at("slot_sets");
        need(slotSets.is_array() && slotSets.size() == t.slots.size(), "slot sets");
        for (const auto& v : slotSets) {
            const int64_t set = v.get<int64_t>();
            need(set == -1 || (set >= 0 && uint64_t(set) < s.rows.size()), "slot set out of range");
            s.slotSet.push_back(set < 0 ? kNoSet : static_cast<uint32_t>(set));
        }
        return t;
    }
}
