// Faster Objects (SkyrimPrecombines): precombined meshes and Hi-Z occlusion culling for Skyrim.
// Copyright (C) 2026 Asciim0v
//
// This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
// License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later
// version.
//
// This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
// warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License along with this program. If not, see
// <https://www.gnu.org/licenses/>.

// Offline visibility (previs) estimator for one Skyrim SE interior cell.
// nifly is GPL-3.0; this research executable is separate from SKSE and never shipped.
//
// Input: a request JSON written by tools/estimate_previs.py (references, extracted NIFs,
// precombine manifests, camera views). The tool rasterizes triangle-precision occluder depth
// on the CPU and reports, per original shape, whether any pixel survives the depth test.
// Draw-unit (chunk / shape) aggregation, frustum sets and reports are done in Python.
#include <NifFile.hpp>
#include <nlohmann/json.hpp>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <d3d11.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#undef near
#undef far
#endif
#include <algorithm>
#include <array>
#include <bit>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>
#include <limits>
#include <numeric>
#include <random>

#include "PrevisTable.h"

using namespace nifly;
using json = nlohmann::json;
namespace fs = std::filesystem;

namespace {

void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

// Request paths are UTF-8, as JSON text is (the runtime bake writes path::u8string, Python's json the same after
// parsing); fs::path from a std::string would read them in the ANSI code page (review B3).
fs::path pathOf(const std::string& text) { return fs::path(std::u8string(text.begin(), text.end())); }
std::string utf8(const fs::path& path) { const auto text = path.u8string(); return std::string(text.begin(), text.end()); }

struct D3 {
    double x = 0, y = 0, z = 0;
};
D3 operator+(D3 a, D3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
D3 operator-(D3 a, D3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
D3 operator*(D3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(D3 a, D3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
D3 cross(D3 a, D3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double length(D3 a) { return std::sqrt(dot(a, a)); }
D3 normalized(D3 a) {
    const double l = length(a);
    return l > 0 ? a * (1.0 / l) : a;
}
D3 d3(const json& a) { return {a.at(0).get<double>(), a.at(1).get<double>(), a.at(2).get<double>()}; }
D3 d3(const float* p) { return {p[0], p[1], p[2]}; }
D3 d3(const Vector3& v) { return {v.x, v.y, v.z}; }

std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// ---------------------------------------------------------------------------------------------
// Scene

// Shape flags.
constexpr uint8_t SF_OCCLUDER = 1;     // opaque BSLightingShaderProperty geometry
constexpr uint8_t SF_STATIC = 2;       // belongs to a STAT reference
constexpr uint8_t SF_DOUBLE_SIDED = 4; // shader flag 2 bit 4: never back-face culled
constexpr uint8_t SF_LIGHTING = 8;     // BSLightingShaderProperty (debug ID renders)

// Per-shape result bits for one render.
constexpr uint8_t B_IN_VIEW = 1;        // a clipped triangle's screen bounds overlap the viewport
constexpr uint8_t B_COVERED = 2;        // at least one pixel centre covered (depth ignored)
constexpr uint8_t B_VIS_ANY = 4;        // a covered sample passes the depth test (either facing)
constexpr uint8_t B_VIS_FRONT = 8;      // ... from a triangle the GPU rasterizes (front or two-sided)
constexpr uint8_t B_SUBPIXEL = 16;      // in view but no pixel centre covered
constexpr uint8_t B_SUBPIXEL_PASS = 32; // sub-pixel, and its nearest point passes a depth probe
constexpr uint8_t B_COVERED_FRONT = 64; // covered by a front-facing or two-sided triangle

struct Shape {
    int instance = -1;
    std::string path;
    std::string shader;
    std::string type;
    uint32_t firstTri = 0, numTris = 0;
    uint32_t firstVert = 0, numVerts = 0;
    uint8_t flags = 0;
    float sphere[4]{};               // stored NIF bound, transformed to world (engine-like)
    float cull[4]{};                 // sphere used to skip work: stored bound, or AABB sphere if too small
    float boxMin[3]{}, boxMax[3]{};  // world AABB of the vertices
    bool boundsTooSmall = false;     // a vertex lies outside the stored sphere (>1% / 1 unit)
    MatTransform world;
};

struct Scene {
    std::vector<float> verts;    // world xyz
    std::vector<uint32_t> tris;  // vertex indices, 3 per triangle
    std::vector<Shape> shapes;
    bool ccwFront = true;        // cross(v1 - v0, v2 - v0) points to the visible side
};

struct ModelShape {
    std::string path, shader, type;
    MatTransform toRoot;
    std::vector<Vector3> verts;
    std::vector<Triangle> tris;
    BoundingSphere bounds;
    uint8_t flags = 0;
};

struct Model {
    bool ok = false;
    std::string error;
    bool nonIdentityRoot = false;
    std::vector<ModelShape> shapes;
    std::map<std::string, size_t> skips;          // shapes/nodes not rendered
    std::map<std::string, size_t> nonOccluders;   // rendered, but not used as occluders
    size_t windingAgree = 0, windingDisagree = 0;
};

std::string joinPath(const std::vector<std::string>& names) {
    std::string out;
    for (size_t i = 0; i < names.size(); ++i) {
        if (i) out += '/';
        out += names[i];
    }
    return out;
}

void addShape(NifFile& nif, NiShape* shape, const MatTransform& toRoot, const std::vector<std::string>& names,
              bool billboard, Model& model) {
    ModelShape out;
    out.type = shape->GetBlockName();
    if (shape->IsSkinned() || shape->HasSkinInstance()) { ++model.skips["skinned_shape"]; return; }
    if (out.type == "BSDynamicTriShape") { ++model.skips["dynamic_shape"]; return; }
    if (!nif.GetVertsForShape(shape, out.verts) || out.verts.empty()) { ++model.skips["no_vertices:" + out.type]; return; }
    if (!shape->GetTriangles(out.tris) || out.tris.empty()) { ++model.skips["no_triangles:" + out.type]; return; }
    for (const auto& t : out.tris)
        if (t.p1 >= out.verts.size() || t.p2 >= out.verts.size() || t.p3 >= out.verts.size()) {
            ++model.skips["bad_triangle_index"];
            return;
        }
    NiShader* shader = nif.GetShader(shape);
    if (!shader) { ++model.skips["no_shader"]; return; }
    out.shader = shader->GetBlockName();
    out.path = joinPath(names);
    out.toRoot = toRoot;
    out.bounds = shape->GetBounds();

    const auto* bs = dynamic_cast<BSShaderProperty*>(shader);
    const uint32_t sf1 = bs ? bs->shaderFlags1 : 0, sf2 = bs ? bs->shaderFlags2 : 0;
    const bool lighting = out.shader == "BSLightingShaderProperty";
    bool blend = false, test = false;
    if (auto* alpha = nif.GetAlphaProperty(shape)) {
        blend = (alpha->flags & 1) != 0;
        test = (alpha->flags & 0x200) != 0;
    }
    const bool decal = (sf1 & ((1u << 26) | (1u << 27))) != 0;
    const bool refraction = (sf1 & ((1u << 2) | (1u << 15) | (1u << 16))) != 0;
    bool translucent = false;
    if (auto* ls = dynamic_cast<BSLightingShaderProperty*>(shader)) translucent = ls->alpha < 1.f;
    if (lighting) out.flags |= SF_LIGHTING;
    if (sf2 & (1u << 4)) out.flags |= SF_DOUBLE_SIDED;
    if (!lighting) ++model.nonOccluders["shader:" + out.shader];
    else if (blend) ++model.nonOccluders["alpha_blend"];
    else if (test) ++model.nonOccluders["alpha_test"];
    else if (decal) ++model.nonOccluders["decal"];
    else if (refraction) ++model.nonOccluders["refraction"];
    else if (translucent) ++model.nonOccluders["material_alpha"];
    else if (billboard) ++model.nonOccluders["billboard"];
    else out.flags |= SF_OCCLUDER;

    // Winding convention: compare the geometric normal with the authored vertex normals.
    if (auto* tri = dynamic_cast<BSTriShape*>(shape); tri && tri->HasNormals()) {
        const auto& normals = tri->UpdateRawNormals();
        if (normals.size() == out.verts.size())
            for (const auto& t : out.tris) {
                const D3 a = d3(out.verts[t.p1]), b = d3(out.verts[t.p2]), c = d3(out.verts[t.p3]);
                const D3 n = d3(normals[t.p1]) + d3(normals[t.p2]) + d3(normals[t.p3]);
                const double s = dot(cross(b - a, c - a), n);
                if (s > 0) ++model.windingAgree;
                else if (s < 0) ++model.windingDisagree;
            }
    }
    model.shapes.push_back(std::move(out));
}

void walk(NifFile& nif, NiNode* node, const MatTransform& nodeToRoot, std::vector<std::string>& names, bool billboard,
          std::set<NiObject*>& visited, Model& model, int depth) {
    require(depth < 64, "scene graph too deep");
    auto* switchNode = dynamic_cast<NiSwitchNode*>(node);
    uint32_t index = 0;
    for (auto& ref : node->childRefs) {
        const uint32_t childIndex = index++;
        auto* child = nif.GetHeader().GetBlock(ref);
        if (!child) continue;
        if (!visited.insert(child).second) { ++model.skips["repeated_block"]; continue; }
        if (switchNode && childIndex != switchNode->index) { ++model.skips["inactive_switch_child"]; continue; }
        if (child->flags & 1) { ++model.skips["hidden_flag"]; continue; }
        const std::string name = child->name.get();
        if (lower(name) == "editormarker") { ++model.skips["editor_marker"]; continue; }
        const MatTransform toRoot = nodeToRoot.ComposeTransforms(child->transform);
        names.push_back(name);
        if (auto* shape = dynamic_cast<NiShape*>(child))
            addShape(nif, shape, toRoot, names, billboard, model);
        else if (auto* sub = dynamic_cast<NiNode*>(child))
            walk(nif, sub, toRoot, names, billboard || dynamic_cast<NiBillboardNode*>(sub) != nullptr, visited, model,
                 depth + 1);
        else
            ++model.skips[std::string("not_a_shape:") + child->GetBlockName()];
        names.pop_back();
    }
}

Model loadModel(const fs::path& file) {
    Model model;
    try {
        NifFile nif;
        if (nif.Load(file) != 0 || !nif.IsValid()) { model.error = "load_failed"; return model; }
        auto* root = nif.GetRootNode();
        if (!root) { model.error = "no_root"; return model; }
        model.nonIdentityRoot = !root->transform.IsNearlyEqualTo(MatTransform{});
        model.ok = true;
        if (root->flags & 1) { ++model.skips["hidden_root"]; return model; }
        std::vector<std::string> names;
        std::set<NiObject*> visited{root};
        // The engine replaces the loaded root's local transform with the reference placement,
        // so the root's own transform is not composed (the baker rejected non-identity roots).
        walk(nif, root, MatTransform{}, names, dynamic_cast<NiBillboardNode*>(root) != nullptr, visited, model, 0);
    } catch (const std::exception& e) {
        model.ok = false;
        model.error = std::string("exception: ") + e.what();
    }
    return model;
}

// Same convention as CommonLibSSE NiMatrix3::SetEulerAnglesXYZ and generator/PrecombineMesh.cpp.
MatTransform referenceTransform(const json& inst) {
    const auto& r = inst.at("rotation");
    const float ax = r.at(0).get<float>(), ay = r.at(1).get<float>(), az = r.at(2).get<float>();
    const float sx = std::sin(ax), sy = std::sin(ay), sz = std::sin(az);
    const float cx = std::cos(ax), cy = std::cos(ay), cz = std::cos(az);
    MatTransform t;
    t.rotation = Matrix3(cy * cz, cy * sz, -sy, sx * sy * cz - cx * sz, sx * sy * sz + cx * cz, sx * cy,
                         cx * sy * cz + sx * sz, cx * sy * sz - sx * cz, cx * cy);
    const auto& p = inst.at("position");
    t.translation = Vector3(p.at(0).get<float>(), p.at(1).get<float>(), p.at(2).get<float>());
    t.scale = inst.at("scale").get<float>();
    return t;
}

void addInstance(Scene& scene, const Model& model, int instance, const MatTransform& refT, bool isStatic) {
    for (const auto& ms : model.shapes) {
        Shape s;
        s.instance = instance;
        s.path = ms.path;
        s.shader = ms.shader;
        s.type = ms.type;
        s.flags = static_cast<uint8_t>(ms.flags | (isStatic ? SF_STATIC : 0));
        s.world = refT.ComposeTransforms(ms.toRoot);
        s.firstVert = static_cast<uint32_t>(scene.verts.size() / 3);
        s.numVerts = static_cast<uint32_t>(ms.verts.size());
        for (int k = 0; k < 3; ++k) { s.boxMin[k] = 1e30f; s.boxMax[k] = -1e30f; }
        const Vector3 c = s.world.ApplyTransform(ms.bounds.center);
        const double radius = ms.bounds.radius * s.world.scale;
        s.sphere[0] = c.x; s.sphere[1] = c.y; s.sphere[2] = c.z; s.sphere[3] = static_cast<float>(radius);
        for (const auto& v : ms.verts) {
            const Vector3 w = s.world.ApplyTransform(v);
            const float p[3] = {w.x, w.y, w.z};
            for (int k = 0; k < 3; ++k) {
                scene.verts.push_back(p[k]);
                s.boxMin[k] = std::min(s.boxMin[k], p[k]);
                s.boxMax[k] = std::max(s.boxMax[k], p[k]);
            }
            if (length(d3(w) - d3(c)) > radius * 1.01 + 1.0) s.boundsTooSmall = true;
        }
        std::copy(s.sphere, s.sphere + 4, s.cull);
        if (s.boundsTooSmall) {
            const D3 lo{s.boxMin[0], s.boxMin[1], s.boxMin[2]}, hi{s.boxMax[0], s.boxMax[1], s.boxMax[2]};
            const D3 mid = (lo + hi) * 0.5;
            s.cull[0] = float(mid.x); s.cull[1] = float(mid.y); s.cull[2] = float(mid.z);
            s.cull[3] = float(length(hi - lo) * 0.5 + 1.0);
        }
        s.firstTri = static_cast<uint32_t>(scene.tris.size() / 3);
        s.numTris = static_cast<uint32_t>(ms.tris.size());
        for (const auto& t : ms.tris) {
            scene.tris.push_back(s.firstVert + t.p1);
            scene.tris.push_back(s.firstVert + t.p2);
            scene.tris.push_back(s.firstVert + t.p3);
        }
        scene.shapes.push_back(std::move(s));
    }
}

// ---------------------------------------------------------------------------------------------
// Rasterizer

struct Camera {
    D3 pos, right, up, fwd;
    double tanX = 1, tanY = 1;
    int width = 0, height = 0;
    double nearZ = 15;
    std::array<std::pair<D3, double>, 5> planes{};  // inward normals: dot(n, p) + d >= 0 inside

    void build() {
        auto plane = [&](D3 n) {
            n = normalized(n);
            return std::make_pair(n, -dot(n, pos));
        };
        planes[0] = {fwd, -(dot(fwd, pos) + nearZ)};
        planes[1] = plane(right + fwd * tanX);
        planes[2] = plane(fwd * tanX - right);
        planes[3] = plane(up + fwd * tanY);
        planes[4] = plane(fwd * tanY - up);
    }
    bool sphereVisible(const float* s) const {
        const D3 c{s[0], s[1], s[2]};
        for (const auto& [n, d] : planes)
            if (dot(n, c) + d < -s[3]) return false;
        return true;
    }
};

Camera makeCamera(D3 pos, D3 right, D3 up, D3 fwd, double tanX, double tanY, int width, int height, double nearZ) {
    Camera c;
    c.pos = pos; c.right = normalized(right); c.up = normalized(up); c.fwd = normalized(fwd);
    c.tanX = tanX; c.tanY = tanY; c.width = width; c.height = height; c.nearZ = nearZ;
    c.build();
    return c;
}

struct ViewVert { double x, y, z; };
struct ScreenVert { double x, y, iz; };

ViewVert toView(const Camera& cam, const float* p) {
    const D3 d{p[0] - cam.pos.x, p[1] - cam.pos.y, p[2] - cam.pos.z};
    return {dot(d, cam.right), dot(d, cam.up), dot(d, cam.fwd)};
}

// Rejects triangles outside one frustum plane, clips against the near plane and projects.
// Returns the polygon size (0, 3 or 4). Pixel (i, j) has its centre at (i + 0.5, j + 0.5).
int clipProject(const Camera& cam, const ViewVert v[3], ScreenVert out[4]) {
    auto outside = [&](auto f) { return f(v[0]) < 0 && f(v[1]) < 0 && f(v[2]) < 0; };
    if (outside([&](const ViewVert& p) { return p.z - cam.nearZ; })) return 0;
    if (outside([&](const ViewVert& p) { return p.x + p.z * cam.tanX; })) return 0;
    if (outside([&](const ViewVert& p) { return p.z * cam.tanX - p.x; })) return 0;
    if (outside([&](const ViewVert& p) { return p.y + p.z * cam.tanY; })) return 0;
    if (outside([&](const ViewVert& p) { return p.z * cam.tanY - p.y; })) return 0;
    ViewVert poly[4];
    int n = 0;
    for (int i = 0; i < 3; ++i) {
        const ViewVert& p = v[i];
        const ViewVert& q = v[(i + 1) % 3];
        const bool pin = p.z >= cam.nearZ, qin = q.z >= cam.nearZ;
        if (pin) poly[n++] = p;
        if (pin != qin) {
            const double t = (cam.nearZ - p.z) / (q.z - p.z);
            poly[n++] = {p.x + (q.x - p.x) * t, p.y + (q.y - p.y) * t, cam.nearZ};
        }
    }
    if (n < 3) return 0;
    for (int i = 0; i < n; ++i) {
        const double iz = 1.0 / poly[i].z;
        out[i] = {(poly[i].x * iz / cam.tanX + 1.0) * 0.5 * cam.width,
                  (1.0 - poly[i].y * iz / cam.tanY) * 0.5 * cam.height, iz};
    }
    return n;
}

struct RasterResult {
    bool inViewport = false;  // screen bounds overlap the viewport
    bool covered = false;     // at least one pixel centre inside
    bool tiny = false;        // in viewport, no pixel centre, and smaller than ~1 pixel in some direction
    int probePixel = -1;      // pixel used for the sub-pixel depth probe
    double nearestIz = 0;     // largest 1/z of the vertices
};

// Inclusive pixel-centre coverage (conservative at shared edges). The functor receives the pixel
// index and interpolated 1/z, and returns true to stop rasterizing this triangle.
template <class F>
RasterResult rasterize(const ScreenVert& a, const ScreenVert& b, const ScreenVert& c, int W, int H, F&& pixel) {
    RasterResult r;
    const double minx = std::min({a.x, b.x, c.x}), maxx = std::max({a.x, b.x, c.x});
    const double miny = std::min({a.y, b.y, c.y}), maxy = std::max({a.y, b.y, c.y});
    r.inViewport = !(maxx < 0 || minx > W || maxy < 0 || miny > H);
    if (!r.inViewport) return r;
    r.nearestIz = std::max({a.iz, b.iz, c.iz});
    const double area = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
    const int x0 = std::max(0, static_cast<int>(std::ceil(minx - 0.5)));
    const int x1 = std::min(W - 1, static_cast<int>(std::floor(maxx - 0.5)));
    const int y0 = std::max(0, static_cast<int>(std::ceil(miny - 0.5)));
    const int y1 = std::min(H - 1, static_cast<int>(std::floor(maxy - 0.5)));
    if (std::abs(area) > 1e-12 && x0 <= x1 && y0 <= y1) {
        const double s = area > 0 ? 1.0 : -1.0;
        const double inv = 1.0 / std::abs(area);
        const double A0 = -(c.y - b.y) * s, A1 = -(a.y - c.y) * s, A2 = -(b.y - a.y) * s;
        for (int y = y0; y <= y1; ++y) {
            const double py = y + 0.5, px = x0 + 0.5;
            double w0 = ((c.x - b.x) * (py - b.y) - (c.y - b.y) * (px - b.x)) * s;
            double w1 = ((a.x - c.x) * (py - c.y) - (a.y - c.y) * (px - c.x)) * s;
            double w2 = ((b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.x)) * s;
            for (int x = x0; x <= x1; ++x, w0 += A0, w1 += A1, w2 += A2) {
                if (w0 < 0 || w1 < 0 || w2 < 0) continue;
                r.covered = true;
                const double iz = (w0 * a.iz + w1 * b.iz + w2 * c.iz) * inv;
                if (pixel(y * W + x, iz)) return r;
            }
        }
    }
    if (!r.covered && (std::abs(area) * 0.5 < 1.0 || maxx - minx < 1.0 || maxy - miny < 1.0)) {
        r.tiny = true;
        const int px = std::clamp(static_cast<int>((a.x + b.x + c.x) / 3.0), 0, W - 1);
        const int py = std::clamp(static_cast<int>((a.y + b.y + c.y) / 3.0), 0, H - 1);
        r.probePixel = py * W + px;
    }
    return r;
}

struct Target {
    int w = 0, h = 0;
    std::vector<float> depth;     // 1/z of the nearest GPU-visible occluder (0 = empty)
    std::vector<float> depthAll;  // validity: nearest opaque surface of either facing
    std::vector<uint8_t> back;    // validity: that surface is a culled back face
    Target(int width, int height, bool validity) : w(width), h(height), depth(size_t(width) * height, 0.f) {
        if (validity) {
            depthAll.assign(depth.size(), 0.f);
            back.assign(depth.size(), 0);
        }
    }
};

bool frontFacing(const Scene& s, const Camera& cam, const float* p0, const float* p1, const float* p2) {
    const D3 a = d3(p0);
    const double side = dot(cross(d3(p1) - a, d3(p2) - a), cam.pos - a);
    return s.ccwFront ? side > 0 : side < 0;
}

struct RenderOptions {
    uint8_t occluderMask = SF_OCCLUDER;  // SF_OCCLUDER or SF_OCCLUDER | SF_STATIC
    bool validity = false;
    double eps = 1e-4;
    // Skip testing a shape whose whole box is behind the finished depth buffer (bits stay 0). Exact
    // for rules built from VIS_ANY / VIS_FRONT / SUBPIXEL_PASS; never enable it for rules that use
    // B_SUBPIXEL, B_COVERED or B_IN_VIEW, which an occluded shape can still set.
    bool skipOccluded = false;
};

// Farthest (smallest) 1/z per 8x8 tile of the finished depth buffer; 0 where any pixel is empty.
struct TileDepth {
    static constexpr int T = 8;
    int tw = 0, th = 0;
    std::vector<float> minIz;
};

// True only when every pixel the box can touch already holds an occluder nearer than the box's
// nearest point (with the same epsilon testShape uses). Boxes reaching the near plane never pass.
bool boxOccluded(const Camera& cam, const float* lo, const float* hi, const TileDepth& tiles, int w, int h, double keep) {
    double minx = 1e30, maxx = -1e30, miny = 1e30, maxy = -1e30, maxIz = 0;
    for (int c = 0; c < 8; ++c) {
        const float p[3] = {c & 1 ? hi[0] : lo[0], c & 2 ? hi[1] : lo[1], c & 4 ? hi[2] : lo[2]};
        const ViewVert v = toView(cam, p);
        if (v.z <= cam.nearZ) return false;
        const double iz = 1.0 / v.z;
        const double sx = (v.x * iz / cam.tanX + 1.0) * 0.5 * w, sy = (1.0 - v.y * iz / cam.tanY) * 0.5 * h;
        minx = std::min(minx, sx); maxx = std::max(maxx, sx);
        miny = std::min(miny, sy); maxy = std::max(maxy, sy);
        maxIz = std::max(maxIz, iz);
    }
    // One pixel of slack covers rounding and the sub-pixel probe's pixel choice.
    const int x0 = std::max(0, int(std::floor(minx)) - 1), x1 = std::min(w - 1, int(std::ceil(maxx)) + 1);
    const int y0 = std::max(0, int(std::floor(miny)) - 1), y1 = std::min(h - 1, int(std::ceil(maxy)) + 1);
    if (x0 > x1 || y0 > y1) return false;
    for (int ty = y0 / TileDepth::T; ty <= y1 / TileDepth::T; ++ty)
        for (int tx = x0 / TileDepth::T; tx <= x1 / TileDepth::T; ++tx)
            if (!(maxIz < tiles.minIz[size_t(ty) * tiles.tw + tx] * keep)) return false;
    return true;
}

void drawOccluders(const Scene& s, const Camera& cam, const std::vector<uint32_t>& list, const RenderOptions& o,
                   Target& t) {
    for (const uint32_t si : list) {
        const Shape& sh = s.shapes[si];
        if (!(sh.flags & SF_OCCLUDER)) continue;
        const bool writesDepth = (sh.flags & o.occluderMask) == o.occluderMask;
        if (!writesDepth && !o.validity) continue;
        const bool twoSided = (sh.flags & SF_DOUBLE_SIDED) != 0;
        for (uint32_t k = 0; k < sh.numTris; ++k) {
            const uint32_t* tri = &s.tris[3 * size_t(sh.firstTri + k)];
            const float *p0 = &s.verts[3 * size_t(tri[0])], *p1 = &s.verts[3 * size_t(tri[1])],
                        *p2 = &s.verts[3 * size_t(tri[2])];
            const bool gpu = twoSided || frontFacing(s, cam, p0, p1, p2);
            if (!gpu && !o.validity) continue;
            const ViewVert v[3] = {toView(cam, p0), toView(cam, p1), toView(cam, p2)};
            ScreenVert sv[4];
            const int n = clipProject(cam, v, sv);
            for (int f = 1; f + 1 < n; ++f)
                rasterize(sv[0], sv[f], sv[f + 1], t.w, t.h, [&](int p, double iz) {
                    const float z = static_cast<float>(iz);
                    if (writesDepth && gpu && z > t.depth[p]) t.depth[p] = z;
                    if (o.validity && z > t.depthAll[p]) {
                        t.depthAll[p] = z;
                        t.back[p] = gpu ? 0 : 1;
                    }
                    return false;
                });
        }
    }
}

uint8_t testShape(const Scene& s, const Camera& cam, const Shape& sh, const Target& t, double eps) {
    uint8_t bits = 0;
    bool tiny = false, tinyPass = false;
    const bool twoSided = (sh.flags & SF_DOUBLE_SIDED) != 0;
    const double keep = 1.0 - eps;
    for (uint32_t k = 0; k < sh.numTris; ++k) {
        if ((bits & (B_VIS_ANY | B_VIS_FRONT)) == (B_VIS_ANY | B_VIS_FRONT)) break;
        const uint32_t* tri = &s.tris[3 * size_t(sh.firstTri + k)];
        const float *p0 = &s.verts[3 * size_t(tri[0])], *p1 = &s.verts[3 * size_t(tri[1])],
                    *p2 = &s.verts[3 * size_t(tri[2])];
        const bool gpu = twoSided || frontFacing(s, cam, p0, p1, p2);
        if (!gpu && (bits & B_VIS_ANY)) continue;  // a back face cannot add information any more
        const ViewVert v[3] = {toView(cam, p0), toView(cam, p1), toView(cam, p2)};
        ScreenVert sv[4];
        const int n = clipProject(cam, v, sv);
        for (int f = 1; f + 1 < n; ++f) {
            const auto r = rasterize(sv[0], sv[f], sv[f + 1], t.w, t.h, [&](int p, double iz) {
                bits |= B_COVERED;
                if (gpu) bits |= B_COVERED_FRONT;
                if (iz >= t.depth[p] * keep) {
                    bits |= B_VIS_ANY;
                    if (gpu) bits |= B_VIS_FRONT;
                    return true;
                }
                return false;
            });
            if (r.inViewport) bits |= B_IN_VIEW;
            if (r.tiny) {
                tiny = true;
                if (r.nearestIz >= t.depth[r.probePixel] * keep) tinyPass = true;
            }
        }
    }
    if (!(bits & B_COVERED) && tiny) {
        bits |= B_SUBPIXEL;
        if (tinyPass) bits |= B_SUBPIXEL_PASS;
    }
    return bits;
}

struct RenderStats {
    size_t shapesInFrustum = 0, skippedOccluded = 0;
    uint64_t pixels = 0, backPixels = 0, emptyPixels = 0;
};

std::vector<uint8_t> renderView(const Scene& s, const Camera& cam, const RenderOptions& o, RenderStats& stats) {
    Target t(cam.width, cam.height, o.validity);
    std::vector<uint32_t> list;
    for (uint32_t i = 0; i < s.shapes.size(); ++i)
        if (cam.sphereVisible(s.shapes[i].cull)) list.push_back(i);
    stats.shapesInFrustum += list.size();
    drawOccluders(s, cam, list, o, t);
    std::vector<uint8_t> bits(s.shapes.size(), 0);
    TileDepth tiles;
    if (o.skipOccluded) {
        tiles.tw = (cam.width + TileDepth::T - 1) / TileDepth::T;
        tiles.th = (cam.height + TileDepth::T - 1) / TileDepth::T;
        tiles.minIz.assign(size_t(tiles.tw) * tiles.th, 1e30f);
        for (int y = 0; y < cam.height; ++y)
            for (int x = 0; x < cam.width; ++x) {
                float& m = tiles.minIz[size_t(y / TileDepth::T) * tiles.tw + x / TileDepth::T];
                m = std::min(m, t.depth[size_t(y) * cam.width + x]);
            }
    }
    const double keep = 1.0 - o.eps;
    for (const uint32_t si : list) {
        const Shape& sh = s.shapes[si];
        if (o.skipOccluded && boxOccluded(cam, sh.boxMin, sh.boxMax, tiles, cam.width, cam.height, keep)) {
            ++stats.skippedOccluded;
            continue;
        }
        bits[si] = testShape(s, cam, sh, t, o.eps);
    }
    stats.pixels += t.depth.size();
    if (o.validity)
        for (size_t p = 0; p < t.depthAll.size(); ++p) {
            if (t.depthAll[p] == 0.f) ++stats.emptyPixels;
            else if (t.back[p]) ++stats.backPixels;
        }
    return bits;
}

// Six 90-degree faces; right = forward x up keeps the camera convention right x forward = up.
std::array<std::pair<D3, D3>, 6> cubeFaces() {
    const D3 z{0, 0, 1}, y{0, 1, 0};
    return {std::pair{D3{1, 0, 0}, z}, std::pair{D3{-1, 0, 0}, z}, std::pair{D3{0, 1, 0}, z},
            std::pair{D3{0, -1, 0}, z}, std::pair{D3{0, 0, 1}, y}, std::pair{D3{0, 0, -1}, y}};
}

std::vector<uint8_t> renderCube(const Scene& s, D3 point, int faceSize, double nearZ, const RenderOptions& o,
                                RenderStats& stats) {
    std::vector<uint8_t> bits(s.shapes.size(), 0);
    for (const auto& [fwd, up] : cubeFaces()) {
        const Camera cam = makeCamera(point, cross(fwd, up), up, fwd, 1.0, 1.0, faceSize, faceSize, nearZ);
        const auto face = renderView(s, cam, o, stats);
        for (size_t i = 0; i < bits.size(); ++i) bits[i] |= face[i];
    }
    return bits;
}


#ifdef _WIN32
// ---------------------------------------------------------------------------------------------
// GPU cube renderer (request "pvs": {"gpu": "hardware" | "warp"}): the same per-shape bits as renderCube for the rules
// built from B_VIS_ANY and B_SUBPIXEL_PASS (depth_probe), and the same back and empty pixel counts for the inside rule.
// Per face:
//  - depth: every SF_OCCLUDER triangle that writes depth and faces the camera (or is two-sided), reversed depth
//    nearZ / z (D32, GREATER), as drawOccluders' `depth`;
//  - validity: every SF_OCCLUDER triangle of either facing into a second depth buffer, with a back flag per pixel, as
//    `depthAll` and `back`; a compute pass counts back and empty pixels;
//  - test: every triangle of every shape, no depth test; a pixel whose 1/z reaches the occluder depth * keep sets the
//    shape's VIS_ANY bit (testShape);
//  - probes: a compute pass over every triangle; one in view whose screen footprint is under a pixel (rasterize's
//    `tiny`) probes its centroid pixel with its nearest 1/z and sets SUBPIXEL_PASS. Unlike the CPU it probes even when
//    another triangle of the shape covered a pixel centre, and a triangle crossing the near plane sets it outright: both
//    only keep more visible.
// Rasterization follows D3D's top-left rule where the CPU covers pixel centres on shared edges inclusively; the
// self-test and the CPU comparison bound the difference.
using Microsoft::WRL::ComPtr;

constexpr const char* kGpuShaders = R"(
cbuffer Face : register(b0) {
    float4 Pos;    // camera position, nearZ
    float4 Right;  // right axis, 1 / tanX
    float4 Up;     // up axis, 1 / tanY
    float4 Fwd;    // forward axis, keep = 1 - eps
    uint4 Info;    // triangles, width, height, ccwFront
    uint4 Extra;   // threads per row of the probe dispatch (at most 65,535 groups per dimension), first triangle of the draw
};
StructuredBuffer<float3> Verts : register(t0);
StructuredBuffer<uint> Tris : register(t1);
StructuredBuffer<uint> TriInfo : register(t2);   // shape << 8 | bit 0 writes depth, bit 1 two-sided, bit 2 occluder
StructuredBuffer<float4> Planes : register(t3);  // unit normal of the triangle (cross(v1 - v0, v2 - v0)), w unused
Texture2D<float> Depth : register(t4);           // test pass: the occluder depth
Texture2D<float> DepthAll : register(t5);        // count pass
Texture2D<uint> Back : register(t6);             // count pass
RWStructuredBuffer<uint> VisBits : register(u1);
RWStructuredBuffer<uint> SubBits : register(u2);
RWStructuredBuffer<uint> Counts : register(u3);  // back pixels, empty pixels

float3 ViewOf(float3 p) {
    float3 d = p - Pos.xyz;
    return float3(dot(d, Right.xyz), dot(d, Up.xyz), dot(d, Fwd.xyz));
}
bool Front(uint tri) {
    // Relative to the triangle's own vertex: a world plane offset cancels catastrophically in float far from the origin
    // (Ustengrav02 is about 10,000 units out), which turned back faces into depth writers.
    float side = dot(Planes[tri].xyz, Pos.xyz - Verts[Tris[3 * tri]]);
    return Info.w != 0 ? side > 0 : side < 0;
}
struct VSOut { float4 pos : SV_Position; };
// Indexed draws: the post-transform cache reuses shared vertices (vertex pulling ran three vertex shaders per triangle).
VSOut VS(float3 p : POSITION) {
    float3 v = ViewOf(p);
    VSOut o;
    // NDC depth nearZ / z: 1 at the near plane, toward 0 far away; D3D clips z < nearZ (depth above 1) and w <= 0.
    o.pos = float4(v.x * Right.w, v.y * Up.w, Pos.w, v.z);
    return o;
}
void PSDepth(VSOut i, uint prim : SV_PrimitiveID) {
    uint tri = prim + Extra.y;
    uint info = TriInfo[tri];
    if ((info & 1) == 0) discard;
    if ((info & 2) == 0 && !Front(tri)) discard;
}
uint PSValidity(VSOut i, uint prim : SV_PrimitiveID) : SV_Target {
    uint tri = prim + Extra.y;
    uint info = TriInfo[tri];
    if ((info & 4) == 0) discard;
    return ((info & 2) != 0 || Front(tri)) ? 0u : 1u;
}
void PSTest(VSOut i, uint prim : SV_PrimitiveID) {
    // The farthest occluder of the 3 x 3 pixels around: D3D's top-left rule leaves out pixel centres on an edge that the
    // CPU rasterizer covers, so a one-pixel gap the CPU sees through can sit beside the pixel tested here.
    int2 at = int2(i.pos.xy);
    float occluder = 1;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            int2 q = clamp(at + int2(dx, dy), int2(0, 0), int2(int(Info.y) - 1, int(Info.z) - 1));
            occluder = min(occluder, Depth.Load(int3(q, 0)));
        }
    if (i.pos.z >= occluder * Fwd.w) {
        uint shape = TriInfo[prim + Extra.y] >> 8;
        InterlockedOr(VisBits[shape >> 5], 1u << (shape & 31));
    }
}
[numthreads(8, 8, 1)]
void CSCount(uint3 id : SV_DispatchThreadID) {
    if (id.x >= Info.y || id.y >= Info.z) return;
    float d = DepthAll.Load(int3(id.xy, 0));
    if (d == 0) InterlockedAdd(Counts[1], 1);
    else if (Back.Load(int3(id.xy, 0)) != 0) InterlockedAdd(Counts[0], 1);
}
[numthreads(64, 1, 1)]
void CSProbe(uint3 id : SV_DispatchThreadID) {
    uint tri = id.y * Extra.x + id.x;
    if (tri >= Info.x) return;
    float3 v[3];
    uint behind = 0;
    for (uint k = 0; k < 3; ++k) {
        v[k] = ViewOf(Verts[Tris[3 * tri + k]]);
        behind += v[k].z < Pos.w ? 1 : 0;
    }
    // Rejected when all three vertices lie outside one frustum plane, near plane first, as clipProject does.
    if (behind == 3) return;
    float tx = 1 / Right.w, ty = 1 / Up.w;
    bool l = true, r = true, b = true, t = true;
    for (uint j = 0; j < 3; ++j) {
        l = l && v[j].x + v[j].z * tx < 0;
        r = r && v[j].z * tx - v[j].x < 0;
        b = b && v[j].y + v[j].z * ty < 0;
        t = t && v[j].z * ty - v[j].y < 0;
    }
    if (l || r || b || t) return;
    uint shape = TriInfo[tri] >> 8;
    float W = Info.y, H = Info.z;
    if (behind > 0) {
        // Crossing the near plane and not outside the frustum: within nearZ of the camera, so the margin keeps its chunk
        // anyway; keep it here too.
        InterlockedOr(SubBits[shape >> 5], 1u << (shape & 31));
        return;
    }
    float2 sp[3];
    float nearest = 0;
    for (uint j = 0; j < 3; ++j) {
        float iz = 1 / v[j].z;
        sp[j] = float2((v[j].x * iz * Right.w + 1) * 0.5 * W, (1 - v[j].y * iz * Up.w) * 0.5 * H);
        nearest = max(nearest, iz);
    }
    float minx = min(sp[0].x, min(sp[1].x, sp[2].x)), maxx = max(sp[0].x, max(sp[1].x, sp[2].x));
    float miny = min(sp[0].y, min(sp[1].y, sp[2].y)), maxy = max(sp[0].y, max(sp[1].y, sp[2].y));
    if (maxx < 0 || minx > W || maxy < 0 || miny > H) return;
    float area = (sp[1].x - sp[0].x) * (sp[2].y - sp[0].y) - (sp[2].x - sp[0].x) * (sp[1].y - sp[0].y);
    if (!(abs(area) * 0.5 < 1 || maxx - minx < 1 || maxy - miny < 1)) return;
    int px = clamp(int((sp[0].x + sp[1].x + sp[2].x) / 3), 0, int(Info.y) - 1);
    int py = clamp(int((sp[0].y + sp[1].y + sp[2].y) / 3), 0, int(Info.z) - 1);
    if (nearest * Pos.w >= Depth.Load(int3(px, py, 0)) * Fwd.w)
        InterlockedOr(SubBits[shape >> 5], 1u << (shape & 31));
}
)";

class GpuCube {
public:
    // duty: the share of wall time the bake may keep the GPU busy (1 = flat out). A game shares the GPU with it: every
    // pass is cut into draws of at most kBatch triangles, flushed one by one so the scheduler can interleave the game's
    // frames, and after each point the bake idles until its GPU time is at most `duty` of the time passed (regress144:
    // one 135 ms frame while a full-speed bake ran beside the game).
    static constexpr uint32_t kBatch = 262144;
    GpuCube(const Scene& s, int face, bool warp, double duty = 1.0) : scene_(s), face_(face), duty_(std::clamp(duty, 0.05, 1.0)) {
        const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_0};
        HRESULT hr = D3D11CreateDevice(nullptr, warp ? D3D_DRIVER_TYPE_WARP : D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, levels, 1,
                                       D3D11_SDK_VERSION, &device_, nullptr, &context_);
        require(SUCCEEDED(hr), "GPU previs: no Direct3D 11 device");
        ComPtr<IDXGIDevice> dxgi;
        if (SUCCEEDED(device_.As(&dxgi))) dxgi->SetGPUThreadPriority(-7);  // yield to a running game
        compile();
        upload();
        targets();
    }
    // renderCube for one point: per-shape bits (B_VIS_ANY, B_SUBPIXEL | B_SUBPIXEL_PASS) and the pixel counts.
    std::vector<uint8_t> cube(D3 point, double nearZ, double eps, RenderStats& stats) {
        const auto begin = std::chrono::steady_clock::now();
        const UINT zero[4] = {0, 0, 0, 0};
        context_->ClearUnorderedAccessViewUint(visUav_.Get(), zero);
        context_->ClearUnorderedAccessViewUint(subUav_.Get(), zero);
        context_->ClearUnorderedAccessViewUint(countUav_.Get(), zero);
        for (const auto& [fwd, up] : cubeFaces()) {
            const Camera cam = makeCamera(point, cross(fwd, up), up, fwd, 1.0, 1.0, face_, face_, nearZ);
            face(cam, 1.0 - eps);
        }
        const uint32_t words = static_cast<uint32_t>((scene_.shapes.size() + 31) / 32);
        std::vector<uint32_t> vis(words), sub(words), counts(2);
        read(visBuf_.Get(), vis.data(), words * 4);
        read(subBuf_.Get(), sub.data(), words * 4);
        read(countBuf_.Get(), counts.data(), 8);
        std::vector<uint8_t> bits(scene_.shapes.size(), 0);
        for (size_t i = 0; i < bits.size(); ++i) {
            if ((vis[i / 32] >> (i % 32)) & 1) bits[i] |= B_VIS_ANY;
            if ((sub[i / 32] >> (i % 32)) & 1) bits[i] |= B_SUBPIXEL | B_SUBPIXEL_PASS;
        }
        stats.pixels += uint64_t(6) * face_ * face_;
        stats.backPixels += counts[0];
        stats.emptyPixels += counts[1];
        if (duty_ < 1.0) {
            // The readbacks above waited for the GPU, so the time since `begin` bounds this point's GPU time.
            const double busy = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
            std::this_thread::sleep_for(std::chrono::duration<double>(busy * (1.0 - duty_) / duty_));
        }
        return bits;
    }

private:
    struct alignas(16) FaceParams { float pos[4], right[4], up[4], fwd[4]; uint32_t info[4], extra[4]; };

    ComPtr<ID3DBlob> blob(const char* entry, const char* target) {
        ComPtr<ID3DBlob> code, errors;
        const HRESULT hr = D3DCompile(kGpuShaders, std::strlen(kGpuShaders), "previs", nullptr, nullptr, entry, target,
                                      D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &errors);
        require(SUCCEEDED(hr), std::string("GPU previs shader ") + entry + ": " +
                                   (errors ? static_cast<const char*>(errors->GetBufferPointer()) : "compile failed"));
        return code;
    }
    void compile() {
        auto vs = blob("VS", "vs_5_0");
        require(SUCCEEDED(device_->CreateVertexShader(vs->GetBufferPointer(), vs->GetBufferSize(), nullptr, &vs_)), "GPU previs: VS");
        const D3D11_INPUT_ELEMENT_DESC position{"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0};
        require(SUCCEEDED(device_->CreateInputLayout(&position, 1, vs->GetBufferPointer(), vs->GetBufferSize(), &layout_)), "GPU previs: input layout");
        auto pd = blob("PSDepth", "ps_5_0"), pv = blob("PSValidity", "ps_5_0"), pt = blob("PSTest", "ps_5_0");
        require(SUCCEEDED(device_->CreatePixelShader(pd->GetBufferPointer(), pd->GetBufferSize(), nullptr, &psDepth_)) &&
                    SUCCEEDED(device_->CreatePixelShader(pv->GetBufferPointer(), pv->GetBufferSize(), nullptr, &psValidity_)) &&
                    SUCCEEDED(device_->CreatePixelShader(pt->GetBufferPointer(), pt->GetBufferSize(), nullptr, &psTest_)),
                "GPU previs: pixel shaders");
        auto cc = blob("CSCount", "cs_5_0"), cp = blob("CSProbe", "cs_5_0");
        require(SUCCEEDED(device_->CreateComputeShader(cc->GetBufferPointer(), cc->GetBufferSize(), nullptr, &csCount_)) &&
                    SUCCEEDED(device_->CreateComputeShader(cp->GetBufferPointer(), cp->GetBufferSize(), nullptr, &csProbe_)),
                "GPU previs: compute shaders");
        D3D11_RASTERIZER_DESC rd{};
        rd.FillMode = D3D11_FILL_SOLID;
        rd.CullMode = D3D11_CULL_NONE;  // facing is decided per triangle from its world plane, as the CPU does
        rd.DepthClipEnable = TRUE;
        require(SUCCEEDED(device_->CreateRasterizerState(&rd, &raster_)), "GPU previs: rasterizer state");
        D3D11_DEPTH_STENCIL_DESC dd{};
        dd.DepthEnable = TRUE;
        dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
        dd.DepthFunc = D3D11_COMPARISON_GREATER;
        require(SUCCEEDED(device_->CreateDepthStencilState(&dd, &depthWrite_)), "GPU previs: depth state");
        dd.DepthEnable = FALSE;
        dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
        require(SUCCEEDED(device_->CreateDepthStencilState(&dd, &depthOff_)), "GPU previs: depth-off state");
        D3D11_BUFFER_DESC cb{};
        cb.ByteWidth = sizeof(FaceParams);
        cb.Usage = D3D11_USAGE_DYNAMIC;
        cb.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        cb.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        require(SUCCEEDED(device_->CreateBuffer(&cb, nullptr, &params_)), "GPU previs: constant buffer");
    }
    template <class T>
    void structured(const std::vector<T>& data, ComPtr<ID3D11Buffer>& buffer, ComPtr<ID3D11ShaderResourceView>& view) {
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = static_cast<UINT>(std::max<size_t>(1, data.size()) * sizeof(T));
        bd.Usage = D3D11_USAGE_IMMUTABLE;
        bd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        bd.StructureByteStride = sizeof(T);
        std::vector<T> padded = data;
        if (padded.empty()) padded.resize(1);
        D3D11_SUBRESOURCE_DATA init{padded.data(), 0, 0};
        require(SUCCEEDED(device_->CreateBuffer(&bd, &init, &buffer)), "GPU previs: scene buffer");
        require(SUCCEEDED(device_->CreateShaderResourceView(buffer.Get(), nullptr, &view)), "GPU previs: scene view");
    }
    void upload() {
        const auto& s = scene_;
        triangles_ = static_cast<uint32_t>(s.tris.size() / 3);
        const uint32_t groups = std::max<uint32_t>(1, (triangles_ + 63) / 64);
        probeColumns_ = std::min<uint32_t>(groups, 65535);
        probeRows_ = (groups + probeColumns_ - 1) / probeColumns_;
        require(s.shapes.size() < (1u << 24), "GPU previs: too many shapes");
        std::vector<std::array<float, 3>> verts(s.verts.size() / 3);
        for (size_t i = 0; i < verts.size(); ++i) verts[i] = {s.verts[3 * i], s.verts[3 * i + 1], s.verts[3 * i + 2]};
        std::vector<uint32_t> info(triangles_, 0);
        std::vector<std::array<float, 4>> planes(triangles_, std::array<float, 4>{0, 0, 0, 0});
        for (uint32_t si = 0; si < s.shapes.size(); ++si) {
            const Shape& sh = s.shapes[si];
            uint32_t flags = 0;
            if (sh.flags & SF_OCCLUDER) flags |= 4u | 1u;  // pvs renders with occluderMask SF_OCCLUDER
            if (sh.flags & SF_DOUBLE_SIDED) flags |= 2u;
            for (uint32_t k = 0; k < sh.numTris; ++k) {
                const uint32_t t = sh.firstTri + k;
                info[t] = (si << 8) | flags;
                const float *p0 = &s.verts[3 * size_t(s.tris[3 * size_t(t)])], *p1 = &s.verts[3 * size_t(s.tris[3 * size_t(t) + 1])],
                            *p2 = &s.verts[3 * size_t(s.tris[3 * size_t(t) + 2])];
                const D3 a = d3(p0), n = normalized(cross(d3(p1) - a, d3(p2) - a));
                planes[t] = {float(n.x), float(n.y), float(n.z), 0.f};
            }
        }
        structured(verts, verts_, vertsView_);
        structured(s.tris, tris_, trisView_);
        const auto plain = [&](const void* data, size_t bytes, UINT bind, ComPtr<ID3D11Buffer>& buffer) {
            D3D11_BUFFER_DESC bd{};
            bd.ByteWidth = static_cast<UINT>(std::max<size_t>(bytes, 16));
            bd.Usage = D3D11_USAGE_IMMUTABLE;
            bd.BindFlags = bind;
            std::vector<uint8_t> padded(bd.ByteWidth, 0);
            if (bytes) std::memcpy(padded.data(), data, bytes);
            D3D11_SUBRESOURCE_DATA init{padded.data(), 0, 0};
            require(SUCCEEDED(device_->CreateBuffer(&bd, &init, &buffer)), "GPU previs: vertex or index buffer");
        };
        plain(verts.data(), verts.size() * sizeof(verts[0]), D3D11_BIND_VERTEX_BUFFER, vertexBuffer_);
        plain(s.tris.data(), s.tris.size() * sizeof(uint32_t), D3D11_BIND_INDEX_BUFFER, indexBuffer_);
        structured(info, info_, infoView_);
        structured(planes, planes_, planesView_);
        const auto rw = [&](UINT count, ComPtr<ID3D11Buffer>& buffer, ComPtr<ID3D11UnorderedAccessView>& uav) {
            D3D11_BUFFER_DESC bd{};
            bd.ByteWidth = std::max<UINT>(1, count) * 4;
            bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
            bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
            bd.StructureByteStride = 4;
            require(SUCCEEDED(device_->CreateBuffer(&bd, nullptr, &buffer)), "GPU previs: result buffer");
            require(SUCCEEDED(device_->CreateUnorderedAccessView(buffer.Get(), nullptr, &uav)), "GPU previs: result view");
        };
        const UINT words = static_cast<UINT>((s.shapes.size() + 31) / 32);
        rw(words, visBuf_, visUav_);
        rw(words, subBuf_, subUav_);
        rw(2, countBuf_, countUav_);
    }
    void depthTarget(ComPtr<ID3D11Texture2D>& tex, ComPtr<ID3D11DepthStencilView>& dsv, ComPtr<ID3D11ShaderResourceView>& srv) {
        D3D11_TEXTURE2D_DESC td{};
        td.Width = td.Height = static_cast<UINT>(face_);
        td.MipLevels = td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R32_TYPELESS;
        td.SampleDesc.Count = 1;
        td.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
        require(SUCCEEDED(device_->CreateTexture2D(&td, nullptr, &tex)), "GPU previs: depth texture");
        D3D11_DEPTH_STENCIL_VIEW_DESC dv{};
        dv.Format = DXGI_FORMAT_D32_FLOAT;
        dv.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
        require(SUCCEEDED(device_->CreateDepthStencilView(tex.Get(), &dv, &dsv)), "GPU previs: depth view");
        D3D11_SHADER_RESOURCE_VIEW_DESC sv{};
        sv.Format = DXGI_FORMAT_R32_FLOAT;
        sv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        sv.Texture2D.MipLevels = 1;
        require(SUCCEEDED(device_->CreateShaderResourceView(tex.Get(), &sv, &srv)), "GPU previs: depth read view");
    }
    void targets() {
        depthTarget(depth_, depthDsv_, depthSrv_);
        depthTarget(depthAll_, depthAllDsv_, depthAllSrv_);
        D3D11_TEXTURE2D_DESC td{};
        td.Width = td.Height = static_cast<UINT>(face_);
        td.MipLevels = td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R8_UINT;
        td.SampleDesc.Count = 1;
        td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        require(SUCCEEDED(device_->CreateTexture2D(&td, nullptr, &back_)) &&
                    SUCCEEDED(device_->CreateRenderTargetView(back_.Get(), nullptr, &backRtv_)) &&
                    SUCCEEDED(device_->CreateShaderResourceView(back_.Get(), nullptr, &backSrv_)),
                "GPU previs: back-face target");
    }
    void setBatch(uint32_t first) {
        fp_.extra[1] = first;
        D3D11_MAPPED_SUBRESOURCE m{};
        require(SUCCEEDED(context_->Map(params_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m)), "GPU previs: map constants");
        std::memcpy(m.pData, &fp_, sizeof(fp_));
        context_->Unmap(params_.Get(), 0);
    }
    void face(const Camera& cam, double keep) {
        FaceParams& fp = fp_;
        fp = FaceParams{};
        const auto put = [](float* out, D3 v, double w) { out[0] = float(v.x); out[1] = float(v.y); out[2] = float(v.z); out[3] = float(w); };
        put(fp.pos, cam.pos, cam.nearZ);
        put(fp.right, cam.right, 1.0 / cam.tanX);
        put(fp.up, cam.up, 1.0 / cam.tanY);
        put(fp.fwd, cam.fwd, keep);
        fp.info[0] = triangles_;
        fp.info[1] = static_cast<uint32_t>(cam.width);
        fp.info[2] = static_cast<uint32_t>(cam.height);
        fp.info[3] = scene_.ccwFront ? 1u : 0u;
        fp.extra[0] = probeColumns_ * 64;
        D3D11_MAPPED_SUBRESOURCE m{};
        require(SUCCEEDED(context_->Map(params_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m)), "GPU previs: map constants");
        std::memcpy(m.pData, &fp, sizeof(fp));
        context_->Unmap(params_.Get(), 0);

        ID3D11Buffer* cbs[] = {params_.Get()};
        ID3D11ShaderResourceView* scene[] = {vertsView_.Get(), trisView_.Get(), infoView_.Get(), planesView_.Get()};
        const D3D11_VIEWPORT vp{0, 0, float(cam.width), float(cam.height), 0, 1};
        context_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        context_->IASetInputLayout(layout_.Get());
        const UINT stride = 12, offset = 0;
        ID3D11Buffer* vb = vertexBuffer_.Get();
        context_->IASetVertexBuffers(0, 1, &vb, &stride, &offset);
        context_->IASetIndexBuffer(indexBuffer_.Get(), DXGI_FORMAT_R32_UINT, 0);
        context_->VSSetShader(vs_.Get(), nullptr, 0);
        context_->VSSetConstantBuffers(0, 1, cbs);
        context_->VSSetShaderResources(0, 4, scene);
        context_->PSSetConstantBuffers(0, 1, cbs);
        context_->PSSetShaderResources(0, 4, scene);
        context_->RSSetState(raster_.Get());
        context_->RSSetViewports(1, &vp);
        // Draws of at most kBatch triangles, each flushed: SV_PrimitiveID restarts at 0 in every draw, so the shaders add
        // the batch's first triangle (FaceParams extra[1]).
        const auto drawAll = [&] {
            for (uint32_t first = 0; first < triangles_; first += kBatch) {
                const uint32_t count = std::min(kBatch, triangles_ - first);
                setBatch(first);
                context_->DrawIndexed(count * 3, first * 3, 0);
                context_->Flush();
            }
        };
        ID3D11ShaderResourceView* none[3] = {nullptr, nullptr, nullptr};

        // Occluder depth.
        context_->ClearDepthStencilView(depthDsv_.Get(), D3D11_CLEAR_DEPTH, 0.f, 0);
        context_->OMSetRenderTargets(0, nullptr, depthDsv_.Get());
        context_->OMSetDepthStencilState(depthWrite_.Get(), 0);
        context_->PSSetShader(psDepth_.Get(), nullptr, 0);
        drawAll();
        // Validity: nearest occluder surface of either facing and whether it is a back face.
        const float clear[4] = {0, 0, 0, 0};
        context_->ClearDepthStencilView(depthAllDsv_.Get(), D3D11_CLEAR_DEPTH, 0.f, 0);
        context_->ClearRenderTargetView(backRtv_.Get(), clear);
        ID3D11RenderTargetView* rtv[] = {backRtv_.Get()};
        context_->OMSetRenderTargets(1, rtv, depthAllDsv_.Get());
        context_->PSSetShader(psValidity_.Get(), nullptr, 0);
        drawAll();
        // Test: every triangle against the occluder depth.
        ID3D11UnorderedAccessView* uavs[] = {visUav_.Get()};
        context_->OMSetRenderTargetsAndUnorderedAccessViews(0, nullptr, nullptr, 1, 1, uavs, nullptr);
        context_->OMSetDepthStencilState(depthOff_.Get(), 0);
        ID3D11ShaderResourceView* depthRead[] = {depthSrv_.Get()};
        context_->PSSetShaderResources(4, 1, depthRead);
        context_->PSSetShader(psTest_.Get(), nullptr, 0);
        drawAll();
        context_->PSSetShaderResources(4, 3, none);
        context_->OMSetRenderTargetsAndUnorderedAccessViews(0, nullptr, nullptr, 0, 0, nullptr, nullptr);
        // Counts and sub-pixel probes.
        setBatch(0);
        context_->CSSetConstantBuffers(0, 1, cbs);
        context_->CSSetShaderResources(0, 4, scene);
        ID3D11ShaderResourceView* reads[] = {depthSrv_.Get(), depthAllSrv_.Get(), backSrv_.Get()};
        context_->CSSetShaderResources(4, 3, reads);
        ID3D11UnorderedAccessView* csUavs[] = {subUav_.Get(), countUav_.Get()};
        context_->CSSetUnorderedAccessViews(2, 2, csUavs, nullptr);
        context_->CSSetShader(csCount_.Get(), nullptr, 0);
        context_->Dispatch((cam.width + 7) / 8, (cam.height + 7) / 8, 1);
        context_->CSSetShader(csProbe_.Get(), nullptr, 0);
        context_->Dispatch(probeColumns_, probeRows_, 1);
        ID3D11UnorderedAccessView* noUavs[2] = {nullptr, nullptr};
        context_->CSSetUnorderedAccessViews(2, 2, noUavs, nullptr);
        context_->CSSetShaderResources(4, 3, none);
    }
    // A staging copy per source buffer, with the source's own description (structured buffers copy to structured).
    void read(ID3D11Buffer* source, void* out, UINT bytes) {
        auto& staging = staging_[source];
        if (!staging) {
            D3D11_BUFFER_DESC sd{};
            source->GetDesc(&sd);
            sd.Usage = D3D11_USAGE_STAGING;
            sd.BindFlags = 0;
            sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            require(SUCCEEDED(device_->CreateBuffer(&sd, nullptr, &staging)), "GPU previs: staging buffer");
        }
        context_->CopyResource(staging.Get(), source);
        D3D11_MAPPED_SUBRESOURCE m{};
        require(SUCCEEDED(context_->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m)), "GPU previs: read back");
        std::memcpy(out, m.pData, bytes);
        context_->Unmap(staging.Get(), 0);
    }

    const Scene& scene_;
    int face_ = 128;
    uint32_t triangles_ = 0, probeColumns_ = 1, probeRows_ = 1;
    double duty_ = 1.0;
    FaceParams fp_{};
    ComPtr<ID3D11Device> device_;
    ComPtr<ID3D11DeviceContext> context_;
    ComPtr<ID3D11VertexShader> vs_;
    ComPtr<ID3D11InputLayout> layout_;
    ComPtr<ID3D11Buffer> vertexBuffer_, indexBuffer_;
    ComPtr<ID3D11PixelShader> psDepth_, psValidity_, psTest_;
    ComPtr<ID3D11ComputeShader> csCount_, csProbe_;
    ComPtr<ID3D11RasterizerState> raster_;
    ComPtr<ID3D11DepthStencilState> depthWrite_, depthOff_;
    ComPtr<ID3D11Buffer> params_, verts_, tris_, info_, planes_, visBuf_, subBuf_, countBuf_;
    std::map<ID3D11Buffer*, ComPtr<ID3D11Buffer>> staging_;
    ComPtr<ID3D11ShaderResourceView> vertsView_, trisView_, infoView_, planesView_;
    ComPtr<ID3D11UnorderedAccessView> visUav_, subUav_, countUav_;
    ComPtr<ID3D11Texture2D> depth_, depthAll_, back_;
    ComPtr<ID3D11DepthStencilView> depthDsv_, depthAllDsv_;
    ComPtr<ID3D11ShaderResourceView> depthSrv_, depthAllSrv_, backSrv_;
    ComPtr<ID3D11RenderTargetView> backRtv_;
};
#endif

// Nearest lighting-shader surface (front or two-sided), for validating pose and FOV.
void debugRender(const Scene& s, const Camera& cam, const fs::path& prefix) {
    const size_t n = size_t(cam.width) * cam.height;
    std::vector<float> depth(n, 0.f);
    std::vector<uint32_t> id(n, 0);
    for (uint32_t si = 0; si < s.shapes.size(); ++si) {
        const Shape& sh = s.shapes[si];
        if (!(sh.flags & SF_LIGHTING) || !cam.sphereVisible(sh.cull)) continue;
        const bool twoSided = (sh.flags & SF_DOUBLE_SIDED) != 0;
        for (uint32_t k = 0; k < sh.numTris; ++k) {
            const uint32_t* tri = &s.tris[3 * size_t(sh.firstTri + k)];
            const float *p0 = &s.verts[3 * size_t(tri[0])], *p1 = &s.verts[3 * size_t(tri[1])],
                        *p2 = &s.verts[3 * size_t(tri[2])];
            if (!twoSided && !frontFacing(s, cam, p0, p1, p2)) continue;
            const ViewVert v[3] = {toView(cam, p0), toView(cam, p1), toView(cam, p2)};
            ScreenVert sv[4];
            const int m = clipProject(cam, v, sv);
            for (int f = 1; f + 1 < m; ++f)
                rasterize(sv[0], sv[f], sv[f + 1], cam.width, cam.height, [&](int p, double iz) {
                    if (iz > depth[p]) {
                        depth[p] = static_cast<float>(iz);
                        id[p] = si + 1;
                    }
                    return false;
                });
        }
    }
    // Depth as uint16 log2 code (z = 2^(code/2048)); 0 = no surface.
    std::vector<uint16_t> code(n, 0);
    for (size_t p = 0; p < n; ++p)
        if (depth[p] > 0)
            code[p] = static_cast<uint16_t>(std::clamp(std::lround(std::log2(1.0 / depth[p]) * 2048.0), 1L, 65535L));
    auto depthFile = prefix, idFile = prefix;
    depthFile += ".depth"; idFile += ".ids";
    std::ofstream d(depthFile, std::ios::binary);
    d.write(reinterpret_cast<const char*>(code.data()), std::streamsize(code.size() * sizeof(uint16_t)));
    std::ofstream i(idFile, std::ios::binary);
    i.write(reinterpret_cast<const char*>(id.data()), std::streamsize(id.size() * sizeof(uint32_t)));
    require(bool(d) && bool(i), "Cannot write debug render " + utf8(prefix));
}

// Nearest opaque (occluder-flagged) triangle along a ray, either facing (Moller-Trumbore).
std::pair<int, double> raycast(const Scene& s, D3 origin, D3 dir) {
    int best = -1;
    double bestT = 1e30;
    for (uint32_t si = 0; si < s.shapes.size(); ++si) {
        const Shape& sh = s.shapes[si];
        if (!(sh.flags & SF_OCCLUDER)) continue;
        const D3 c{sh.cull[0], sh.cull[1], sh.cull[2]};
        const D3 oc = c - origin;
        const double along = dot(oc, dir);
        if (along < -sh.cull[3] || dot(oc, oc) - along * along > double(sh.cull[3]) * sh.cull[3] + 1.0) continue;
        for (uint32_t k = 0; k < sh.numTris; ++k) {
            const uint32_t* tri = &s.tris[3 * size_t(sh.firstTri + k)];
            const D3 a = d3(&s.verts[3 * size_t(tri[0])]), b = d3(&s.verts[3 * size_t(tri[1])]),
                     cc = d3(&s.verts[3 * size_t(tri[2])]);
            const D3 e1 = b - a, e2 = cc - a, pv = cross(dir, e2);
            const double det = dot(e1, pv);
            if (std::abs(det) < 1e-12) continue;
            const double inv = 1.0 / det;
            const D3 tv = origin - a;
            const double u = dot(tv, pv) * inv;
            if (u < 0 || u > 1) continue;
            const D3 qv = cross(tv, e1);
            const double v = dot(dir, qv) * inv;
            if (v < 0 || u + v > 1) continue;
            const double t = dot(e2, qv) * inv;
            if (t > 1e-6 && t < bestT) { bestT = t; best = static_cast<int>(si); }
        }
    }
    return {best, best >= 0 ? bestT : -1.0};
}

void parallelFor(size_t n, unsigned threads, const std::function<void(size_t)>& fn) {
    std::atomic<size_t> next{0};
    std::exception_ptr error;
    std::mutex m;
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < std::max(1u, threads); ++t)
        pool.emplace_back([&] {
            for (size_t i; (i = next++) < n;) {
                try {
                    fn(i);
                } catch (...) {
                    std::lock_guard<std::mutex> lock(m);
                    if (!error) error = std::current_exception();
                }
            }
        });
    for (auto& t : pool) t.join();
    if (error) std::rethrow_exception(error);
}

// Previs for one view cell (box lo..lo+size): bit k is set when chunk k is visible. A chunk is visible
// when a valid sample point sees one of its shapes under `ruleMask`, or when one of its member boxes
// comes within `margin` of the box. A point whose cube sees more than `maxBack` back faces lies inside
// geometry and is ignored, unless every point of the cell is.
// Shadows: a culled chunk casts no shadow, yet a chunk the camera cannot see may shadow a surface it
// can. So every shadow-casting light (sphere x, y, z, radius) that reaches the view cell or any
// visible shape's box keeps every chunk with a member box inside its sphere.
struct PvsBake {
    std::vector<int> chunkOf;                     // shape index -> chunk index, or -1
    std::vector<std::array<double, 4>> spheres;   // chunk bound spheres
    std::vector<std::array<double, 4>> shadowLights;
    std::vector<D3> points;                       // fractions of the cell edge
    int face = 128;
    double nearZ = 15, eps = 1e-4, margin = 1024, maxBack = 0.10;
    uint8_t ruleMask = B_VIS_ANY | B_SUBPIXEL;
    bool skipOccluded = true;  // tile-depth early-out, used only when the rule permits it (exact)
    bool debugShapes = false;
};
struct PvsCellResult {
    std::vector<uint8_t> bits;
    uint32_t visible = 0, insidePoints = 0, seen = 0, shadowLights = 0;  // seen: chunks seen by a sample point
    bool allInside = false;
    std::vector<uint32_t> visibleShapes;  // "debug_shapes": the shapes a valid point saw (any shape, chunk member or not)
    std::vector<std::vector<std::pair<uint32_t, uint8_t>>> pointBits;  // "debug_shapes": per point, shapes with rule bits
};

// Distance from a point to an axis-aligned box (0 inside).
double boxDistance(const double* point, const double* lo, const double* hi) {
    double d2 = 0;
    for (int a = 0; a < 3; ++a) {
        const double v = std::max({lo[a] - point[a], 0.0, point[a] - hi[a]});
        d2 += v * v;
    }
    return std::sqrt(d2);
}

using CubeRender = std::function<std::vector<uint8_t>(D3 point, RenderStats& stats)>;

PvsCellResult bakeViewCell(const Scene& scene, const PvsBake& bake, D3 lo, double size,
                           const std::vector<D3>* cellPoints = nullptr, const CubeRender* gpu = nullptr) {
    const size_t chunkCount = bake.spheres.size(), shapeCount = scene.shapes.size();
    std::vector<uint8_t> validShapes(shapeCount, 0), anyShapes(shapeCount, 0);
    PvsCellResult r;
    bool sawValid = false;
    for (const auto& p : cellPoints ? *cellPoints : bake.points) {
        RenderOptions o;
        o.occluderMask = SF_OCCLUDER;
        o.eps = bake.eps;
        o.validity = true;
        o.skipOccluded = bake.skipOccluded && !(bake.ruleMask & (B_IN_VIEW | B_COVERED | B_SUBPIXEL | B_COVERED_FRONT));
        RenderStats st;
        const auto bits = gpu ? (*gpu)(lo + p * size, st) : renderCube(scene, lo + p * size, bake.face, bake.nearZ, o, st);
        const bool inside = double(st.backPixels) > bake.maxBack * double(std::max<uint64_t>(1, st.pixels));
        if (inside) ++r.insidePoints;
        else sawValid = true;
        if (bake.debugShapes) {
            r.pointBits.emplace_back();
            for (size_t s = 0; s < bits.size(); ++s)
                if (bits[s] & bake.ruleMask) r.pointBits.back().emplace_back(static_cast<uint32_t>(s), bits[s]);
        }
        for (size_t s = 0; s < bits.size(); ++s) {
            if (!(bits[s] & bake.ruleMask)) continue;
            anyShapes[s] = 1;
            if (!inside) validShapes[s] = 1;
        }
    }
    r.allInside = !sawValid;
    const auto& visibleShapes = sawValid ? validShapes : anyShapes;
    if (bake.debugShapes)
        for (size_t s = 0; s < shapeCount; ++s) if (visibleShapes[s]) r.visibleShapes.push_back(static_cast<uint32_t>(s));
    r.bits.assign((chunkCount + 7) / 8, 0);
    const auto keep = [&](size_t k) { r.bits[k / 8] |= uint8_t(1u << (k % 8)); };
    for (size_t s = 0; s < shapeCount; ++s)
        if (visibleShapes[s] && bake.chunkOf[s] >= 0) keep(static_cast<size_t>(bake.chunkOf[s]));
    for (size_t k = 0; k < chunkCount; ++k) r.seen += (r.bits[k / 8] >> (k % 8)) & 1;
    const double cellLo[3] = {lo.x, lo.y, lo.z}, cellHi[3] = {lo.x + size, lo.y + size, lo.z + size};
    const auto shapeBox = [&](size_t s, double* bl, double* bh) {
        for (int a = 0; a < 3; ++a) { bl[a] = scene.shapes[s].boxMin[a]; bh[a] = scene.shapes[s].boxMax[a]; }
    };
    // Margin: a chunk with any member box within `margin` of the cell stays visible. Member boxes,
    // not the chunk sphere: a merged chunk's sphere is far larger than the geometry near the cell.
    for (size_t s = 0; s < shapeCount; ++s) {
        if (bake.chunkOf[s] < 0) continue;
        double bl[3], bh[3], gap2 = 0;
        shapeBox(s, bl, bh);
        for (int a = 0; a < 3; ++a) {
            const double v = std::max({bl[a] - cellHi[a], 0.0, cellLo[a] - bh[a]});
            gap2 += v * v;
        }
        if (gap2 <= bake.margin * bake.margin) keep(static_cast<size_t>(bake.chunkOf[s]));
    }
    for (const auto& light : bake.shadowLights) {
        bool reaches = boxDistance(light.data(), cellLo, cellHi) <= light[3];
        double bl[3], bh[3];
        for (size_t s = 0; !reaches && s < shapeCount; ++s) {
            if (!visibleShapes[s]) continue;
            shapeBox(s, bl, bh);
            reaches = boxDistance(light.data(), bl, bh) <= light[3];
        }
        if (!reaches) continue;
        ++r.shadowLights;
        for (size_t s = 0; s < shapeCount; ++s) {
            if (bake.chunkOf[s] < 0) continue;
            shapeBox(s, bl, bh);
            if (boxDistance(light.data(), bl, bh) <= light[3]) keep(static_cast<size_t>(bake.chunkOf[s]));
        }
    }
    for (size_t k = 0; k < chunkCount; ++k) r.visible += (r.bits[k / 8] >> (k % 8)) & 1;
    return r;
}

std::string base64(const std::vector<uint8_t>& bytes) {
    static const char* table = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (size_t i = 0; i < bytes.size(); i += 3) {
        const uint32_t b1 = i + 1 < bytes.size() ? bytes[i + 1] : 0, b2 = i + 2 < bytes.size() ? bytes[i + 2] : 0;
        const uint32_t v = (uint32_t(bytes[i]) << 16) | (b1 << 8) | b2;
        out += table[(v >> 18) & 63];
        out += table[(v >> 12) & 63];
        out += i + 1 < bytes.size() ? table[(v >> 6) & 63] : '=';
        out += i + 2 < bytes.size() ? table[v & 63] : '=';
    }
    return out;
}

std::string hexBits(const std::vector<uint8_t>& bits) {
    static const char* digits = "0123456789abcdef";
    std::string out(bits.size() * 2, '0');
    for (size_t i = 0; i < bits.size(); ++i) {
        out[2 * i] = digits[bits[i] >> 4];
        out[2 * i + 1] = digits[bits[i] & 15];
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// Request processing

struct ViewSpec {
    std::string name;
    D3 pos, right, up, fwd;
};

ViewSpec viewSpec(const json& v) {
    ViewSpec out{v.at("name").get<std::string>(), d3(v.at("position")), d3(v.at("right")), d3(v.at("up")),
                 d3(v.at("forward"))};
    require(std::abs(dot(normalized(cross(out.right, out.fwd)), normalized(out.up)) - 1.0) < 1e-3,
            "View basis must satisfy right x forward = up: " + out.name);
    return out;
}

uint8_t occluderMask(const std::string& mode) {
    if (mode == "all_opaque") return SF_OCCLUDER;
    if (mode == "static_only") return SF_OCCLUDER | SF_STATIC;
    throw std::runtime_error("Unknown occluder mode " + mode);
}

using Clock = std::chrono::steady_clock;
double secondsSince(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// Terrain (request key "terrain", tools/terrain.py): one exterior cell's LAND heightfield as an
// opaque, single-sided static occluder facing up, as in Fallout 4's previs scene (the CK adds every
// cluster cell's LAND to the Umbra scene). Every quad uses the diagonal that gives the lower of its two
// possible surfaces, so the occluder never stands above the engine's terrain, whichever split the
// engine renders. Adds a pseudo-instance (base type LAND) so shape outputs stay indexable; call it
// after scene.ccwFront is known. Returns the triangle count.
size_t addTerrain(Scene& scene, json& instances, const json& land) {
    const int side = land.at("side");
    const double step = land.at("step");
    const auto& heights = land.at("heights");
    require(side >= 2 && heights.size() == size_t(side) * side && step > 0, "Invalid terrain heightfield");
    const double ox = land.at("origin").at(0), oy = land.at("origin").at(1);
    instances.push_back({{"ref", land.at("land")}, {"base", 0}, {"base_type", "LAND"}, {"model", ""},
                         {"editor_id", ""}, {"position", {ox, oy, 0.0}}, {"rotation", {0.0, 0.0, 0.0}}, {"scale", 1.0}});
    Shape s;
    s.instance = static_cast<int>(instances.size() - 1);
    s.path = "terrain";
    s.shader = "terrain";
    s.type = "LAND";
    s.flags = SF_OCCLUDER | SF_STATIC;
    s.firstVert = static_cast<uint32_t>(scene.verts.size() / 3);
    s.numVerts = static_cast<uint32_t>(side * side);
    for (int k = 0; k < 3; ++k) { s.boxMin[k] = 1e30f; s.boxMax[k] = -1e30f; }
    for (int j = 0; j < side; ++j)
        for (int i = 0; i < side; ++i) {
            const float p[3] = {float(ox + i * step), float(oy + j * step), heights[size_t(j) * side + i].get<float>()};
            require(std::isfinite(p[2]), "Invalid terrain height");
            for (int k = 0; k < 3; ++k) {
                scene.verts.push_back(p[k]);
                s.boxMin[k] = std::min(s.boxMin[k], p[k]);
                s.boxMax[k] = std::max(s.boxMax[k], p[k]);
            }
        }
    const D3 lo{s.boxMin[0], s.boxMin[1], s.boxMin[2]}, hi{s.boxMax[0], s.boxMax[1], s.boxMax[2]};
    const D3 mid = (lo + hi) * 0.5;
    s.sphere[0] = float(mid.x); s.sphere[1] = float(mid.y); s.sphere[2] = float(mid.z);
    s.sphere[3] = float(length(hi - lo) * 0.5 + 1.0);
    std::copy(s.sphere, s.sphere + 4, s.cull);
    s.firstTri = static_cast<uint32_t>(scene.tris.size() / 3);
    const auto at = [&](int i, int j) { return s.firstVert + uint32_t(j * side + i); };
    const auto h = [&](int i, int j) { return heights[size_t(j) * side + i].get<double>(); };
    // Counter-clockwise seen from above is front-facing when ccwFront; otherwise reverse.
    const auto tri = [&](uint32_t a, uint32_t b, uint32_t c) {
        scene.tris.push_back(a);
        scene.tris.push_back(scene.ccwFront ? b : c);
        scene.tris.push_back(scene.ccwFront ? c : b);
    };
    for (int j = 0; j + 1 < side; ++j)
        for (int i = 0; i + 1 < side; ++i) {
            const uint32_t a = at(i, j), b = at(i + 1, j), c = at(i, j + 1), d = at(i + 1, j + 1);
            if (h(i, j) + h(i + 1, j + 1) <= h(i + 1, j) + h(i, j + 1)) { tri(a, b, d); tri(a, d, c); }
            else { tri(a, b, c); tri(b, d, c); }
        }
    s.numTris = static_cast<uint32_t>(scene.tris.size() / 3 - s.firstTri);
    const size_t count = s.numTris;
    scene.shapes.push_back(std::move(s));
    return count;
}

// ---------------------------------------------------------------------------------------------
// Portal visibility prototype (request key "portals"): an Umbra-style cell-and-portal graph built from voxels, queried
// from a camera point, compared with the cube renderer at the same points.
//  1. Solid: every voxel a SF_OCCLUDER triangle overlaps (triangle-box test), except see-through shapes: a voxel fills
//     any hole smaller than itself, so a grate (iteration 4: Ustengrav02's RuinsGate01 portcullis sealed 31 of 40
//     diagnosed misses) would hide what is seen between its bars. A shape is see-through when, on the axis plane where it
//     covers most (2-unit raster), the holes the voxels would seal (uncovered areas enclosed by the shape and lying wholly
//     in voxel cells it touches) are at least `porous_holes` of its covered area. (Iteration 6 judged by covered share
//     of the touched cells and excluded 1,373 shapes, among them hall sections, walls and rubble: 260 chunks visible
//     against 179 with every shape voxelized.)
//  2. Open space: every empty voxel inside the grid. (Iteration 1 flood-filled from navmesh seeds instead; the fill
//     leaked through the dungeon shell into the surrounding void: 2.43G of 2.43G voxels.) The grid is the seeds' box
//     widened by `margin`; an object reaching outside it is always visible.
//  3. Cells: per brick of `brick` voxels, the 26-connected components of its empty voxels; a sealed component smaller
//     than `min_cell` voxels gets no cell (no camera fits). Bricks without solid voxels (air) are merged greedily into
//     boxes, one cell each: empty space blocks nothing, so a convex air box loses no culling. (Iteration 3 kept one
//     cell per air brick: 252k cells, most of them in the void around the dungeon.)
//  4. Portals: per pair of cells touching across a brick face (face, edge and corner neighbours), the box of the
//     touching voxel faces, widened by one voxel on every side. Between two air bricks the whole shared face, edge or
//     corner, without a voxel walk.
//  4a. Interior: the cells reached from the navmesh seeds through portals open over at least `interior_open` voxel
//     pairs. Objects are seen only from interior cells (an object with none keeps all its cells). Iteration 7: 80% of the
//     chunks the portals saw and the renderer did not were reached through the void around the dungeon, the backs of
//     its walls seen through gaps in its shell; a sightline through a gap into another room still reaches that room's
//     interior cells.
//  4b. Merging (Umbra's cell simplification, conservatively): two cells whose portal is open over at least `merge_open`
//     of a brick face become one cell while the merged box stays within `merge_extent` units; their portals to other
//     cells are united. A cell is assumed open inside, so merging only ever adds visibility. (Iteration 5: 42k cells,
//     about 9 ms per cube face.)
//  5. Query, per cube face: from the camera's cell, cells are reached through portals whose projection overlaps what
//     the current cell was reached with: the union of screen rectangles (rectangle mode), or a 64x64 coverage mask
//     (mask mode, as Umbra's runtime: two separate openings do not open the gap between them). Nearest cell first; each
//     portal is projected once per query. An object is visible when its box, widened by one voxel, overlaps a reached
//     cell's brick and its projection overlaps that cell's rectangle or mask.

// Akenine-Moller triangle / box overlap (separating axes: box faces, triangle normal, 9 edge cross products).
bool triBoxOverlap(const double c[3], double h, const double v0in[3], const double v1in[3], const double v2in[3]) {
    double v0[3], v1[3], v2[3];
    for (int k = 0; k < 3; ++k) { v0[k] = v0in[k] - c[k]; v1[k] = v1in[k] - c[k]; v2[k] = v2in[k] - c[k]; }
    const double e0[3] = {v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]};
    const double e1[3] = {v2[0] - v1[0], v2[1] - v1[1], v2[2] - v1[2]};
    const double e2[3] = {v0[0] - v2[0], v0[1] - v2[1], v0[2] - v2[2]};
    const auto axisTest = [&](const double a[3]) {
        const double p0 = a[0] * v0[0] + a[1] * v0[1] + a[2] * v0[2];
        const double p1 = a[0] * v1[0] + a[1] * v1[1] + a[2] * v1[2];
        const double p2 = a[0] * v2[0] + a[1] * v2[1] + a[2] * v2[2];
        const double r = h * (std::abs(a[0]) + std::abs(a[1]) + std::abs(a[2]));
        return !(std::min({p0, p1, p2}) > r || std::max({p0, p1, p2}) < -r);
    };
    const double* edges[3] = {e0, e1, e2};
    for (const double* e : edges) {
        const double ax[3][3] = {{0, -e[2], e[1]}, {e[2], 0, -e[0]}, {-e[1], e[0], 0}};
        for (const auto& a : ax) if (!axisTest(a)) return false;
    }
    for (int k = 0; k < 3; ++k)
        if (std::min({v0[k], v1[k], v2[k]}) > h || std::max({v0[k], v1[k], v2[k]}) < -h) return false;
    const double n[3] = {e0[1] * e1[2] - e0[2] * e1[1], e0[2] * e1[0] - e0[0] * e1[2], e0[0] * e1[1] - e0[1] * e1[0]};
    const double d = -(n[0] * v0[0] + n[1] * v0[1] + n[2] * v0[2]);
    const double r = h * (std::abs(n[0]) + std::abs(n[1]) + std::abs(n[2]));
    return std::abs(d) <= r;
}

struct PortalGraph {
    double origin[3]{};  // world position of voxel (0,0,0)'s low corner
    double voxel = 16;
    int nx = 0, ny = 0, nz = 0, brick = 16, bx = 0, by = 0, bz = 0;
    std::vector<uint64_t> solid, reach;  // bitsets over voxels
    std::vector<int> brickFirstCell;      // per brick: first cell id (cells of a brick are consecutive), -1 none
    std::vector<int> brickCellCount;
    std::vector<char> airBrick;           // per brick: no solid voxels (its cell is an air box)
    std::vector<std::vector<uint16_t>> brickLabels;  // per brick with cells: label (cell index within brick + 1) per voxel
    struct Cell { int brick = 0; float lo[3]{}, hi[3]{}; };  // the brick's or air box's world box
    struct Portal { int a = 0, b = 0; double lo[3]{}, hi[3]{}; };  // a world box (flat on its axis), already widened
    std::vector<Cell> cells;
    std::vector<Portal> portals;
    std::vector<std::vector<int>> cellPortals;  // portal indices per cell
    std::vector<int> cellRemap;                 // per cell of the labels (brickFirstCell + label - 1): its merged cell
    std::vector<char> interior;                 // per (merged) cell: reached from the navmesh through wide openings
    std::vector<int> component;                 // per (merged) cell: component of the wide-opening graph
    std::vector<int> componentSeeds;            // per component: seeds whose cell lies in it
    // The camera's cells: its own, or in a surface voxel those of the open voxels around it.
    std::vector<int> startCells(const double p[3]) const {
        std::vector<int> starts;
        int x, y, z;
        if (!voxelOf(p, x, y, z)) return starts;
        if (const int own = cellAt(x, y, z); own >= 0) { starts.push_back(own); return starts; }
        for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                    if (const int c = cellAt(x + dx, y + dy, z + dz); c >= 0 && std::find(starts.begin(), starts.end(), c) == starts.end())
                        starts.push_back(c);
        return starts;
    }
    // A camera in a sealed pocket (inside geometry: no component holding at least `share` of the seeds) is "inside".
    bool inside(const double p[3], double share) const {
        const auto starts = startCells(p);
        size_t total = 0;
        for (const int n : componentSeeds) total += size_t(n);
        for (const int c : starts)
            if (double(componentSeeds[component[c]]) >= share * double(std::max<size_t>(1, total))) return false;
        return true;
    }
    int merged(int c) const { return c < 0 || cellRemap.empty() ? c : cellRemap[c]; }
    size_t voxelCount() const { return size_t(nx) * ny * nz; }
    size_t index(int x, int y, int z) const { return (size_t(z) * ny + y) * nx + x; }
    static bool test(const std::vector<uint64_t>& b, size_t i) { return (b[i >> 6] >> (i & 63)) & 1; }
    static void set(std::vector<uint64_t>& b, size_t i) { b[i >> 6] |= 1ull << (i & 63); }
    bool inside(int x, int y, int z) const { return x >= 0 && y >= 0 && z >= 0 && x < nx && y < ny && z < nz; }
    bool voxelOf(const double p[3], int& x, int& y, int& z) const {
        x = int(std::floor((p[0] - origin[0]) / voxel)); y = int(std::floor((p[1] - origin[1]) / voxel));
        z = int(std::floor((p[2] - origin[2]) / voxel));
        return inside(x, y, z);
    }
    int cellAt(int x, int y, int z) const {
        if (!inside(x, y, z) || !test(reach, index(x, y, z))) return -1;
        const int b = (z / brick * by + y / brick) * bx + x / brick;
        if (brickFirstCell[b] < 0) return -1;
        const auto& labels = brickLabels[b];
        if (labels.empty()) return merged(brickFirstCell[b]);  // a brick without solid voxels: one cell
        const int l = labels[((z % brick) * brick + (y % brick)) * brick + (x % brick)];
        return l ? merged(brickFirstCell[b] + l - 1) : -1;
    }
};

// The share of a shape's covered area that voxels of size `voxel` would seal as holes, on the axis plane where it covers
// most (`fine`-unit raster, pixel centres inside a triangle): uncovered pixels not connected to the raster's border (4-
// connected), in components that lie wholly in voxel cells the shape touches.
double shapeClosedHoles(const Scene& scene, const Shape& sh, double voxel, double fine) {
    const int per = std::max(1, int(std::lround(voxel / fine)));
    int bestAxis = -1;
    size_t bestCovered = 0;
    std::vector<uint8_t> bestPx;
    int bestW = 0, bestH = 0;
    for (int axis = 0; axis < 3; ++axis) {
        const int u = (axis + 1) % 3, v = (axis + 2) % 3;
        // One empty voxel cell of padding on every side, so the outside reaches the border.
        const double u0 = std::floor(sh.boxMin[u] / voxel) * voxel - voxel, v0 = std::floor(sh.boxMin[v] / voxel) * voxel - voxel;
        const int w = (int(std::ceil((sh.boxMax[u] - u0) / voxel)) + 1) * per, h = (int(std::ceil((sh.boxMax[v] - v0) / voxel)) + 1) * per;
        if (double(w) * h > 4e7) return 0;  // huge (terrain-like) shapes: solid
        std::vector<uint8_t> px(size_t(w) * h, 0);
        size_t covered = 0;
        for (uint32_t t = sh.firstTri; t < sh.firstTri + sh.numTris; ++t) {
            double a[3][2];
            for (int c = 0; c < 3; ++c) {
                const float* q = &scene.verts[3 * size_t(scene.tris[3 * size_t(t) + c])];
                a[c][0] = (q[u] - u0) / fine; a[c][1] = (q[v] - v0) / fine;
            }
            const double area = (a[1][0] - a[0][0]) * (a[2][1] - a[0][1]) - (a[2][0] - a[0][0]) * (a[1][1] - a[0][1]);
            if (std::abs(area) < 1e-12) continue;
            const int x0 = std::max(0, int(std::floor(std::min({a[0][0], a[1][0], a[2][0]})))), x1 = std::min(w - 1, int(std::ceil(std::max({a[0][0], a[1][0], a[2][0]}))));
            const int y0 = std::max(0, int(std::floor(std::min({a[0][1], a[1][1], a[2][1]})))), y1 = std::min(h - 1, int(std::ceil(std::max({a[0][1], a[1][1], a[2][1]}))));
            for (int y = y0; y <= y1; ++y)
                for (int x = x0; x <= x1; ++x) {
                    const double cx = x + 0.5, cy = y + 0.5;
                    double e[3];
                    for (int k = 0; k < 3; ++k) {
                        const auto& p0 = a[k];
                        const auto& p1 = a[(k + 1) % 3];
                        e[k] = (p1[0] - p0[0]) * (cy - p0[1]) - (p1[1] - p0[1]) * (cx - p0[0]);
                    }
                    if (((e[0] >= 0 && e[1] >= 0 && e[2] >= 0) || (e[0] <= 0 && e[1] <= 0 && e[2] <= 0)) && !px[size_t(y) * w + x]) {
                        px[size_t(y) * w + x] = 1;
                        ++covered;
                    }
                }
        }
        if (covered > bestCovered) { bestCovered = covered; bestAxis = axis; bestPx = std::move(px); bestW = w; bestH = h; }
    }
    if (bestAxis < 0 || bestCovered == 0) return 0;
    const int w = bestW, h = bestH, cw = w / per, ch = h / per;
    std::vector<uint8_t> touched(size_t(cw) * ch, 0);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (bestPx[size_t(y) * w + x]) touched[size_t(y / per) * cw + x / per] = 1;
    // 0 uncovered, 1 covered, 2 outside (reached from the border), 3 seen hole
    auto& m = bestPx;
    std::vector<int> work;
    const auto push = [&](int x, int y, uint8_t mark) {
        if (x < 0 || y < 0 || x >= w || y >= h || m[size_t(y) * w + x] != 0) return;
        m[size_t(y) * w + x] = mark;
        work.push_back(y * w + x);
    };
    for (int x = 0; x < w; ++x) { push(x, 0, 2); push(x, h - 1, 2); }
    for (int y = 0; y < h; ++y) { push(0, y, 2); push(w - 1, y, 2); }
    while (!work.empty()) {
        const int i = work.back();
        work.pop_back();
        const int x = i % w, y = i / w;
        push(x - 1, y, 2); push(x + 1, y, 2); push(x, y - 1, 2); push(x, y + 1, 2);
    }
    size_t sealed = 0;
    for (int y0 = 0; y0 < h; ++y0)
        for (int x0 = 0; x0 < w; ++x0) {
            if (m[size_t(y0) * w + x0] != 0) continue;
            // One enclosed hole: sealed when every pixel lies in a touched voxel cell.
            size_t count = 0;
            bool inside = true;
            push(x0, y0, 3);
            while (!work.empty()) {
                const int i = work.back();
                work.pop_back();
                const int x = i % w, y = i / w;
                ++count;
                inside &= touched[size_t(y / per) * cw + x / per] != 0;
                push(x - 1, y, 3); push(x + 1, y, 3); push(x, y - 1, 3); push(x, y + 1, 3);
            }
            if (inside) sealed += count;
        }
    return double(sealed) / double(bestCovered);
}

PortalGraph buildPortalGraph(const Scene& scene, const std::vector<D3>& seeds, double voxel, int brick, double margin, int minCell,
                             double porousRatio, double mergeOpen, double mergeExtent, int interiorOpen, unsigned threads, json& stats) {
    PortalGraph g;
    g.voxel = voxel;
    g.brick = brick;
    double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30}, olo[3] = {1e30, 1e30, 1e30}, ohi[3] = {-1e30, -1e30, -1e30};
    for (const auto& sh : scene.shapes) {
        if (!(sh.flags & SF_OCCLUDER)) continue;
        for (int k = 0; k < 3; ++k) { olo[k] = std::min(olo[k], double(sh.boxMin[k])); ohi[k] = std::max(ohi[k], double(sh.boxMax[k])); }
    }
    for (const auto& s : seeds) {
        const double p[3] = {s.x, s.y, s.z};
        for (int k = 0; k < 3; ++k) { lo[k] = std::min(lo[k], p[k]); hi[k] = std::max(hi[k], p[k]); }
    }
    // Iteration 1's grid spanned 23k units vertically for one dungeon: stray far geometry. The camera stays near the
    // navmesh, so the grid covers the seeds plus `margin`, clipped to where occluders exist.
    for (int k = 0; k < 3; ++k) { lo[k] = std::max(lo[k] - margin, olo[k]); hi[k] = std::min(hi[k] + margin, ohi[k]); }
    // Two voxels of padding, then whole bricks.
    for (int k = 0; k < 3; ++k) { lo[k] -= 2 * voxel; hi[k] += 2 * voxel; }
    const auto bricks = [&](int k) { return int(std::ceil((hi[k] - lo[k]) / voxel / brick)); };
    g.bx = bricks(0); g.by = bricks(1); g.bz = bricks(2);
    g.nx = g.bx * brick; g.ny = g.by * brick; g.nz = g.bz * brick;
    for (int k = 0; k < 3; ++k) g.origin[k] = lo[k];
    require(g.voxelCount() < (1ull << 34), "Portal grid too large");
    const auto started = std::chrono::steady_clock::now();
    g.solid.assign((g.voxelCount() + 63) / 64, 0);
    // 1. Solid voxels, triangles split across threads; bits set with atomic OR.
    const size_t words = (g.voxelCount() + 63) / 64;
    std::unique_ptr<std::atomic<uint64_t>[]> solidAtomic(new std::atomic<uint64_t>[words]());
    std::vector<uint32_t> occluderTris;
    std::vector<char> porous(scene.shapes.size(), 0);
    std::vector<double> coverage(scene.shapes.size(), 1.0);
    parallelFor(scene.shapes.size(), threads, [&](size_t i) {
        const auto& sh = scene.shapes[i];
        if (!(sh.flags & SF_OCCLUDER) || !(porousRatio > 0)) return;
        coverage[i] = shapeClosedHoles(scene, sh, voxel, 2.0);
        porous[i] = coverage[i] >= porousRatio;
    });
    std::vector<std::pair<double, size_t>> bySize;  // porous shapes by their largest extent
    size_t porousCount = 0;
    for (size_t i = 0; i < scene.shapes.size(); ++i) {
        const auto& sh = scene.shapes[i];
        if (!(sh.flags & SF_OCCLUDER)) continue;
        if (porous[i]) {
            ++porousCount;
            double extent = 0;
            for (int k = 0; k < 3; ++k) extent = std::max(extent, double(sh.boxMax[k] - sh.boxMin[k]));
            bySize.push_back({extent, i});
            continue;
        }
        for (uint32_t t = 0; t < sh.numTris; ++t) occluderTris.push_back(sh.firstTri + t);
    }
    std::sort(bySize.rbegin(), bySize.rend());
    json porousShapes = json::array();
    for (size_t j = 0; j < bySize.size() && porousShapes.size() < 60; ++j) {
        const auto& sh = scene.shapes[bySize[j].second];
        porousShapes.push_back({{"path", sh.path}, {"sealed_holes", coverage[bySize[j].second]}, {"extent", bySize[j].first},
                                {"triangles", sh.numTris}});
    }
    const double h = voxel * 0.5;
    parallelFor(occluderTris.size(), threads, [&](size_t i) {
        const uint32_t* tri = &scene.tris[3 * size_t(occluderTris[i])];
        double v[3][3];
        for (int c = 0; c < 3; ++c) for (int k = 0; k < 3; ++k) v[c][k] = scene.verts[3 * size_t(tri[c]) + k];
        int a[3], b[3];
        for (int k = 0; k < 3; ++k) {
            const double mn = std::min({v[0][k], v[1][k], v[2][k]}), mx = std::max({v[0][k], v[1][k], v[2][k]});
            a[k] = std::max(0, int(std::floor((mn - g.origin[k]) / voxel)));
            b[k] = std::min((k == 0 ? g.nx : k == 1 ? g.ny : g.nz) - 1, int(std::floor((mx - g.origin[k]) / voxel)));
        }
        for (int z = a[2]; z <= b[2]; ++z)
            for (int y = a[1]; y <= b[1]; ++y)
                for (int x = a[0]; x <= b[0]; ++x) {
                    const double c[3] = {g.origin[0] + (x + 0.5) * voxel, g.origin[1] + (y + 0.5) * voxel, g.origin[2] + (z + 0.5) * voxel};
                    if (!triBoxOverlap(c, h, v[0], v[1], v[2])) continue;
                    const size_t idx = g.index(x, y, z);
                    solidAtomic[idx >> 6].fetch_or(1ull << (idx & 63), std::memory_order_relaxed);
                }
    });
    for (size_t w = 0; w < g.solid.size(); ++w) g.solid[w] = solidAtomic[w].load(std::memory_order_relaxed);
    solidAtomic.reset();
    const auto solidDone = std::chrono::steady_clock::now();
    // 2. Open space: every empty voxel of the grid.
    g.reach.assign(g.solid.size(), 0);
    for (size_t w = 0; w < g.solid.size(); ++w) g.reach[w] = ~g.solid[w];
    if (const size_t tail = g.voxelCount() & 63) g.reach.back() &= (1ull << tail) - 1;
    size_t reachable = 0, seeded = 0;
    for (const auto w : g.reach) reachable += std::popcount(w);
    for (const auto& sd : seeds) {
        const double p[3] = {sd.x, sd.y, sd.z};
        int x, y, z;
        seeded += g.voxelOf(p, x, y, z) && PortalGraph::test(g.reach, g.index(x, y, z));
    }
    const auto reachDone = std::chrono::steady_clock::now();
    // 3. Cells: connected components of reachable voxels per brick.
    const int brickCount = g.bx * g.by * g.bz;
    g.brickFirstCell.assign(brickCount, -1);
    g.brickCellCount.assign(brickCount, 0);
    g.brickLabels.resize(brickCount);
    const int B = brick;
    g.airBrick.assign(brickCount, 0);
    for (int bzI = 0; bzI < g.bz; ++bzI)
        for (int byI = 0; byI < g.by; ++byI)
            for (int bxI = 0; bxI < g.bx; ++bxI) {
                const int b = (bzI * g.by + byI) * g.bx + bxI;
                bool anySolid = false, anyOpen = false;
                for (int lz = 0; lz < B && !(anySolid && anyOpen); ++lz)
                    for (int ly = 0; ly < B; ++ly)
                        for (int lx = 0; lx < B; ++lx) {
                            const bool open = PortalGraph::test(g.reach, g.index(bxI * B + lx, byI * B + ly, bzI * B + lz));
                            anyOpen |= open;
                            anySolid |= !open;
                        }
                if (!anyOpen) continue;
                if (!anySolid) {  // air: merged into boxes below
                    g.airBrick[b] = 1;
                    continue;
                }
                std::vector<uint16_t> labels;
                int count = 0;
                for (int lz = 0; lz < B; ++lz)
                    for (int ly = 0; ly < B; ++ly)
                        for (int lx = 0; lx < B; ++lx) {
                            const size_t gi = g.index(bxI * B + lx, byI * B + ly, bzI * B + lz);
                            if (!PortalGraph::test(g.reach, gi)) continue;
                            if (labels.empty()) labels.assign(size_t(B) * B * B, 0);
                            const size_t li = (size_t(lz) * B + ly) * B + lx;
                            if (labels[li]) continue;
                            require(count < 65535, "Too many cells in one brick");
                            const uint16_t label = uint16_t(++count);
                            std::vector<int> local{int(li)}, members{int(li)};
                            labels[li] = label;
                            while (!local.empty()) {
                                const int c = local.back();
                                local.pop_back();
                                const int cx = c % B, cy = (c / B) % B, cz = c / (B * B);
                                // 26-connected: a sightline passes from voxel to voxel through faces, edges and corners.
                                for (int nzI = cz - 1; nzI <= cz + 1; ++nzI)
                                for (int nyI = cy - 1; nyI <= cy + 1; ++nyI)
                                for (int nxI = cx - 1; nxI <= cx + 1; ++nxI) {
                                    const int n[3] = {nxI, nyI, nzI};
                                    if (n[0] < 0 || n[1] < 0 || n[2] < 0 || n[0] >= B || n[1] >= B || n[2] >= B) continue;
                                    const int ni = (n[2] * B + n[1]) * B + n[0];
                                    if (labels[ni]) continue;
                                    if (!PortalGraph::test(g.reach, g.index(bxI * B + n[0], byI * B + n[1], bzI * B + n[2]))) continue;
                                    labels[ni] = label;
                                    local.push_back(ni);
                                    members.push_back(ni);
                                }
                            }
                            // A sealed component smaller than minCell (it does not touch the brick's faces) holds no
                            // camera: no cell. One touching a face may continue in the next brick, so it stays.
                            bool touchesFace = false;
                            for (const int m : members) {
                                const int mx = m % B, my = (m / B) % B, mz = m / (B * B);
                                if (mx == 0 || my == 0 || mz == 0 || mx == B - 1 || my == B - 1 || mz == B - 1) { touchesFace = true; break; }
                            }
                            if (!touchesFace && int(members.size()) < minCell) {
                                for (const int m : members) labels[m] = 0;
                                --count;
                            }
                        }
                if (count) {
                    g.brickFirstCell[b] = int(g.cells.size());
                    g.brickCellCount[b] = count;
                    PortalGraph::Cell cell{b};
                    const int bc[3] = {bxI, byI, bzI};
                    for (int k = 0; k < 3; ++k) {
                        cell.lo[k] = float(g.origin[k] + double(bc[k]) * B * voxel);
                        cell.hi[k] = float(g.origin[k] + double(bc[k] + 1) * B * voxel);
                    }
                    for (int c = 0; c < count; ++c) g.cells.push_back(cell);
                    g.brickLabels[b] = std::move(labels);
                }
            }
    // Air boxes: greedy, x runs first, then rows in y, then layers in z.
    const auto brickId = [&](int x, int y, int z) { return (z * g.by + y) * g.bx + x; };
    const auto freeAir = [&](int x, int y, int z) { const int b = brickId(x, y, z); return g.airBrick[b] && g.brickFirstCell[b] < 0; };
    size_t airBoxes = 0, airBricks = 0;
    for (int bzI = 0; bzI < g.bz; ++bzI)
        for (int byI = 0; byI < g.by; ++byI)
            for (int bxI = 0; bxI < g.bx; ++bxI) {
                if (!freeAir(bxI, byI, bzI)) continue;
                int x1 = bxI, y1 = byI, z1 = bzI;
                while (x1 + 1 < g.bx && freeAir(x1 + 1, byI, bzI)) ++x1;
                const auto rowFree = [&](int y, int z) {
                    for (int x = bxI; x <= x1; ++x) if (!freeAir(x, y, z)) return false;
                    return true;
                };
                while (y1 + 1 < g.by && rowFree(y1 + 1, bzI)) ++y1;
                const auto layerFree = [&](int z) {
                    for (int y = byI; y <= y1; ++y) if (!rowFree(y, z)) return false;
                    return true;
                };
                while (z1 + 1 < g.bz && layerFree(z1 + 1)) ++z1;
                const int cell = int(g.cells.size());
                PortalGraph::Cell box{brickId(bxI, byI, bzI)};
                const int b0[3] = {bxI, byI, bzI}, b1[3] = {x1, y1, z1};
                for (int k = 0; k < 3; ++k) {
                    box.lo[k] = float(g.origin[k] + double(b0[k]) * B * voxel);
                    box.hi[k] = float(g.origin[k] + double(b1[k] + 1) * B * voxel);
                }
                g.cells.push_back(box);
                ++airBoxes;
                for (int z = bzI; z <= z1; ++z)
                    for (int y = byI; y <= y1; ++y)
                        for (int x = bxI; x <= x1; ++x) {
                            const int b = brickId(x, y, z);
                            g.brickFirstCell[b] = cell;
                            g.brickCellCount[b] = 1;
                            ++airBricks;
                        }
            }
    // 4. Portals across each brick's high faces (+x, +y, +z), to the face, edge and corner neighbours, one per cell pair
    //    and axis, widened by one voxel.
    std::map<std::tuple<int, int, int>, size_t> portalOf;  // (cell a, cell b, axis) -> portal
    std::vector<size_t> portalOpen;                         // face-aligned open voxel pairs per portal
    const auto addPortal = [&](int ca, int cb, int axis, const double lo[3], const double hi[3], size_t open) {
        const auto key = std::make_tuple(ca, cb, axis);
        auto it = portalOf.find(key);
        if (it == portalOf.end()) {
            PortalGraph::Portal p;
            p.a = ca; p.b = cb;
            for (int k = 0; k < 3; ++k) { p.lo[k] = 1e30; p.hi[k] = -1e30; }
            it = portalOf.emplace(key, g.portals.size()).first;
            g.portals.push_back(p);
            portalOpen.push_back(0);
        }
        auto& p = g.portals[it->second];
        for (int k = 0; k < 3; ++k) { p.lo[k] = std::min(p.lo[k], lo[k]); p.hi[k] = std::max(p.hi[k], hi[k]); }
        portalOpen[it->second] += open;
    };
    size_t voxelFaces = 0;
    for (int bzI = 0; bzI < g.bz; ++bzI)
        for (int byI = 0; byI < g.by; ++byI)
            for (int bxI = 0; bxI < g.bx; ++bxI) {
                const int bc[3] = {bxI, byI, bzI};
                const int b = brickId(bxI, byI, bzI);
                if (g.brickFirstCell[b] < 0) continue;  // solid throughout
                const int nbk[3] = {g.bx, g.by, g.bz};
                for (int axis = 0; axis < 3; ++axis) {
                    if (bc[axis] + 1 >= nbk[axis]) continue;
                    const int u = (axis + 1) % 3, v = (axis + 2) % 3;
                    bool allAir = g.airBrick[b];
                    for (int du = -1; du <= 1 && allAir; ++du)
                        for (int dv = -1; dv <= 1 && allAir; ++dv) {
                            int n[3] = {bc[0], bc[1], bc[2]};
                            ++n[axis]; n[u] += du; n[v] += dv;
                            if (n[u] < 0 || n[v] < 0 || n[u] >= nbk[u] || n[v] >= nbk[v]) continue;
                            const int nb = brickId(n[0], n[1], n[2]);
                            allAir = g.airBrick[nb] || g.brickFirstCell[nb] < 0;
                        }
                    if (allAir) {
                        for (int du = -1; du <= 1; ++du)
                            for (int dv = -1; dv <= 1; ++dv) {
                                int n[3] = {bc[0], bc[1], bc[2]};
                                ++n[axis]; n[u] += du; n[v] += dv;
                                if (n[u] < 0 || n[v] < 0 || n[u] >= nbk[u] || n[v] >= nbk[v]) continue;
                                const int nb = brickId(n[0], n[1], n[2]);
                                const int ca = g.brickFirstCell[b], cb = g.brickFirstCell[nb];
                                if (cb < 0 || cb == ca) continue;
                                // The shared face (du = dv = 0), edge or corner, in voxels, widened by one voxel.
                                double lo[3], hi[3];
                                lo[axis] = hi[axis] = g.origin[axis] + double(bc[axis] + 1) * B * voxel;
                                const int d[2] = {du, dv}, ax[2] = {u, v};
                                for (int j = 0; j < 2; ++j) {
                                    const int k = ax[j];
                                    const int a0 = d[j] == 1 ? (bc[k] + 1) * B : bc[k] * B;
                                    const int a1 = d[j] == -1 ? bc[k] * B : (bc[k] + 1) * B;
                                    lo[k] = g.origin[k] + double(a0 - 1) * voxel;
                                    hi[k] = g.origin[k] + double(a1 + 1) * voxel;
                                }
                                addPortal(ca, cb, axis, lo, hi, du == 0 && dv == 0 ? size_t(B) * B : 0);
                            }
                        continue;
                    }
                    // A brick with solid voxels on either side: walk the face voxels.
                    for (int i = 0; i < B; ++i)
                        for (int j = 0; j < B; ++j) {
                            int c[3];
                            c[axis] = bc[axis] * B + B - 1;
                            c[u] = bc[u] * B + i;
                            c[v] = bc[v] * B + j;
                            const int ca = g.cellAt(c[0], c[1], c[2]);
                            if (ca < 0) continue;
                            ++voxelFaces;
                            for (int du = -1; du <= 1; ++du)
                                for (int dv = -1; dv <= 1; ++dv) {
                                    int n[3] = {c[0], c[1], c[2]};
                                    ++n[axis]; n[u] += du; n[v] += dv;
                                    if (!g.inside(n[0], n[1], n[2])) continue;
                                    const int cb = g.cellAt(n[0], n[1], n[2]);
                                    if (cb < 0 || cb == ca) continue;
                                    double lo[3], hi[3];
                                    for (int k = 0; k < 3; ++k) {
                                        if (k == axis) {
                                            lo[k] = hi[k] = g.origin[k] + (c[k] + 1) * voxel;
                                        } else {
                                            lo[k] = g.origin[k] + c[k] * voxel - voxel;
                                            hi[k] = g.origin[k] + (c[k] + 1) * voxel + voxel;
                                        }
                                    }
                                    addPortal(ca, cb, axis, lo, hi, du == 0 && dv == 0 ? 1 : 0);
                                }
                        }
                }
            }
    const size_t cellsBeforeMerge = g.cells.size(), portalsBeforeMerge = g.portals.size();
    std::vector<std::pair<int, int>> oldPortals;  // pre-merge portal endpoints (pre-merge cell ids)
    for (const auto& pt : g.portals) oldPortals.push_back({pt.a, pt.b});
    // 4a. Interior flood from the seeds' cells (a seed in a surface voxel: the open voxels around it).
    std::vector<char> interiorBefore(g.cells.size(), interiorOpen > 0 ? 0 : 1);
    if (interiorOpen > 0) {
        std::vector<std::vector<int>> adjacent(g.cells.size());
        for (size_t i = 0; i < g.portals.size(); ++i)
            if (portalOpen[i] >= size_t(interiorOpen)) {
                adjacent[g.portals[i].a].push_back(g.portals[i].b);
                adjacent[g.portals[i].b].push_back(g.portals[i].a);
            }
        std::vector<int> work;
        const auto seedCell = [&](int c) { if (c >= 0 && !interiorBefore[c]) { interiorBefore[c] = 1; work.push_back(c); } };
        for (const auto& sd : seeds) {
            const double pp[3] = {sd.x, sd.y, sd.z};
            int x, y, z;
            if (!g.voxelOf(pp, x, y, z)) continue;
            if (const int own = g.cellAt(x, y, z); own >= 0) { seedCell(own); continue; }
            for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) seedCell(g.cellAt(x + dx, y + dy, z + dz));
        }
        while (!work.empty()) {
            const int c = work.back();
            work.pop_back();
            for (const int d : adjacent[c]) seedCell(d);
        }
    }
    if (mergeOpen > 0) {
        std::vector<int> parent(g.cells.size());
        for (size_t i = 0; i < parent.size(); ++i) parent[i] = int(i);
        std::vector<PortalGraph::Cell> box = g.cells;  // per root: the merged box
        const auto root = [&](int c) {
            int r = c;
            while (parent[r] != r) r = parent[r];
            while (parent[c] != r) { const int next = parent[c]; parent[c] = r; c = next; }
            return r;
        };
        std::vector<size_t> order(g.portals.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return portalOpen[a] > portalOpen[b]; });
        const double need = mergeOpen * B * B;
        for (const size_t i : order) {
            if (double(portalOpen[i]) < need) break;
            const int ra = root(g.portals[i].a), rb = root(g.portals[i].b);
            if (ra == rb) continue;
            PortalGraph::Cell u = box[ra];
            bool fits = true;
            for (int k = 0; k < 3; ++k) {
                u.lo[k] = std::min(u.lo[k], box[rb].lo[k]);
                u.hi[k] = std::max(u.hi[k], box[rb].hi[k]);
                fits &= u.hi[k] - u.lo[k] <= mergeExtent;
            }
            if (!fits) continue;
            parent[rb] = ra;
            box[ra] = u;
        }
        std::vector<int> compact(g.cells.size(), -1);
        std::vector<PortalGraph::Cell> cells;
        g.cellRemap.assign(g.cells.size(), -1);
        for (size_t c = 0; c < g.cells.size(); ++c) {
            const int r = root(int(c));
            if (compact[r] < 0) { compact[r] = int(cells.size()); cells.push_back(box[r]); }
            g.cellRemap[c] = compact[r];
        }
        std::vector<PortalGraph::Portal> portals;
        std::map<std::tuple<int, int, int>, size_t> mergedOf;
        for (const auto& [key, index] : portalOf) {
            const auto& old = g.portals[index];
            const int na = g.cellRemap[old.a], nb = g.cellRemap[old.b];
            if (na == nb) continue;
            const auto mk = std::make_tuple(na, nb, std::get<2>(key));
            auto it = mergedOf.find(mk);
            if (it == mergedOf.end()) {
                PortalGraph::Portal np = old;
                np.a = na; np.b = nb;
                mergedOf.emplace(mk, portals.size());
                portals.push_back(np);
                continue;
            }
            auto& np = portals[it->second];
            for (int k = 0; k < 3; ++k) { np.lo[k] = std::min(np.lo[k], old.lo[k]); np.hi[k] = std::max(np.hi[k], old.hi[k]); }
        }
        g.cells = std::move(cells);
        g.portals = std::move(portals);
    }
    g.interior.assign(g.cells.size(), 0);
    for (size_t c = 0; c < interiorBefore.size(); ++c)
        if (interiorBefore[c]) g.interior[g.merged(int(c))] = 1;
    // Components over portals whose merged cells were joined by wide openings (any portal between merged cells that
    // carries one), counted in seeds.
    {
        std::vector<int> parent(g.cells.size());
        for (size_t i = 0; i < parent.size(); ++i) parent[i] = int(i);
        const auto root = [&](int c) {
            int r = c;
            while (parent[r] != r) r = parent[r];
            while (parent[c] != r) { const int next = parent[c]; parent[c] = r; c = next; }
            return r;
        };
        for (const auto& [key, index] : portalOf) {
            if (portalOpen[index] < size_t(std::max(1, interiorOpen))) continue;
            const auto& old = oldPortals[index];
            const int a = root(g.merged(old.first)), b = root(g.merged(old.second));
            if (a != b) parent[b] = a;
        }
        g.component.assign(g.cells.size(), -1);
        int count = 0;
        std::vector<int> id(g.cells.size(), -1);
        for (size_t c = 0; c < g.cells.size(); ++c) {
            const int r = root(int(c));
            if (id[r] < 0) id[r] = count++;
            g.component[c] = id[r];
        }
        g.componentSeeds.assign(count, 0);
        for (const auto& sd : seeds) {
            const double pp[3] = {sd.x, sd.y, sd.z};
            const auto starts = g.startCells(pp);
            if (!starts.empty()) ++g.componentSeeds[g.component[starts.front()]];
        }
    }
    size_t interiorCells = 0, interiorAir = 0;
    for (size_t c = 0; c < g.cells.size(); ++c) {
        interiorCells += g.interior[c];
        interiorAir += g.interior[c] && g.airBrick[g.cells[c].brick];
    }
    g.cellPortals.assign(g.cells.size(), {});
    for (size_t i = 0; i < g.portals.size(); ++i) {
        g.cellPortals[g.portals[i].a].push_back(int(i));
        g.cellPortals[g.portals[i].b].push_back(int(i));
    }
    const auto done = std::chrono::steady_clock::now();
    const auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    size_t solidCount = 0;
    for (const auto w : g.solid) solidCount += std::popcount(w);
    stats = {{"voxel", voxel}, {"brick", brick}, {"grid", {g.nx, g.ny, g.nz}}, {"voxels", g.voxelCount()},
             {"solid_voxels", solidCount}, {"reachable_voxels", reachable}, {"seeds", seeds.size()}, {"seeded", seeded},
             {"occluder_triangles", occluderTris.size()}, {"cells", g.cells.size()}, {"portals", g.portals.size()},
             {"air_bricks", airBricks}, {"air_boxes", airBoxes}, {"voxel_faces_walked", voxelFaces},
             {"porous_shapes", porousCount}, {"porous_examples", porousShapes},
             {"cells_before_merge", cellsBeforeMerge}, {"portals_before_merge", portalsBeforeMerge},
             {"merge_open", mergeOpen}, {"merge_extent", mergeExtent},
             {"interior_open", interiorOpen}, {"interior_cells", interiorCells}, {"interior_air_cells", interiorAir},
             {"seconds_solid", secs(started, solidDone)}, {"seconds_reach", secs(solidDone, reachDone)},
             {"seconds_cells_portals", secs(reachDone, done)}, {"seconds_total", secs(started, done)}};
    return g;
}

// NDC rectangle of a world box seen by `cam` (x, y in [-1, 1], y up); false when the box lies behind `nearZ`.
// A box reaching in front of and behind `nearZ` gets the whole screen (conservative). Objects use the camera's near
// plane; portals use a near distance of almost 0: a sightline crossing a portal closer than the near plane still
// reaches the geometry behind it.
bool projectBox(const Camera& cam, const double lo[3], const double hi[3], double r[4], double nearZ) {
    double mnx = 1e30, mny = 1e30, mxx = -1e30, mxy = -1e30;
    int behind = 0;
    for (int c = 0; c < 8; ++c) {
        const float p[3] = {float(c & 1 ? hi[0] : lo[0]), float(c & 2 ? hi[1] : lo[1]), float(c & 4 ? hi[2] : lo[2])};
        const ViewVert v = toView(cam, p);
        if (v.z <= nearZ) { ++behind; continue; }
        const double sx = v.x / (v.z * cam.tanX), sy = v.y / (v.z * cam.tanY);
        mnx = std::min(mnx, sx); mxx = std::max(mxx, sx); mny = std::min(mny, sy); mxy = std::max(mxy, sy);
    }
    if (behind == 8) return false;
    if (behind > 0) { r[0] = -1; r[1] = -1; r[2] = 1; r[3] = 1; return true; }
    r[0] = std::max(-1.0, mnx); r[1] = std::max(-1.0, mny); r[2] = std::min(1.0, mxx); r[3] = std::min(1.0, mxy);
    return r[0] <= r[2] && r[1] <= r[3];
}

constexpr double kPortalNear = 0.01;

// Calls fn(x, y, z) for the cells of a uniform grid that segment a -> b crosses, in order (Amanatides & Woo); cells
// outside the grid are skipped. fn returns false to stop.
template <class F>
void walkGrid(const double org[3], double cell, const int n[3], D3 a, D3 b, F fn) {
    const double pa[3] = {a.x, a.y, a.z}, pb[3] = {b.x, b.y, b.z};
    int c[3], step[3];
    double tMax[3], tDelta[3];
    for (int k = 0; k < 3; ++k) {
        const double d = pb[k] - pa[k];
        c[k] = int(std::floor((pa[k] - org[k]) / cell));
        if (d > 0) { step[k] = 1; tMax[k] = (org[k] + (c[k] + 1) * cell - pa[k]) / d; tDelta[k] = cell / d; }
        else if (d < 0) { step[k] = -1; tMax[k] = (org[k] + c[k] * cell - pa[k]) / d; tDelta[k] = -cell / d; }
        else { step[k] = 0; tMax[k] = tDelta[k] = 1e300; }
    }
    for (;;) {
        if (c[0] >= 0 && c[1] >= 0 && c[2] >= 0 && c[0] < n[0] && c[1] < n[1] && c[2] < n[2] && !fn(c[0], c[1], c[2])) return;
        const int axis = tMax[0] < tMax[1] ? (tMax[0] < tMax[2] ? 0 : 2) : (tMax[1] < tMax[2] ? 1 : 2);
        if (tMax[axis] > 1) return;
        c[axis] += step[axis];
        tMax[axis] += tDelta[axis];
    }
}

// What a query reached: per cell, the union of rectangles it was reached with (rectangle mode) or a 64x64 coverage mask
// (mask mode), in NDC of the query's camera.
struct PortalReach {
    std::vector<std::array<double, 4>> rect;  // rectangle mode; {2, 2, -2, -2} when not reached
    std::vector<int> slot;                    // mask mode: per cell, its mask or -1
    std::vector<uint64_t> masks;              // mask mode: 64 rows of 64 bits per reached cell
    std::vector<int> parent, parentPortal;    // per cell: the cell and portal it was first reached through (-1: start)
    bool useMask = false;
    static uint64_t rowBits(int x0, int x1) { return (~0ull >> (63 - x1)) & (~0ull << x0); }
    // The mask pixels a rectangle touches (conservative; a point touches one); false when it is off screen.
    static bool span(const double r[4], int& x0, int& x1, int& y0, int& y1) {
        if (r[0] > r[2] || r[1] > r[3] || r[2] < -1 || r[0] > 1 || r[3] < -1 || r[1] > 1) return false;
        const auto px = [](double v) { return (v + 1.0) * 32.0; };
        x0 = std::clamp(int(std::floor(px(r[0]))), 0, 63); x1 = std::max(x0, std::clamp(int(std::ceil(px(r[2]))) - 1, 0, 63));
        y0 = std::clamp(int(std::floor(px(r[1]))), 0, 63); y1 = std::max(y0, std::clamp(int(std::ceil(px(r[3]))) - 1, 0, 63));
        return true;
    }
    bool reached(int c) const { return useMask ? slot[c] >= 0 : rect[c][0] <= rect[c][2]; }
    bool overlaps(int c, const double r[4]) const {
        if (!useMask) {
            const auto& q = rect[c];
            return q[0] <= q[2] && r[0] <= q[2] && r[2] >= q[0] && r[1] <= q[3] && r[3] >= q[1];
        }
        int x0, x1, y0, y1;
        if (slot[c] < 0 || !span(r, x0, x1, y0, y1)) return false;
        const uint64_t bits = rowBits(x0, x1);
        const uint64_t* m = &masks[size_t(slot[c]) * 64];
        for (int y = y0; y <= y1; ++y)
            if (m[y] & bits) return true;
        return false;
    }
};

// Cells reached from `cam`'s position (see PortalReach).
PortalReach traversePortals(const PortalGraph& g, const Camera& cam, bool useMask, bool& fallback, size_t& visits) {
    PortalReach reach;
    reach.useMask = useMask;
    if (useMask) reach.slot.assign(g.cells.size(), -1);
    else reach.rect.assign(g.cells.size(), {2, 2, -2, -2});
    reach.parent.assign(g.cells.size(), -1);
    reach.parentPortal.assign(g.cells.size(), -1);
    const double p[3] = {cam.pos.x, cam.pos.y, cam.pos.z};
    int x, y, z;
    visits = 0;
    fallback = !g.voxelOf(p, x, y, z);
    if (fallback) return reach;
    // The camera's cell; inside a surface voxel, the cells of the open voxels around it (the camera stands in the
    // open part of that voxel).
    std::vector<int> starts;
    if (const int own = g.cellAt(x, y, z); own >= 0) starts.push_back(own);
    else
        for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                    if (const int c = g.cellAt(x + dx, y + dy, z + dz); c >= 0 && std::find(starts.begin(), starts.end(), c) == starts.end())
                        starts.push_back(c);
    fallback = starts.empty();
    if (fallback) return reach;
    // Nearest first: squared distance from the camera to the cell's box.
    const auto distance = [&](int c) {
        const auto& cell = g.cells[c];
        double d = 0;
        for (int k = 0; k < 3; ++k) {
            const double e = p[k] < cell.lo[k] ? cell.lo[k] - p[k] : p[k] > cell.hi[k] ? p[k] - cell.hi[k] : 0.0;
            d += e * e;
        }
        return d;
    };
    std::priority_queue<std::pair<double, int>, std::vector<std::pair<double, int>>, std::greater<>> work;
    std::vector<char> queued(g.cells.size(), 0);
    int slots = 0;
    for (const int start : starts) {
        if (useMask) {
            reach.slot[start] = slots++;
            reach.masks.resize(size_t(slots) * 64, ~0ull);
        } else {
            reach.rect[start] = {-1, -1, 1, 1};
        }
        work.push({0.0, start});
        queued[start] = 1;
    }
    // Each portal's projection, computed on first use (cells are often revisited as what they were reached with grows).
    thread_local std::vector<uint32_t> projStamp;
    thread_local std::vector<std::array<double, 4>> projRect;
    thread_local uint32_t stampNow = 0;
    if (projStamp.size() != g.portals.size()) { projStamp.assign(g.portals.size(), 0); projRect.resize(g.portals.size()); stampNow = 0; }
    if (++stampNow == 0) { std::fill(projStamp.begin(), projStamp.end(), 0); stampNow = 1; }
    while (!work.empty()) {
        const int c = work.top().second;
        work.pop();
        queued[c] = 0;
        ++visits;
        const auto rc = useMask ? std::array<double, 4>{} : reach.rect[c];
        for (const int pi : g.cellPortals[c]) {
            const auto& portal = g.portals[pi];
            const int d = portal.a == c ? portal.b : portal.a;
            auto& pr = projRect[pi];
            if (projStamp[pi] != stampNow) {
                projStamp[pi] = stampNow;
                if (!projectBox(cam, portal.lo, portal.hi, pr.data(), kPortalNear)) pr = {2, 2, -2, -2};
            }
            if (pr[0] > pr[2]) continue;
            bool grew = false;
            if (useMask) {
                int x0, x1, y0, y1;
                if (!PortalReach::span(pr.data(), x0, x1, y0, y1)) continue;
                const uint64_t bits = PortalReach::rowBits(x0, x1);
                for (int yy = y0; yy <= y1; ++yy) {
                    const uint64_t w = reach.masks[size_t(reach.slot[c]) * 64 + yy] & bits;
                    if (!w) continue;
                    if (reach.slot[d] < 0) {
                        reach.parent[d] = c;
                        reach.parentPortal[d] = pi;
                        reach.slot[d] = slots++;
                        reach.masks.resize(size_t(slots) * 64, 0);
                    }
                    uint64_t& t = reach.masks[size_t(reach.slot[d]) * 64 + yy];
                    if ((t | w) != t) { t |= w; grew = true; }
                }
            } else {
                const double nr[4] = {std::max(pr[0], rc[0]), std::max(pr[1], rc[1]), std::min(pr[2], rc[2]), std::min(pr[3], rc[3])};
                if (nr[0] > nr[2] || nr[1] > nr[3]) continue;
                auto& rd = reach.rect[d];
                const double ur[4] = {std::min(rd[0], nr[0]), std::min(rd[1], nr[1]), std::max(rd[2], nr[2]), std::max(rd[3], nr[3])};
                grew = !(ur[0] == rd[0] && ur[1] == rd[1] && ur[2] == rd[2] && ur[3] == rd[3]);
                if (grew && rd[0] > rd[2]) { reach.parent[d] = c; reach.parentPortal[d] = pi; }
                if (grew) rd = {ur[0], ur[1], ur[2], ur[3]};
            }
            if (grew && !queued[d]) { queued[d] = 1; work.push({distance(d), d}); }
        }
    }
    return reach;
}

// Occluder triangles binned in a uniform grid, for nearest-hit rays (two-sided intersection; the caller judges facing).
struct TriangleGrid {
    double origin[3]{}, cell = 256;
    int n[3]{};
    std::vector<std::vector<uint32_t>> bins;
    std::vector<int> shapeOf;  // per triangle: its occluder shape, or -1
    void build(const Scene& scene, const double lo[3], const double hi[3], double cellSize) {
        cell = cellSize;
        for (int k = 0; k < 3; ++k) { origin[k] = lo[k]; n[k] = std::max(1, int(std::ceil((hi[k] - lo[k]) / cell))); }
        bins.assign(size_t(n[0]) * n[1] * n[2], {});
        shapeOf.assign(scene.tris.size() / 3, -1);
        for (size_t si = 0; si < scene.shapes.size(); ++si) {
            const auto& sh = scene.shapes[si];
            if (!(sh.flags & SF_OCCLUDER)) continue;
            for (uint32_t t = sh.firstTri; t < sh.firstTri + sh.numTris; ++t) {
                shapeOf[t] = int(si);
                int a[3], b[3];
                for (int k = 0; k < 3; ++k) {
                    double mn = 1e30, mx = -1e30;
                    for (int c = 0; c < 3; ++c) {
                        const double v = scene.verts[3 * size_t(scene.tris[3 * size_t(t) + c]) + k];
                        mn = std::min(mn, v); mx = std::max(mx, v);
                    }
                    a[k] = std::max(0, int(std::floor((mn - origin[k]) / cell)));
                    b[k] = std::min(n[k] - 1, int(std::floor((mx - origin[k]) / cell)));
                }
                for (int z = a[2]; z <= b[2]; ++z)
                    for (int y = a[1]; y <= b[1]; ++y)
                        for (int x = a[0]; x <= b[0]; ++x) bins[(size_t(z) * n[1] + y) * n[0] + x].push_back(t);
            }
        }
    }
    // The nearest occluder triangle along o + t * d (d of unit length), 0 < t <= maxT, or -1.
    int nearest(const Scene& scene, D3 o, D3 d, double maxT, double& tHit) const {
        const double oo[3] = {o.x, o.y, o.z}, dd[3] = {d.x, d.y, d.z};
        int c[3], step[3];
        double tMax[3], tDelta[3];
        for (int k = 0; k < 3; ++k) {
            c[k] = int(std::floor((oo[k] - origin[k]) / cell));
            if (c[k] < 0 || c[k] >= n[k]) return -1;
            if (dd[k] > 0) { step[k] = 1; tMax[k] = (origin[k] + (c[k] + 1) * cell - oo[k]) / dd[k]; tDelta[k] = cell / dd[k]; }
            else if (dd[k] < 0) { step[k] = -1; tMax[k] = (origin[k] + c[k] * cell - oo[k]) / dd[k]; tDelta[k] = -cell / dd[k]; }
            else { step[k] = 0; tMax[k] = tDelta[k] = 1e300; }
        }
        thread_local std::vector<uint32_t> stamp;
        thread_local uint32_t now = 0;
        if (stamp.size() != shapeOf.size()) { stamp.assign(shapeOf.size(), 0); now = 0; }
        if (++now == 0) { std::fill(stamp.begin(), stamp.end(), 0); now = 1; }
        double best = maxT;
        int bestTri = -1;
        for (;;) {
            for (const uint32_t t : bins[(size_t(c[2]) * n[1] + c[1]) * n[0] + c[0]]) {
                if (stamp[t] == now) continue;
                stamp[t] = now;
                const float* p0 = &scene.verts[3 * size_t(scene.tris[3 * size_t(t)])];
                const float* p1 = &scene.verts[3 * size_t(scene.tris[3 * size_t(t) + 1])];
                const float* p2 = &scene.verts[3 * size_t(scene.tris[3 * size_t(t) + 2])];
                const D3 v0{p0[0], p0[1], p0[2]}, e1 = D3{p1[0], p1[1], p1[2]} - v0, e2 = D3{p2[0], p2[1], p2[2]} - v0;
                const D3 pv = cross(d, e2);
                const double det = dot(e1, pv);
                if (std::abs(det) < 1e-12) continue;
                const double inv = 1.0 / det;
                const D3 tv = o - v0;
                const double u = dot(tv, pv) * inv;
                if (u < 0 || u > 1) continue;
                const D3 qv = cross(tv, e1);
                const double w = dot(d, qv) * inv;
                if (w < 0 || u + w > 1) continue;
                const double tt = dot(e2, qv) * inv;
                if (tt > 1e-4 && tt < best) { best = tt; bestTri = int(t); }
            }
            const int axis = tMax[0] < tMax[1] ? (tMax[0] < tMax[2] ? 0 : 2) : (tMax[1] < tMax[2] ? 1 : 2);
            if (best <= tMax[axis] || tMax[axis] > maxT) break;  // the nearest hit lies within the cells visited
            c[axis] += step[axis];
            if (c[axis] < 0 || c[axis] >= n[axis]) break;
            tMax[axis] += tDelta[axis];
        }
        tHit = best;
        return bestTri;
    }
    // Share of 128 directions whose nearest occluder within maxT is the back of a single-sided shape: where the
    // renderer, like the game, looks through it (the voxels block both ways). `nearest` gets the closest hit distance:
    // an occluder nearer than the near plane is clipped away, so the renderer and the game see through it too.
    double backShare(const Scene& scene, D3 point, double maxT, double* nearestHit = nullptr) const {
        static const std::vector<D3> directions = [] {
            std::vector<D3> out;
            const int count = 128;
            const double golden = 3.14159265358979323846 * (3.0 - std::sqrt(5.0));
            for (int i = 0; i < count; ++i) {
                const double z = 1.0 - (i + 0.5) * 2.0 / count, r = std::sqrt(std::max(0.0, 1.0 - z * z));
                out.push_back({std::cos(golden * i) * r, std::sin(golden * i) * r, z});
            }
            return out;
        }();
        int back = 0;
        double closest = 1e30;
        for (const D3& d : directions) {
            double t = 0;
            const int tri = nearest(scene, point, d, maxT, t);
            if (tri < 0) continue;
            closest = std::min(closest, t);
            const auto& sh = scene.shapes[shapeOf[tri]];
            if (sh.flags & SF_DOUBLE_SIDED) continue;
            const float* p0 = &scene.verts[3 * size_t(scene.tris[3 * size_t(tri)])];
            const float* p1 = &scene.verts[3 * size_t(scene.tris[3 * size_t(tri) + 1])];
            const float* p2 = &scene.verts[3 * size_t(scene.tris[3 * size_t(tri) + 2])];
            D3 nrm = cross(D3{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]}, D3{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]});
            if (!scene.ccwFront) nrm = nrm * -1.0;
            back += dot(nrm, d) > 0;  // the ray travels along the normal: it meets the back
        }
        if (nearestHit) *nearestHit = closest;
        return double(back) / double(directions.size());
    }
    // True when an occluder triangle the game draws as seen from `from` (its front, or either side of a two-sided shape)
    // crosses the segment from..to more than `margin` from both ends. A back face does not block: the game culls it.
    bool blocked(const Scene& scene, D3 from, D3 to, double margin) const {
        const D3 delta = to - from;
        const double len = length(delta);
        if (len <= 2 * margin) return false;
        const D3 d = delta * (1.0 / len);
        const double oo[3] = {from.x, from.y, from.z}, dd[3] = {d.x, d.y, d.z};
        // The part of the segment inside the grid: nothing outside it can block.
        double t0 = 0, t1 = len;
        for (int k = 0; k < 3; ++k) {
            const double lo = origin[k], hi = origin[k] + n[k] * cell;
            if (std::abs(dd[k]) < 1e-12) {
                if (oo[k] < lo || oo[k] > hi) return false;
                continue;
            }
            double a = (lo - oo[k]) / dd[k], b = (hi - oo[k]) / dd[k];
            if (a > b) std::swap(a, b);
            t0 = std::max(t0, a);
            t1 = std::min(t1, b);
        }
        if (t0 > t1) return false;
        int c[3], step[3];
        double tMax[3], tDelta[3];
        for (int k = 0; k < 3; ++k) {
            const double at = oo[k] + dd[k] * (t0 + 1e-6);
            c[k] = std::clamp(int(std::floor((at - origin[k]) / cell)), 0, n[k] - 1);
            if (dd[k] > 0) { step[k] = 1; tMax[k] = (origin[k] + (c[k] + 1) * cell - oo[k]) / dd[k]; tDelta[k] = cell / dd[k]; }
            else if (dd[k] < 0) { step[k] = -1; tMax[k] = (origin[k] + c[k] * cell - oo[k]) / dd[k]; tDelta[k] = -cell / dd[k]; }
            else { step[k] = 0; tMax[k] = tDelta[k] = 1e300; }
        }
        thread_local std::vector<uint32_t> stamp;
        thread_local uint32_t now = 0;
        if (stamp.size() != shapeOf.size()) { stamp.assign(shapeOf.size(), 0); now = 0; }
        if (++now == 0) { std::fill(stamp.begin(), stamp.end(), 0); now = 1; }
        for (;;) {
            for (const uint32_t t : bins[(size_t(c[2]) * n[1] + c[1]) * n[0] + c[0]]) {
                if (stamp[t] == now) continue;
                stamp[t] = now;
                const float* p0 = &scene.verts[3 * size_t(scene.tris[3 * size_t(t)])];
                const float* p1 = &scene.verts[3 * size_t(scene.tris[3 * size_t(t) + 1])];
                const float* p2 = &scene.verts[3 * size_t(scene.tris[3 * size_t(t) + 2])];
                const D3 v0{p0[0], p0[1], p0[2]}, e1 = D3{p1[0], p1[1], p1[2]} - v0, e2 = D3{p2[0], p2[1], p2[2]} - v0;
                const D3 pv = cross(d, e2);
                const double det = dot(e1, pv);
                if (std::abs(det) < 1e-12) continue;
                const double inv = 1.0 / det;
                const D3 tv = from - v0;
                const double u = dot(tv, pv) * inv;
                if (u < 0 || u > 1) continue;
                const D3 qv = cross(tv, e1);
                const double w = dot(d, qv) * inv;
                if (w < 0 || u + w > 1) continue;
                const double tt = dot(e2, qv) * inv;
                if (tt <= margin || tt >= len - margin) continue;
                if (scene.shapes[shapeOf[t]].flags & SF_DOUBLE_SIDED) return true;
                const double side = dot(cross(e1, e2), from - v0);
                if (scene.ccwFront ? side > 0 : side < 0) return true;
            }
            const int axis = tMax[0] < tMax[1] ? (tMax[0] < tMax[2] ? 0 : 2) : (tMax[1] < tMax[2] ? 1 : 2);
            if (tMax[axis] > t1) break;
            c[axis] += step[axis];
            if (c[axis] < 0 || c[axis] >= n[axis]) break;
            tMax[axis] += tDelta[axis];
        }
        return false;
    }
};

// ---------------------------------------------------------------------------------------------
// Previs tables, schema 2 (request key "previs"; generator/PrevisTable.h): the design of Faster Objects Fallout 4's vis/.
//  - View cells only where a camera can stand: columns of size_xy over the area, layers of size_z from z = 0, wherever a
//    walkable surface (navmesh, terrain) lies below with an eye height of eye_low..eye_high above it.
//  - Samples at each view cell's corners (bottom and top), its centre (bottom, middle, top), and standing samples at eye
//    height on every floor of each small square where occluders stand: a view cell with walls in it can hold a hall none of
//    its corners sees into. A sample under terrain moves up onto it; one inside a solid is lost, and a lost corner moves
//    towards the centre and along its cell edges until it is free.
//  - A depth cube per sample: front faces of the occluders (as the game culls), a guard band past each face, then eroded:
//    around every silhouette the depth is pushed back to the surface behind it by `shrink` world units seen from the sample.
//    A box is hidden only if every pixel it can touch on every face holds an eroded surface `depth_margin` nearer than it.
//  - A chunk is hidden from a view cell only when every valid sample hides every box of its geometry (each padded by
//    box_pad) and no box is within near_distance of the view cell; a view cell with fewer than min_valid_samples valid
//    samples, or fewer than min_valid_share of its lattice valid, hides nothing.
//  - Then rays from random camera points of each view cell to points on the surface of each chunk it hides: a chunk a ray
//    reaches past every occluder face is put back.

struct CellCube {
    int inner = 256, guard = 32;     // pixels per 90 degrees; pixels past each face edge, so erosion sees across a seam
    float nearZ = 4.f;
    float shrink = 32.f;             // occluder erosion in world units, seen from the sample
    float silhouetteRatio = 1.02f;   // neighbouring pixels further apart than this make a depth edge
    int Guard() const { return ((inner + 2 * guard + 31) / 32 * 32 - inner) / 2; }  // the width stays divisible by 32 (mips)
    int Width() const { return inner + 2 * Guard(); }
};

// A face looks along forward * sign; its image axes are the other two. On the GPU the image row runs with `up`, so a front
// face is counter-clockwise on screen where frontCounterClockwise is set (for cross(v1 - v0, v2 - v0) towards the eye).
struct CubeFace { int forward, right, up; float sign; bool frontCounterClockwise; };
constexpr CubeFace kCubeFaces[6] = {{0, 1, 2, 1.f, true}, {0, 1, 2, -1.f, false}, {1, 0, 2, 1.f, false},
                                    {1, 0, 2, -1.f, true}, {2, 0, 1, 1.f, true}, {2, 0, 1, -1.f, false}};
// Erosion radius classes: a source of a class reaches at least `radius` pixels and less than (texels + 1) << level, so at most
// 1.33 times the class radius; larger radii work on smaller images.
struct ErosionClass { int radius, level, texels; };
constexpr ErosionClass kErosion[] = {{1, 0, 1}, {2, 0, 2}, {3, 0, 3}, {4, 0, 4}, {6, 1, 3}, {8, 1, 4}, {12, 2, 3}, {16, 2, 4}, {24, 3, 3}, {32, 3, 4}};
constexpr int kErosionClasses = int(sizeof(kErosion) / sizeof(kErosion[0]));

// Minimum over a square window of half-width `texels`, in place.
void minWindow(std::vector<float>& image, int width, int texels, std::vector<float>& scratch) {
    const size_t n = size_t(width) * width;
    if (scratch.size() < n) scratch.resize(n);
    float* src = image.data();
    float* dst = scratch.data();
    std::memcpy(dst, src, n * sizeof(float));
    for (int y = 0; y < width; ++y) {
        const float* s = src + size_t(y) * width;
        float* d = dst + size_t(y) * width;
        for (int o = 1; o <= texels && o < width; ++o) {
            const int count = width - o;
            for (int x = 0; x < count; ++x) d[x] = std::min(d[x], s[x + o]);
            for (int x = 0; x < count; ++x) d[x + o] = std::min(d[x + o], s[x]);
        }
    }
    std::memcpy(src, dst, n * sizeof(float));
    for (int o = 1; o <= texels && o < width; ++o)
        for (int y = 0; y + o < width; ++y) {
            const float* far1 = dst + size_t(y + o) * width;
            const float* near1 = dst + size_t(y) * width;
            float* lower = src + size_t(y) * width;
            float* upper = src + size_t(y + o) * width;
            for (int x = 0; x < width; ++x) lower[x] = std::min(lower[x], far1[x]);
            for (int x = 0; x < width; ++x) upper[x] = std::min(upper[x], near1[x]);
        }
}

// The CPU depth cube (self-tests, and bakes without a GPU). Every shortcut errs towards drawing: back faces never occlude, a
// pixel keeps the far end of the surface over it, and coverage comes from pixel centres before a full pixel of erosion.
class DepthCube {
public:
    explicit DepthCube(const CellCube& o) : o_(o) {
        width_ = o_.Width();
        uvMax_ = float(width_) / float(o_.inner);
        scale_ = float(width_) * 0.5f / uvMax_;
        levels_ = 1;
        while (width_ % (1 << levels_) == 0 && (width_ >> levels_) >= 2) ++levels_;
        depth_.assign(6, std::vector<float>(size_t(width_) * width_, 0.f));
        mips_.assign(6, std::vector<std::vector<float>>(size_t(levels_)));
        for (auto& face : mips_)
            for (int l = 0; l < levels_; ++l) face[size_t(l)].assign(size_t(width_ >> l) * size_t(width_ >> l), 0.f);
        eroders_.resize(kErosionClasses);
        for (int c = 0; c < kErosionClasses; ++c) {
            const int w = width_ >> kErosion[c].level;
            eroders_[size_t(c)].assign(size_t(w) * w, 0.f);
        }
    }
    void Render(const Scene& s, const std::vector<uint32_t>& shapes, const float eye[3]) {
        for (auto& f : depth_) std::fill(f.begin(), f.end(), 0.f);
        std::memcpy(eye_, eye, sizeof eye_);
        for (const uint32_t si : shapes) {
            const Shape& sh = s.shapes[si];
            float lo[3], hi[3];
            for (int k = 0; k < 3; ++k) { lo[k] = sh.boxMin[k] - eye[k]; hi[k] = sh.boxMax[k] - eye[k]; }
            int mask = 0;
            for (int f = 0; f < 6; ++f) {
                const CubeFace& a = kCubeFaces[f];
                const float z1 = a.sign > 0.f ? hi[a.forward] : -lo[a.forward];
                if (z1 < o_.nearZ) continue;
                const float limit = z1 * uvMax_;
                if (lo[a.right] > limit || hi[a.right] < -limit || lo[a.up] > limit || hi[a.up] < -limit) continue;
                mask |= 1 << f;
            }
            if (!mask) continue;
            const bool twoSided = (sh.flags & SF_DOUBLE_SIDED) != 0;
            for (uint32_t k = 0; k < sh.numTris; ++k) {
                const uint32_t* t = &s.tris[3 * size_t(sh.firstTri + k)];
                float p[3][3];
                for (int v = 0; v < 3; ++v)
                    for (int c = 0; c < 3; ++c) p[v][c] = s.verts[3 * size_t(t[v]) + c] - eye[c];
                if (!twoSided) {
                    const float e1[3] = {p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]};
                    const float e2[3] = {p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]};
                    const float n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
                    const float side = -(n[0] * p[0][0] + n[1] * p[0][1] + n[2] * p[0][2]);  // n . (eye - v0)
                    if (s.ccwFront ? side <= 0.f : side >= 0.f) continue;
                }
                for (int f = 0; f < 6; ++f)
                    if (mask & (1 << f)) RenderTriangle(f, p[0], p[1], p[2]);
            }
        }
    }
    // Erosion and the min pyramids; call once after Render, before BoxHidden.
    void Finish() {
        const float pixelsPerUv = float(o_.inner) * 0.5f;
        const float marginPixels = o_.shrink * pixelsPerUv;  // radius in pixels = 1 + this * inverse depth
        constexpr float kNothing = std::numeric_limits<float>::max();
        bool used[kErosionClasses];
        for (size_t f = 0; f < 6; ++f) {
            const float* d = depth_[f].data();
            for (int c = 0; c < kErosionClasses; ++c) used[c] = false;
            // Sources: the near side of every depth edge. Whatever is on its far side may show through within the radius.
            for (int y = 0; y < width_; ++y) {
                const float* line = d + size_t(y) * width_;
                const float* above = y > 0 ? line - width_ : line;
                const float* below = y + 1 < width_ ? line + width_ : line;
                for (int x = 0; x < width_; ++x) {
                    const float here = line[x];
                    if (here <= 0.f) continue;
                    float beyond = std::min(above[x], below[x]);
                    if (x > 0) beyond = std::min(beyond, line[x - 1]);
                    if (x + 1 < width_) beyond = std::min(beyond, line[x + 1]);
                    if (beyond * o_.silhouetteRatio >= here) continue;
                    const float radius = 1.f + marginPixels * here;
                    int c = 0;
                    while (c + 1 < kErosionClasses && float(kErosion[c].radius) < radius) ++c;
                    const int level = kErosion[c].level;
                    auto& image = eroders_[size_t(c)];
                    if (!used[c]) { std::fill(image.begin(), image.end(), kNothing); used[c] = true; }
                    float& cell = image[size_t(y >> level) * size_t(width_ >> level) + size_t(x >> level)];
                    cell = std::min(cell, beyond);
                }
            }
            auto& mip0 = mips_[f][0];
            std::memcpy(mip0.data(), d, size_t(width_) * width_ * sizeof(float));
            for (int c = 0; c < kErosionClasses; ++c) {
                if (!used[c]) continue;
                const int level = kErosion[c].level, w = width_ >> level;
                auto& image = eroders_[size_t(c)];
                minWindow(image, w, kErosion[c].texels, scratch_);
                for (int y = 0; y < width_; ++y) {
                    const float* from = image.data() + size_t(y >> level) * w;
                    float* to = mip0.data() + size_t(y) * width_;
                    for (int x = 0; x < width_; ++x) to[x] = std::min(to[x], from[x >> level]);
                }
            }
            for (int l = 1; l < levels_; ++l) {
                const int w = width_ >> l, pw = width_ >> (l - 1);
                const float* parent = mips_[f][size_t(l - 1)].data();
                float* out = mips_[f][size_t(l)].data();
                for (int y = 0; y < w; ++y)
                    for (int x = 0; x < w; ++x) {
                        const float* a = parent + size_t(y * 2) * pw + x * 2;
                        out[size_t(y) * w + x] = std::min(std::min(a[0], a[1]), std::min(a[pw], a[pw + 1]));
                    }
            }
        }
    }
    bool BoxHidden(const float lo[3], const float hi[3], float depthMargin) const {
        const float rel0[3] = {lo[0] - eye_[0], lo[1] - eye_[1], lo[2] - eye_[2]};
        const float rel1[3] = {hi[0] - eye_[0], hi[1] - eye_[1], hi[2] - eye_[2]};
        bool anyFace = false;
        for (int f = 0; f < 6; ++f) {
            const CubeFace& a = kCubeFaces[f];
            const float zMin = a.sign > 0.f ? rel0[a.forward] : -rel1[a.forward];
            const float zMax = a.sign > 0.f ? rel1[a.forward] : -rel0[a.forward];
            const float u0 = rel0[a.right], u1 = rel1[a.right], v0 = rel0[a.up], v1 = rel1[a.up];
            if (zMax <= 0.f) continue;
            // Inside this face's frustum |u| <= z and |v| <= z, so the box's nearest part there is at least this far.
            const float minAbsU = u0 > 0.f ? u0 : (u1 < 0.f ? -u1 : 0.f);
            const float minAbsV = v0 > 0.f ? v0 : (v1 < 0.f ? -v1 : 0.f);
            const float zNear = std::max({zMin, minAbsU, minAbsV});
            if (zNear > zMax) continue;
            anyFace = true;
            const float zSafe = zNear - depthMargin;
            if (zSafe <= o_.nearZ) return false;  // the box reaches the eye
            const float inverseNear = 1.f / std::max(zNear, 1e-3f), inverseFar = 1.f / zMax;
            const float uMin = std::clamp(std::min(u0 * inverseNear, u0 * inverseFar), -1.f, 1.f);
            const float uMax = std::clamp(std::max(u1 * inverseNear, u1 * inverseFar), -1.f, 1.f);
            const float vMin = std::clamp(std::min(v0 * inverseNear, v0 * inverseFar), -1.f, 1.f);
            const float vMax = std::clamp(std::max(v1 * inverseNear, v1 * inverseFar), -1.f, 1.f);
            const float half = float(width_) * 0.5f;
            const int x0 = std::max(0, int(std::floor(uMin * scale_ + half)) - 1), y0 = std::max(0, int(std::floor(vMin * scale_ + half)) - 1);
            const int x1 = std::min(width_ - 1, int(std::ceil(uMax * scale_ + half)) + 1), y1 = std::min(width_ - 1, int(std::ceil(vMax * scale_ + half)) + 1);
            const float minInverse = 1.f / zSafe;
            const int extent = std::max(x1 - x0, y1 - y0) + 1;
            int level = 0;
            while ((extent >> level) > 2 && level + 1 < levels_) ++level;
            for (int ty = y0 >> level; ty <= (y1 >> level); ++ty)
                for (int tx = x0 >> level; tx <= (x1 >> level); ++tx)
                    if (!RectAllNearer(f, level, x0, y0, x1, y1, tx, ty, minInverse)) return false;
        }
        return anyFace;
    }
    float ErodedAt(int face, int x, int y) const { return mips_[size_t(face)][0][size_t(y) * width_ + x]; }
    int Width() const { return width_; }

private:
    void RenderTriangle(int face, const float* a, const float* b, const float* c) {
        const CubeFace& axes = kCubeFaces[face];
        float p[3][3];
        const float* src[3] = {a, b, c};
        for (int v = 0; v < 3; ++v) {
            p[v][0] = src[v][axes.right];
            p[v][1] = src[v][axes.up];
            p[v][2] = src[v][axes.forward] * axes.sign;
        }
        if (p[0][2] < o_.nearZ && p[1][2] < o_.nearZ && p[2][2] < o_.nearZ) return;
        const float m0 = std::max(p[0][2], 0.f) * uvMax_, m1 = std::max(p[1][2], 0.f) * uvMax_, m2 = std::max(p[2][2], 0.f) * uvMax_;
        if ((p[0][0] > m0 && p[1][0] > m1 && p[2][0] > m2) || (p[0][0] < -m0 && p[1][0] < -m1 && p[2][0] < -m2) ||
            (p[0][1] > m0 && p[1][1] > m1 && p[2][1] > m2) || (p[0][1] < -m0 && p[1][1] < -m1 && p[2][1] < -m2))
            return;
        if (p[0][2] >= o_.nearZ && p[1][2] >= o_.nearZ && p[2][2] >= o_.nearZ) { RasterTriangle(face, p[0], p[1], p[2]); return; }
        float poly[4][3];
        int n = 0;
        for (int k = 0; k < 3; ++k) {
            const float* u = p[k];
            const float* v = p[(k + 1) % 3];
            const bool ui = u[2] >= o_.nearZ, vi = v[2] >= o_.nearZ;
            if (ui) std::memcpy(poly[n++], u, 12);
            if (ui != vi) {
                const float s = (o_.nearZ - u[2]) / (v[2] - u[2]);
                for (int q = 0; q < 3; ++q) poly[n][q] = u[q] + s * (v[q] - u[q]);
                poly[n++][2] = o_.nearZ;
            }
        }
        for (int k = 1; k + 1 < n; ++k) RasterTriangle(face, poly[0], poly[k], poly[k + 1]);
    }
    // Inputs in face space with z >= nearZ. 1/z is linear on the screen; a pixel keeps the far end of the plane over it.
    void RasterTriangle(int face, const float* p0, const float* p1, const float* p2) {
        const float half = float(width_) * 0.5f;
        const float iz0 = 1.f / p0[2], iz1 = 1.f / p1[2], iz2 = 1.f / p2[2];
        double x0 = double(p0[0]) * iz0 * scale_ + half, y0 = double(p0[1]) * iz0 * scale_ + half;
        double x1 = double(p1[0]) * iz1 * scale_ + half, y1 = double(p1[1]) * iz1 * scale_ + half;
        double x2 = double(p2[0]) * iz2 * scale_ + half, y2 = double(p2[1]) * iz2 * scale_ + half;
        double area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if (area == 0.0) return;
        float a0 = iz0, a1 = iz1, a2 = iz2;
        if (area < 0.0) { std::swap(x1, x2); std::swap(y1, y2); std::swap(a1, a2); area = -area; }
        const int bx0 = std::max(0, int(std::floor(std::min({x0, x1, x2})))), by0 = std::max(0, int(std::floor(std::min({y0, y1, y2}))));
        const int bx1 = std::min(width_ - 1, int(std::ceil(std::max({x0, x1, x2})))), by1 = std::min(width_ - 1, int(std::ceil(std::max({y0, y1, y2}))));
        if (bx0 > bx1 || by0 > by1) return;
        const double dx1 = x1 - x0, dy1 = y1 - y0, dx2 = x2 - x0, dy2 = y2 - y0, d1 = a1 - a0, d2 = a2 - a0;
        const double slopeX = (d1 * dy2 - d2 * dy1) / area, slopeY = (d2 * dx1 - d1 * dx2) / area;
        const float minInverse = std::min({a0, a1, a2});
        const double pixelSlack = 0.5 * (std::abs(slopeX) + std::abs(slopeY));
        const double px = bx0 + 0.5, py = by0 + 0.5;
        double row0 = (x1 - x0) * (py - y0) - (y1 - y0) * (px - x0);
        double row1 = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1);
        double row2 = (x0 - x2) * (py - y2) - (y0 - y2) * (px - x2);
        const double stepX0 = -(y1 - y0), stepY0 = x1 - x0, stepX1 = -(y2 - y1), stepY1 = x2 - x1, stepX2 = -(y0 - y2), stepY2 = x0 - x2;
        double rowDepth = a0 + slopeX * (px - x0) + slopeY * (py - y0) - pixelSlack;
        float* image = depth_[size_t(face)].data();
        for (int y = by0; y <= by1; ++y) {
            double e0 = row0, e1 = row1, e2 = row2, z = rowDepth;
            float* line = image + size_t(y) * width_;
            for (int x = bx0; x <= bx1; ++x) {
                if (e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0) line[x] = std::max(line[x], std::max(float(z), minInverse));
                e0 += stepX0; e1 += stepX1; e2 += stepX2; z += slopeX;
            }
            row0 += stepY0; row1 += stepY1; row2 += stepY2; rowDepth += slopeY;
        }
    }
    // Are all pixels of the inclusive rect nearer than minInverse? A texel whose farthest value passes decides at once; a
    // failing texel looks at its children.
    bool RectAllNearer(int face, int level, int x0, int y0, int x1, int y1, int tx, int ty, float minInverse) const {
        const auto& image = mips_[size_t(face)][size_t(level)];
        const int w = width_ >> level;
        if (image[size_t(ty) * w + tx] > minInverse) return true;
        if (level == 0) return false;
        for (int cy = ty * 2; cy <= ty * 2 + 1; ++cy)
            for (int cx = tx * 2; cx <= tx * 2 + 1; ++cx) {
                const int span = 1 << (level - 1), ax = cx * span, ay = cy * span;
                if (ax > x1 || ax + span - 1 < x0 || ay > y1 || ay + span - 1 < y0) continue;
                if (!RectAllNearer(face, level - 1, x0, y0, x1, y1, cx, cy, minInverse)) return false;
            }
        return true;
    }

    CellCube o_;
    int width_ = 0, levels_ = 0;
    float uvMax_ = 1.f, scale_ = 1.f;
    float eye_[3]{};
    std::vector<std::vector<float>> depth_;
    std::vector<std::vector<std::vector<float>>> mips_;
    std::vector<std::vector<float>> eroders_;
    std::vector<float> scratch_;
};

#ifdef _WIN32
// The GPU depth cubes: the CPU's answers step by step (the same erosion classes and radii, the same box test down to single
// pixels). What differs is the rasterization rule (the hardware's snapped edges and top-left rule) and the slope bias that
// pushes depth further than the CPU's half-pixel slack.
constexpr const char* kCellShaders = R"HLSL(
cbuffer FaceCB : register(b0) {
    float3 eye;      float nearZ;
    float3 right;    float uvInverse;
    float3 up;       float facePad0;
    float3 forward;  float facePad1;
};
float4 DepthVS(float3 position : POSITION) : SV_Position {
    const float3 r = position - eye;
    return float4(dot(r, right) * uvInverse, -dot(r, up) * uvInverse, nearZ, dot(r, forward));
}

cbuffer ErodeCB : register(b1) {
    uint width;        float marginPixels;  float silhouetteRatio;  uint classCount;
    uint totalTexels;  uint rowThreads;     uint erodePad1;         uint erodePad2;
    uint4 classInfo[10];  // element offset, width at its level, level | texels << 8, radius (float bits)
};
Texture2DArray<float> Depth : register(t0);
RWByteAddressBuffer ClassMinOut : register(u0);
RWByteAddressBuffer UsedOut : register(u1);
groupshared uint groupUsed;

[numthreads(8, 8, 1)] void SourcesCS(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    if (gi == 0) groupUsed = 0;
    GroupMemoryBarrierWithGroupSync();
    if (id.x < width && id.y < width) {
        const int3 p = int3(id);
        const int last = int(width) - 1;
        const float here = Depth[p];
        if (here > 0.0) {
            const float beyond = min(min(Depth[int3(max(p.x - 1, 0), p.y, p.z)], Depth[int3(min(p.x + 1, last), p.y, p.z)]),
                                     min(Depth[int3(p.x, max(p.y - 1, 0), p.z)], Depth[int3(p.x, min(p.y + 1, last), p.z)]));
            if (beyond * silhouetteRatio < here) {
                const float radius = 1.0 + marginPixels * here;
                uint c = 0;
                [loop] while (c + 1 < classCount && asfloat(classInfo[c].w) < radius) ++c;
                const uint level = classInfo[c].z & 0xFFu, w = classInfo[c].y;
                const uint index = classInfo[c].x + (id.z * w + (id.y >> level)) * w + (id.x >> level);
                uint previous;
                ClassMinOut.InterlockedMin(index * 4, asuint(beyond), previous);
                InterlockedOr(groupUsed, 1u << c);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && groupUsed != 0) {
        uint previous;
        UsedOut.InterlockedOr(0, groupUsed, previous);
    }
}

ByteAddressBuffer ClassMinIn : register(t1);
ByteAddressBuffer UsedIn : register(t2);
RWByteAddressBuffer RowMinOut : register(u0);
[numthreads(64, 1, 1)] void RowCS(uint3 id : SV_DispatchThreadID) {
    const uint i = id.y * rowThreads + id.x;
    if (i >= totalTexels) return;
    uint c = 0;
    [loop] while (c + 1 < classCount && i >= classInfo[c + 1].x) ++c;
    if (!(UsedIn.Load(0) & (1u << c))) return;
    const uint w = classInfo[c].y, texels = classInfo[c].z >> 8;
    const uint x = (i - classInfo[c].x) % w;
    float v = asfloat(ClassMinIn.Load(i * 4));
    for (uint o = 1; o <= texels; ++o) {
        if (x >= o) v = min(v, asfloat(ClassMinIn.Load((i - o) * 4)));
        if (x + o < w) v = min(v, asfloat(ClassMinIn.Load((i + o) * 4)));
    }
    RowMinOut.Store(i * 4, asuint(v));
}

ByteAddressBuffer RowMinIn : register(t1);
RWTexture2DArray<float> ErodedOut : register(u0);
[numthreads(8, 8, 1)] void CombineCS(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= width) return;
    float value = Depth[int3(id)];
    const uint used = UsedIn.Load(0);
    for (uint c = 0; c < classCount; ++c) {
        if (!(used & (1u << c))) continue;
        const uint w = classInfo[c].y, level = classInfo[c].z & 0xFFu;
        const int texels = int(classInfo[c].z >> 8);
        const uint x = id.x >> level;
        const int y = int(id.y >> level);
        const uint base = classInfo[c].x + id.z * w * w;
        for (int dy = -texels; dy <= texels; ++dy) {
            const int yy = y + dy;
            if (yy < 0 || yy >= int(w)) continue;
            value = min(value, asfloat(RowMinIn.Load((base + uint(yy) * w + x) * 4)));
        }
    }
    ErodedOut[id] = value;
}

Texture2DArray<float> MipIn : register(t3);
RWTexture2DArray<float> MipOut : register(u0);
cbuffer MipCB : register(b3) {
    uint mipWidth;  uint mipPad0;  uint mipPad1;  uint mipPad2;
};
[numthreads(8, 8, 1)] void MipCS(uint3 id : SV_DispatchThreadID) {
    if (id.x >= mipWidth || id.y >= mipWidth) return;
    const int3 p = int3(id);
    const int x = p.x * 2, y = p.y * 2;
    MipOut[p] = min(min(MipIn[int3(x, y, p.z)], MipIn[int3(x + 1, y, p.z)]), min(MipIn[int3(x, y + 1, p.z)], MipIn[int3(x + 1, y + 1, p.z)]));
}

cbuffer TestCB : register(b2) {
    float3 testEye;      float depthMargin;
    float testNearZ;     float scale;     float halfWidth;   uint chunkCount;
    uint outWordOffset;  int testWidth;   int levels;        uint testPad;
};
Texture2DArray<float> Eroded : register(t4);
StructuredBuffer<float4> Boxes : register(t5);    // lo, hi per box, padded already
StructuredBuffer<uint2> Chunks : register(t6);    // first box, box count
RWByteAddressBuffer HiddenOut : register(u1);
groupshared uint groupMask[2];

static const int kForward[6] = {0, 0, 1, 1, 2, 2};
static const int kRight[6] = {1, 1, 0, 0, 0, 0};
static const int kUp[6] = {2, 2, 2, 2, 1, 1};
static const float kSign[6] = {1.0, -1.0, 1.0, -1.0, 1.0, -1.0};

bool RectAllNearer(int f, int startLevel, int x0, int y0, int x1, int y1, float needed) {
    uint stack[64];
    int top = 0;
    for (int ty = y0 >> startLevel; ty <= (y1 >> startLevel); ++ty) {
        for (int tx = x0 >> startLevel; tx <= (x1 >> startLevel); ++tx) {
            if (top >= 64) return false;
            stack[top++] = (uint(startLevel) << 28) | (uint(ty) << 14) | uint(tx);
        }
    }
    [loop] while (top > 0) {
        const uint e = stack[--top];
        const int level = int(e >> 28), ty = int((e >> 14) & 0x3FFFu), tx = int(e & 0x3FFFu);
        if (Eroded.Load(int4(tx, ty, f, level)) > needed) continue;
        if (level == 0) return false;
        const int span = 1 << (level - 1);
        for (int cy = ty * 2; cy <= ty * 2 + 1; ++cy) {
            for (int cx = tx * 2; cx <= tx * 2 + 1; ++cx) {
                const int ax = cx * span, ay = cy * span;
                if (ax > x1 || ax + span - 1 < x0 || ay > y1 || ay + span - 1 < y0) continue;
                if (top < 64) stack[top++] = (uint(level - 1) << 28) | (uint(cy) << 14) | uint(cx);
                else return false;  // never expected; drawing is the safe answer
            }
        }
    }
    return true;
}

bool BoxHidden(float3 lo, float3 hi) {
    const float3 rel0 = lo - testEye, rel1 = hi - testEye;
    bool anyFace = false;
    for (int f = 0; f < 6; ++f) {
        const float zMin = kSign[f] > 0.0 ? rel0[kForward[f]] : -rel1[kForward[f]];
        const float zMax = kSign[f] > 0.0 ? rel1[kForward[f]] : -rel0[kForward[f]];
        if (zMax <= 0.0) continue;
        const float u0 = rel0[kRight[f]], u1 = rel1[kRight[f]], v0 = rel0[kUp[f]], v1 = rel1[kUp[f]];
        const float minAbsU = u0 > 0.0 ? u0 : (u1 < 0.0 ? -u1 : 0.0);
        const float minAbsV = v0 > 0.0 ? v0 : (v1 < 0.0 ? -v1 : 0.0);
        const float zNear = max(zMin, max(minAbsU, minAbsV));
        if (zNear > zMax) continue;
        anyFace = true;
        const float zSafe = zNear - depthMargin;
        if (zSafe <= testNearZ) return false;
        const float inverseNear = 1.0 / max(zNear, 0.001), inverseFar = 1.0 / zMax;
        const float uMin = clamp(min(u0 * inverseNear, u0 * inverseFar), -1.0, 1.0), uMax = clamp(max(u1 * inverseNear, u1 * inverseFar), -1.0, 1.0);
        const float vMin = clamp(min(v0 * inverseNear, v0 * inverseFar), -1.0, 1.0), vMax = clamp(max(v1 * inverseNear, v1 * inverseFar), -1.0, 1.0);
        const int x0 = max(0, int(floor(uMin * scale + halfWidth)) - 1), y0 = max(0, int(floor(vMin * scale + halfWidth)) - 1);
        const int x1 = min(testWidth - 1, int(ceil(uMax * scale + halfWidth)) + 1), y1 = min(testWidth - 1, int(ceil(vMax * scale + halfWidth)) + 1);
        const float needed = testNearZ / zSafe;  // stored depth is nearZ / z: larger is nearer
        const int extent = max(x1 - x0, y1 - y0) + 1;
        int level = 0;
        while ((extent >> level) > 2 && level + 1 < levels) ++level;
        if (!RectAllNearer(f, level, x0, y0, x1, y1, needed)) return false;
    }
    return anyFace;
}

[numthreads(64, 1, 1)] void TestCS(uint3 id : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    if (gtid.x < 2) groupMask[gtid.x] = 0;
    GroupMemoryBarrierWithGroupSync();
    const uint chunk = id.x;
    if (chunk < chunkCount) {
        const uint2 range = Chunks[chunk];
        bool hidden = range.y != 0;
        for (uint b = 0; b < range.y && hidden; ++b) hidden = BoxHidden(Boxes[(range.x + b) * 2].xyz, Boxes[(range.x + b) * 2 + 1].xyz);
        if (hidden) InterlockedOr(groupMask[gtid.x >> 5], 1u << (gtid.x & 31u));
    }
    GroupMemoryBarrierWithGroupSync();
    if (gtid.x < 2) {
        const uint word = gid.x * 2 + gtid.x;
        if (word * 32 < chunkCount) HiddenOut.Store((outWordOffset + word) * 4, groupMask[gtid.x]);
    }
}
)HLSL";

class GpuCells {
public:
    static constexpr int kBatchSamples = 16;          // samples between readbacks; two batches in flight
    static constexpr int kMaxMipLevels = 8;
    static constexpr uint32_t kNothing = 0x7F7FFFFFu;  // FLT_MAX: no eroder
    static constexpr uint32_t kGroupTriangles = 16384; // occluder triangles per draw, culled per face by their box
    static constexpr uint32_t kFlushTriangles = 262144;// flushed this often so a game's frames interleave

    // duty: the share of wall time the bake may keep the GPU busy (1 = flat out); a game shares the GPU with it.
    GpuCells(const Scene& s, const std::vector<uint32_t>& occluders, const CellCube& cube, bool warp, double duty = 1.0)
        : scene_(s), cube_(cube), duty_(std::clamp(duty, 0.05, 1.0)) {
        const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_0};
        HRESULT hr = D3D11CreateDevice(nullptr, warp ? D3D_DRIVER_TYPE_WARP : D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, levels, 1,
                                       D3D11_SDK_VERSION, &device_, nullptr, &context_);
        require(SUCCEEDED(hr), "GPU previs: no Direct3D 11 device");
        ComPtr<IDXGIDevice> dxgi;
        if (SUCCEEDED(device_.As(&dxgi))) dxgi->SetGPUThreadPriority(-7);  // yield to a running game
        Compile();
        MakeCube();
        Upload(occluders);
    }
    // Target boxes (lo xyz, 0, hi xyz, 0 per box, padded) and per chunk its first box and box count.
    void SetTargets(const std::vector<float>& boxes, const std::vector<uint32_t>& ranges, float depthMargin) {
        depthMargin_ = depthMargin;
        chunkCount_ = static_cast<uint32_t>(ranges.size() / 2);
        wordCount32_ = std::max<uint32_t>(1, (chunkCount_ + 31) / 32);
        const auto structured = [&](const void* data, size_t count, UINT stride, ComPtr<ID3D11Buffer>& buffer, ComPtr<ID3D11ShaderResourceView>& view) {
            D3D11_BUFFER_DESC d{};
            d.ByteWidth = static_cast<UINT>(std::max<size_t>(count, 1) * stride);
            d.Usage = D3D11_USAGE_IMMUTABLE;
            d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
            d.StructureByteStride = stride;
            std::vector<uint8_t> padded(d.ByteWidth, 0);
            if (count) std::memcpy(padded.data(), data, count * stride);
            D3D11_SUBRESOURCE_DATA init{padded.data(), 0, 0};
            require(SUCCEEDED(device_->CreateBuffer(&d, &init, buffer.ReleaseAndGetAddressOf())), "GPU previs: target buffer");
            require(SUCCEEDED(device_->CreateShaderResourceView(buffer.Get(), nullptr, view.ReleaseAndGetAddressOf())), "GPU previs: target view");
        };
        structured(boxes.data(), boxes.size() / 4, 16, boxBuffer_, boxSrv_);
        structured(ranges.data(), ranges.size() / 2, 8, chunkBuffer_, chunkSrv_);
        const uint32_t wordsNeeded = wordCount32_ * kBatchSamples * 2;
        D3D11_BUFFER_DESC d{};
        d.ByteWidth = wordsNeeded * 4;
        d.Usage = D3D11_USAGE_DEFAULT;
        d.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
        d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
        require(SUCCEEDED(device_->CreateBuffer(&d, nullptr, hiddenBuffer_.ReleaseAndGetAddressOf())), "GPU previs: result buffer");
        D3D11_UNORDERED_ACCESS_VIEW_DESC u{};
        u.Format = DXGI_FORMAT_R32_TYPELESS;
        u.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
        u.Buffer.NumElements = wordsNeeded;
        u.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
        require(SUCCEEDED(device_->CreateUnorderedAccessView(hiddenBuffer_.Get(), &u, hiddenUav_.ReleaseAndGetAddressOf())), "GPU previs: result view");
        D3D11_BUFFER_DESC st{};
        st.ByteWidth = d.ByteWidth / 2;
        st.Usage = D3D11_USAGE_STAGING;
        st.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        for (auto& staging : hiddenStaging_) require(SUCCEEDED(device_->CreateBuffer(&st, nullptr, staging.ReleaseAndGetAddressOf())), "GPU previs: staging");
    }
    // For each index in `wanted`: a cube at eyes[index], its hidden bits written to bits + index * words.
    void Run(const std::vector<std::array<float, 3>>& eyes, const std::vector<uint32_t>& wanted, std::vector<uint64_t>& bits, uint32_t words) {
        const uint32_t wordBytes = wordCount32_ * 4;
        const auto readBack = [&](size_t start, size_t count, int half) {
            D3D11_MAPPED_SUBRESOURCE mapped{};
            require(SUCCEEDED(context_->Map(hiddenStaging_[half].Get(), 0, D3D11_MAP_READ, 0, &mapped)), "GPU previs: read back");
            for (size_t i = 0; i < count; ++i) {
                uint64_t* out = bits.data() + size_t(wanted[start + i]) * words;
                std::memset(out, 0, words * sizeof(uint64_t));
                std::memcpy(out, static_cast<const char*>(mapped.pData) + i * wordBytes, std::min<size_t>(wordBytes, words * sizeof(uint64_t)));
            }
            context_->Unmap(hiddenStaging_[half].Get(), 0);
        };
        size_t pendingStart = 0, pendingCount = 0;
        int pendingHalf = -1, half = 0;
        for (size_t start = 0; start < wanted.size(); start += kBatchSamples) {
            const auto begin = std::chrono::steady_clock::now();
            const size_t count = std::min<size_t>(kBatchSamples, wanted.size() - start);
            for (size_t i = 0; i < count; ++i) {
                const auto& eye = eyes[wanted[start + i]];
                RenderCube(eye.data());
                FinishAndTest(eye.data(), (uint32_t(half) * kBatchSamples + uint32_t(i)) * wordCount32_);
            }
            D3D11_BOX region{};
            region.left = uint32_t(half) * kBatchSamples * wordBytes;
            region.right = region.left + uint32_t(count) * wordBytes;
            region.bottom = region.back = 1;
            context_->CopySubresourceRegion(hiddenStaging_[half].Get(), 0, 0, 0, 0, hiddenBuffer_.Get(), 0, &region);
            context_->Flush();
            if (pendingHalf >= 0) readBack(pendingStart, pendingCount, pendingHalf);
            pendingStart = start;
            pendingCount = count;
            pendingHalf = half;
            half ^= 1;
            if (duty_ < 1.0) {
                // The readback above waited for the batch before, so the time since `begin` bounds a batch's GPU time.
                const double busy = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
                std::this_thread::sleep_for(std::chrono::duration<double>(busy * (1.0 - duty_) / duty_));
            }
        }
        if (pendingHalf >= 0) readBack(pendingStart, pendingCount, pendingHalf);
    }

private:
    struct FaceConstants { float eye[3], nearZ, right[3], uvInverse, up[3], pad0, forward[3], pad1; };
    struct ErodeConstants { uint32_t width; float marginPixels, silhouetteRatio; uint32_t classCount; uint32_t totalTexels, rowThreads, pad[2]; uint32_t classInfo[10][4]; };
    struct MipConstants { uint32_t width, pad[3]; };
    struct TestConstants { float eye[3], depthMargin, nearZ, scale, halfWidth; uint32_t chunkCount, outWordOffset; int32_t width, levels; uint32_t pad; };
    struct Group { float lo[3], hi[3]; uint32_t firstIndex = 0, indexCount = 0; bool twoSided = false; };
    struct RawBuffer {
        ComPtr<ID3D11Buffer> buffer;
        ComPtr<ID3D11UnorderedAccessView> uav;
        ComPtr<ID3D11ShaderResourceView> srv;
        void Make(ID3D11Device* device, uint32_t count) {
            const uint32_t words = std::max<uint32_t>(count, 4);
            D3D11_BUFFER_DESC d{};
            d.ByteWidth = words * 4;
            d.Usage = D3D11_USAGE_DEFAULT;
            d.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
            d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
            require(SUCCEEDED(device->CreateBuffer(&d, nullptr, buffer.ReleaseAndGetAddressOf())), "GPU previs: erosion buffer");
            D3D11_UNORDERED_ACCESS_VIEW_DESC u{};
            u.Format = DXGI_FORMAT_R32_TYPELESS;
            u.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
            u.Buffer.NumElements = words;
            u.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
            require(SUCCEEDED(device->CreateUnorderedAccessView(buffer.Get(), &u, uav.ReleaseAndGetAddressOf())), "GPU previs: erosion view");
            D3D11_SHADER_RESOURCE_VIEW_DESC s{};
            s.Format = DXGI_FORMAT_R32_TYPELESS;
            s.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
            s.BufferEx.NumElements = words;
            s.BufferEx.Flags = D3D11_BUFFEREX_SRV_FLAG_RAW;
            require(SUCCEEDED(device->CreateShaderResourceView(buffer.Get(), &s, srv.ReleaseAndGetAddressOf())), "GPU previs: erosion read view");
        }
    };

    ComPtr<ID3DBlob> Blob(const char* entry, const char* target) {
        ComPtr<ID3DBlob> code, errors;
        const HRESULT hr = D3DCompile(kCellShaders, std::strlen(kCellShaders), "previs-cells", nullptr, nullptr, entry, target,
                                      D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &errors);
        require(SUCCEEDED(hr), std::string("GPU previs shader ") + entry + ": " + (errors ? static_cast<const char*>(errors->GetBufferPointer()) : "compile failed"));
        return code;
    }
    void Compile() {
        auto vs = Blob("DepthVS", "vs_5_0");
        require(SUCCEEDED(device_->CreateVertexShader(vs->GetBufferPointer(), vs->GetBufferSize(), nullptr, &vs_)), "GPU previs: VS");
        const D3D11_INPUT_ELEMENT_DESC position{"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0};
        require(SUCCEEDED(device_->CreateInputLayout(&position, 1, vs->GetBufferPointer(), vs->GetBufferSize(), &layout_)), "GPU previs: input layout");
        const auto cs = [&](const char* entry, ComPtr<ID3D11ComputeShader>& out) {
            auto b = Blob(entry, "cs_5_0");
            require(SUCCEEDED(device_->CreateComputeShader(b->GetBufferPointer(), b->GetBufferSize(), nullptr, &out)), "GPU previs: compute shader");
        };
        cs("SourcesCS", sourcesCs_); cs("RowCS", rowCs_); cs("CombineCS", combineCs_); cs("MipCS", mipCs_); cs("TestCS", testCs_);
        D3D11_RASTERIZER_DESC r{};
        r.FillMode = D3D11_FILL_SOLID;
        r.CullMode = D3D11_CULL_BACK;
        r.SlopeScaledDepthBias = -1.f;  // towards far: a steep surface must not look nearer than it is
        r.DepthClipEnable = TRUE;
        r.FrontCounterClockwise = TRUE;
        require(SUCCEEDED(device_->CreateRasterizerState(&r, &rasterCcw_)), "GPU previs: rasterizer");
        r.FrontCounterClockwise = FALSE;
        require(SUCCEEDED(device_->CreateRasterizerState(&r, &rasterCw_)), "GPU previs: rasterizer");
        r.CullMode = D3D11_CULL_NONE;
        require(SUCCEEDED(device_->CreateRasterizerState(&r, &rasterBoth_)), "GPU previs: rasterizer");
        D3D11_DEPTH_STENCIL_DESC ds{};
        ds.DepthEnable = TRUE;
        ds.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
        ds.DepthFunc = D3D11_COMPARISON_GREATER;
        require(SUCCEEDED(device_->CreateDepthStencilState(&ds, &depthState_)), "GPU previs: depth state");
        const auto cb = [&](UINT size, ComPtr<ID3D11Buffer>& out) {
            D3D11_BUFFER_DESC d{};
            d.ByteWidth = (size + 15u) & ~15u;
            d.Usage = D3D11_USAGE_DEFAULT;
            d.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
            require(SUCCEEDED(device_->CreateBuffer(&d, nullptr, &out)), "GPU previs: constant buffer");
        };
        cb(sizeof(FaceConstants), faceCb_); cb(sizeof(ErodeConstants), erodeCb_); cb(sizeof(MipConstants), mipCb_); cb(sizeof(TestConstants), testCb_);
    }
    void MakeCube() {
        width_ = cube_.Width();
        uvMax_ = float(width_) / float(cube_.inner);
        scale_ = float(width_) * 0.5f / uvMax_;
        levels_ = 1;
        while (width_ % (1 << levels_) == 0 && (width_ >> levels_) >= 2 && levels_ < kMaxMipLevels) ++levels_;
        D3D11_TEXTURE2D_DESC d{};
        d.Width = d.Height = UINT(width_);
        d.MipLevels = 1;
        d.ArraySize = 6;
        d.Format = DXGI_FORMAT_R32_TYPELESS;
        d.SampleDesc.Count = 1;
        d.Usage = D3D11_USAGE_DEFAULT;
        d.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
        require(SUCCEEDED(device_->CreateTexture2D(&d, nullptr, &depthTexture_)), "GPU previs: depth cube");
        for (UINT f = 0; f < 6; ++f) {
            D3D11_DEPTH_STENCIL_VIEW_DESC v{};
            v.Format = DXGI_FORMAT_D32_FLOAT;
            v.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2DARRAY;
            v.Texture2DArray.FirstArraySlice = f;
            v.Texture2DArray.ArraySize = 1;
            require(SUCCEEDED(device_->CreateDepthStencilView(depthTexture_.Get(), &v, &faceDsv_[f])), "GPU previs: depth view");
        }
        D3D11_SHADER_RESOURCE_VIEW_DESC s{};
        s.Format = DXGI_FORMAT_R32_FLOAT;
        s.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
        s.Texture2DArray.MipLevels = 1;
        s.Texture2DArray.ArraySize = 6;
        require(SUCCEEDED(device_->CreateShaderResourceView(depthTexture_.Get(), &s, &depthSrv_)), "GPU previs: depth read view");
        d.Format = DXGI_FORMAT_R32_FLOAT;
        d.MipLevels = UINT(levels_);
        d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        require(SUCCEEDED(device_->CreateTexture2D(&d, nullptr, &erodedTexture_)), "GPU previs: eroded image");
        s.Texture2DArray.MipLevels = UINT(levels_);
        require(SUCCEEDED(device_->CreateShaderResourceView(erodedTexture_.Get(), &s, &erodedSrv_)), "GPU previs: eroded view");
        for (int l = 0; l < levels_; ++l) {
            D3D11_UNORDERED_ACCESS_VIEW_DESC u{};
            u.Format = DXGI_FORMAT_R32_FLOAT;
            u.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2DARRAY;
            u.Texture2DArray.MipSlice = UINT(l);
            u.Texture2DArray.ArraySize = 6;
            require(SUCCEEDED(device_->CreateUnorderedAccessView(erodedTexture_.Get(), &u, &erodedMipUav_[l])), "GPU previs: mip view");
            D3D11_SHADER_RESOURCE_VIEW_DESC m = s;
            m.Texture2DArray.MostDetailedMip = UINT(l);
            m.Texture2DArray.MipLevels = 1;
            require(SUCCEEDED(device_->CreateShaderResourceView(erodedTexture_.Get(), &m, &erodedMipSrv_[l])), "GPU previs: mip read view");
        }
        uint32_t offset = 0;
        erode_ = ErodeConstants{};
        erode_.width = uint32_t(width_);
        erode_.classCount = uint32_t(kErosionClasses);
        for (int c = 0; c < kErosionClasses; ++c) {
            const uint32_t cw = uint32_t(width_ >> kErosion[c].level);
            const float radius = float(kErosion[c].radius);
            erode_.classInfo[c][0] = offset;
            erode_.classInfo[c][1] = cw;
            erode_.classInfo[c][2] = uint32_t(kErosion[c].level) | (uint32_t(kErosion[c].texels) << 8);
            std::memcpy(&erode_.classInfo[c][3], &radius, 4);
            offset += 6u * cw * cw;
        }
        erode_.totalTexels = offset;
        // Dispatched in rows: 65,535 groups per dimension is the API's limit, passed from a width of 320 in one row.
        rowGroupsX_ = std::min<uint32_t>((offset + 63) / 64, 1024);
        rowGroupsY_ = ((offset + 63) / 64 + rowGroupsX_ - 1) / rowGroupsX_;
        erode_.rowThreads = rowGroupsX_ * 64;
        classMin_.Make(device_.Get(), offset);
        rowMin_.Make(device_.Get(), offset);
        used_.Make(device_.Get(), 4);
    }
    // Occluder triangles in groups of nearby shapes (Morton order of their box centres), one draw each, single-sided and
    // two-sided apart.
    void Upload(const std::vector<uint32_t>& occluders) {
        const Scene& s = scene_;
        std::vector<std::array<float, 3>> verts(s.verts.size() / 3);
        for (size_t i = 0; i < verts.size(); ++i) verts[i] = {s.verts[3 * i], s.verts[3 * i + 1], s.verts[3 * i + 2]};
        float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
        for (const uint32_t si : occluders)
            for (int k = 0; k < 3; ++k) { lo[k] = std::min(lo[k], s.shapes[si].boxMin[k]); hi[k] = std::max(hi[k], s.shapes[si].boxMax[k]); }
        const auto spread = [](uint32_t v) {
            uint64_t x = v & 0x1FFFFF;
            x = (x | x << 32) & 0x1F00000000FFFFull; x = (x | x << 16) & 0x1F0000FF0000FFull; x = (x | x << 8) & 0x100F00F00F00F00Full;
            x = (x | x << 4) & 0x10C30C30C30C30C3ull; x = (x | x << 2) & 0x1249249249249249ull;
            return x;
        };
        std::vector<std::pair<uint64_t, uint32_t>> order;
        for (const uint32_t si : occluders) {
            const Shape& sh = s.shapes[si];
            uint64_t code = 0;
            for (int k = 0; k < 3; ++k) {
                const float extent = std::max(hi[k] - lo[k], 1.f);
                const uint32_t q = uint32_t(std::clamp((0.5f * (sh.boxMin[k] + sh.boxMax[k]) - lo[k]) / extent, 0.f, 1.f) * 2097151.f);
                code |= spread(q) << k;
            }
            if (sh.flags & SF_DOUBLE_SIDED) code |= 1ull << 63;
            order.emplace_back(code, si);
        }
        std::sort(order.begin(), order.end());
        std::vector<uint32_t> indices;
        Group group;
        const auto close = [&] {
            if (group.indexCount) groups_.push_back(group);
            group = Group{};
            group.firstIndex = static_cast<uint32_t>(indices.size());
            for (int k = 0; k < 3; ++k) { group.lo[k] = 1e30f; group.hi[k] = -1e30f; }
        };
        close();
        for (const auto& [code, si] : order) {
            const Shape& sh = s.shapes[si];
            const bool twoSided = (sh.flags & SF_DOUBLE_SIDED) != 0;
            if (group.indexCount && (group.twoSided != twoSided || group.indexCount / 3 + sh.numTris > kGroupTriangles)) close();
            group.twoSided = twoSided;
            for (int k = 0; k < 3; ++k) { group.lo[k] = std::min(group.lo[k], sh.boxMin[k]); group.hi[k] = std::max(group.hi[k], sh.boxMax[k]); }
            indices.insert(indices.end(), s.tris.begin() + 3 * size_t(sh.firstTri), s.tris.begin() + 3 * size_t(sh.firstTri + sh.numTris));
            group.indexCount += 3 * sh.numTris;
        }
        close();
        const auto plain = [&](const void* data, size_t bytes, UINT bind, ComPtr<ID3D11Buffer>& buffer) {
            D3D11_BUFFER_DESC bd{};
            bd.ByteWidth = static_cast<UINT>(std::max<size_t>(bytes, 16));
            bd.Usage = D3D11_USAGE_IMMUTABLE;
            bd.BindFlags = bind;
            std::vector<uint8_t> padded(bd.ByteWidth, 0);
            if (bytes) std::memcpy(padded.data(), data, bytes);
            D3D11_SUBRESOURCE_DATA init{padded.data(), 0, 0};
            require(SUCCEEDED(device_->CreateBuffer(&bd, &init, &buffer)), "GPU previs: vertex or index buffer");
        };
        plain(verts.data(), verts.size() * sizeof(verts[0]), D3D11_BIND_VERTEX_BUFFER, vertexBuffer_);
        plain(indices.data(), indices.size() * sizeof(uint32_t), D3D11_BIND_INDEX_BUFFER, indexBuffer_);
    }
    void RenderCube(const float* eye) {
        ID3D11Buffer* cb = faceCb_.Get();
        context_->VSSetConstantBuffers(0, 1, &cb);
        context_->VSSetShader(vs_.Get(), nullptr, 0);
        context_->PSSetShader(nullptr, nullptr, 0);
        context_->IASetInputLayout(layout_.Get());
        context_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        const UINT stride = 12, offset = 0;
        ID3D11Buffer* vb = vertexBuffer_.Get();
        context_->IASetVertexBuffers(0, 1, &vb, &stride, &offset);
        context_->IASetIndexBuffer(indexBuffer_.Get(), DXGI_FORMAT_R32_UINT, 0);
        context_->OMSetDepthStencilState(depthState_.Get(), 0);
        D3D11_VIEWPORT viewport{};
        viewport.Width = viewport.Height = float(width_);
        viewport.MaxDepth = 1.f;
        context_->RSSetViewports(1, &viewport);
        for (int f = 0; f < 6; ++f) {
            const CubeFace& a = kCubeFaces[f];
            context_->ClearDepthStencilView(faceDsv_[f].Get(), D3D11_CLEAR_DEPTH, 0.f, 0);
            context_->OMSetRenderTargets(0, nullptr, faceDsv_[f].Get());
            FaceConstants fc{};
            std::memcpy(fc.eye, eye, sizeof fc.eye);
            fc.nearZ = cube_.nearZ;
            fc.uvInverse = 1.f / uvMax_;
            fc.right[a.right] = 1.f;
            fc.up[a.up] = 1.f;
            fc.forward[a.forward] = a.sign;
            context_->UpdateSubresource(faceCb_.Get(), 0, nullptr, &fc, 0, 0);
            // The face's winding for front faces, mirrored when the scene's front side is clockwise.
            ID3D11RasterizerState* single = (a.frontCounterClockwise == scene_.ccwFront) ? rasterCcw_.Get() : rasterCw_.Get();
            ID3D11RasterizerState* bound = nullptr;
            for (const Group& g : groups_) {
                float lo[3], hi[3];
                for (int k = 0; k < 3; ++k) { lo[k] = g.lo[k] - eye[k]; hi[k] = g.hi[k] - eye[k]; }
                const float z1 = a.sign > 0.f ? hi[a.forward] : -lo[a.forward];
                if (z1 < cube_.nearZ) continue;
                const float limit = z1 * uvMax_;
                if (lo[a.right] > limit || hi[a.right] < -limit || lo[a.up] > limit || hi[a.up] < -limit) continue;
                ID3D11RasterizerState* want = g.twoSided ? rasterBoth_.Get() : single;
                if (want != bound) { context_->RSSetState(want); bound = want; }
                context_->DrawIndexed(g.indexCount, g.firstIndex, 0);
                submitted_ += g.indexCount / 3;
                if (submitted_ >= kFlushTriangles) { context_->Flush(); submitted_ = 0; }
            }
        }
        context_->OMSetRenderTargets(0, nullptr, nullptr);
    }
    void UnbindCs() {
        ID3D11ShaderResourceView* noSrv[7] = {};
        ID3D11UnorderedAccessView* noUav[2] = {};
        context_->CSSetShaderResources(0, 7, noSrv);
        context_->CSSetUnorderedAccessViews(0, 2, noUav, nullptr);
    }
    void FinishAndTest(const float* eye, uint32_t outWordOffset) {
        const float pixelsPerUv = float(cube_.inner) * 0.5f;
        erode_.marginPixels = cube_.shrink * pixelsPerUv / cube_.nearZ;  // the stored depth is nearZ / z
        erode_.silhouetteRatio = cube_.silhouetteRatio;
        context_->UpdateSubresource(erodeCb_.Get(), 0, nullptr, &erode_, 0, 0);
        ID3D11Buffer* cbs[4] = {nullptr, erodeCb_.Get(), testCb_.Get(), mipCb_.Get()};
        context_->CSSetConstantBuffers(0, 4, cbs);
        const UINT groups = UINT(width_ + 7) / 8;
        const UINT nothing[4] = {kNothing, kNothing, kNothing, kNothing}, zero[4] = {0, 0, 0, 0};
        context_->ClearUnorderedAccessViewUint(classMin_.uav.Get(), nothing);
        context_->ClearUnorderedAccessViewUint(used_.uav.Get(), zero);
        ID3D11ShaderResourceView* depthView = depthSrv_.Get();
        context_->CSSetShaderResources(0, 1, &depthView);
        ID3D11UnorderedAccessView* sourceViews[2] = {classMin_.uav.Get(), used_.uav.Get()};
        context_->CSSetUnorderedAccessViews(0, 2, sourceViews, nullptr);
        context_->CSSetShader(sourcesCs_.Get(), nullptr, 0);
        context_->Dispatch(groups, groups, 6);
        UnbindCs();
        ID3D11ShaderResourceView* rowInputs[3] = {nullptr, classMin_.srv.Get(), used_.srv.Get()};
        context_->CSSetShaderResources(0, 3, rowInputs);
        ID3D11UnorderedAccessView* rowView = rowMin_.uav.Get();
        context_->CSSetUnorderedAccessViews(0, 1, &rowView, nullptr);
        context_->CSSetShader(rowCs_.Get(), nullptr, 0);
        context_->Dispatch(rowGroupsX_, rowGroupsY_, 1);
        UnbindCs();
        ID3D11ShaderResourceView* combineInputs[3] = {depthSrv_.Get(), rowMin_.srv.Get(), used_.srv.Get()};
        context_->CSSetShaderResources(0, 3, combineInputs);
        context_->CSSetUnorderedAccessViews(0, 1, erodedMipUav_[0].GetAddressOf(), nullptr);
        context_->CSSetShader(combineCs_.Get(), nullptr, 0);
        context_->Dispatch(groups, groups, 6);
        UnbindCs();
        context_->CSSetShader(mipCs_.Get(), nullptr, 0);
        for (int l = 1; l < levels_; ++l) {
            const MipConstants mip{uint32_t(width_ >> l), {0, 0, 0}};
            context_->UpdateSubresource(mipCb_.Get(), 0, nullptr, &mip, 0, 0);
            ID3D11ShaderResourceView* in = erodedMipSrv_[l - 1].Get();
            context_->CSSetShaderResources(3, 1, &in);
            context_->CSSetUnorderedAccessViews(0, 1, erodedMipUav_[l].GetAddressOf(), nullptr);
            const UINT g = UINT((width_ >> l) + 7) / 8;
            context_->Dispatch(g, g, 6);
            UnbindCs();
        }
        TestConstants test{};
        std::memcpy(test.eye, eye, sizeof test.eye);
        test.depthMargin = depthMargin_;
        test.nearZ = cube_.nearZ;
        test.scale = scale_;
        test.halfWidth = float(width_) * 0.5f;
        test.chunkCount = chunkCount_;
        test.outWordOffset = outWordOffset;
        test.width = width_;
        test.levels = levels_;
        context_->UpdateSubresource(testCb_.Get(), 0, nullptr, &test, 0, 0);
        ID3D11ShaderResourceView* views[3] = {erodedSrv_.Get(), boxSrv_.Get(), chunkSrv_.Get()};
        context_->CSSetShaderResources(4, 3, views);
        ID3D11UnorderedAccessView* hidden = hiddenUav_.Get();
        context_->CSSetUnorderedAccessViews(1, 1, &hidden, nullptr);
        context_->CSSetShader(testCs_.Get(), nullptr, 0);
        context_->Dispatch(std::max<uint32_t>(1, (chunkCount_ + 63u) / 64u), 1, 1);
        UnbindCs();
    }

    const Scene& scene_;
    CellCube cube_;
    double duty_ = 1.0;
    float depthMargin_ = 16.f, uvMax_ = 1.f, scale_ = 1.f;
    int width_ = 0, levels_ = 1;
    uint32_t chunkCount_ = 0, wordCount32_ = 1, rowGroupsX_ = 1, rowGroupsY_ = 1;
    uint64_t submitted_ = 0;
    std::vector<Group> groups_;
    ErodeConstants erode_{};
    ComPtr<ID3D11Device> device_;
    ComPtr<ID3D11DeviceContext> context_;
    ComPtr<ID3D11VertexShader> vs_;
    ComPtr<ID3D11InputLayout> layout_;
    ComPtr<ID3D11ComputeShader> sourcesCs_, rowCs_, combineCs_, mipCs_, testCs_;
    ComPtr<ID3D11RasterizerState> rasterCcw_, rasterCw_, rasterBoth_;
    ComPtr<ID3D11DepthStencilState> depthState_;
    ComPtr<ID3D11Buffer> faceCb_, erodeCb_, mipCb_, testCb_, vertexBuffer_, indexBuffer_;
    ComPtr<ID3D11Texture2D> depthTexture_, erodedTexture_;
    ComPtr<ID3D11DepthStencilView> faceDsv_[6];
    ComPtr<ID3D11ShaderResourceView> depthSrv_, erodedSrv_;
    ComPtr<ID3D11UnorderedAccessView> erodedMipUav_[kMaxMipLevels];
    ComPtr<ID3D11ShaderResourceView> erodedMipSrv_[kMaxMipLevels];
    RawBuffer classMin_, rowMin_, used_;
    ComPtr<ID3D11Buffer> boxBuffer_, chunkBuffer_, hiddenBuffer_, hiddenStaging_[2];
    ComPtr<ID3D11ShaderResourceView> boxSrv_, chunkSrv_;
    ComPtr<ID3D11UnorderedAccessView> hiddenUav_;
};
#endif

// Terrain heightfields (request "terrain") for where a camera can stand outdoors and for lifting samples onto the ground.
struct LandField {
    struct Patch { double ox = 0, oy = 0, step = 128; int side = 0; std::vector<double> h; };
    std::vector<Patch> patches;
    bool empty() const { return patches.empty(); }
    void add(const json& land) {
        Patch p;
        p.side = land.at("side");
        p.step = land.at("step");
        p.ox = land.at("origin").at(0);
        p.oy = land.at("origin").at(1);
        for (const auto& v : land.at("heights")) p.h.push_back(v.get<double>());
        require(p.side >= 2 && p.h.size() == size_t(p.side) * p.side && p.step > 0, "Invalid terrain heightfield");
        patches.push_back(std::move(p));
    }
    const Patch* find(double x, double y) const {
        for (const auto& p : patches) {
            const double extent = p.step * (p.side - 1);
            if (x >= p.ox && y >= p.oy && x <= p.ox + extent && y <= p.oy + extent) return &p;
        }
        return nullptr;
    }
    // The height of the surface addTerrain builds (each quad's lower diagonal), NaN where no patch reaches.
    double at(double x, double y) const {
        const Patch* p = find(x, y);
        if (!p) return std::numeric_limits<double>::quiet_NaN();
        const double fx = (x - p->ox) / p->step, fy = (y - p->oy) / p->step;
        const int i = std::clamp(int(std::floor(fx)), 0, p->side - 2), j = std::clamp(int(std::floor(fy)), 0, p->side - 2);
        const double u = std::clamp(fx - i, 0.0, 1.0), v = std::clamp(fy - j, 0.0, 1.0);
        const auto h = [&](int a, int b) { return p->h[size_t(b) * p->side + a]; };
        const double ha = h(i, j), hb = h(i + 1, j), hc = h(i, j + 1), hd = h(i + 1, j + 1);
        if (ha + hd <= hb + hc) return u >= v ? ha + u * (hb - ha) + v * (hd - hb) : ha + v * (hc - ha) + u * (hd - hc);
        return u + v <= 1 ? ha + u * (hb - ha) + v * (hc - ha) : hd + (1 - u) * (hc - hd) + (1 - v) * (hb - hd);
    }
    // The lowest and highest vertex in and around a rectangle; false where no patch reaches it.
    bool range(double x0, double y0, double x1, double y1, double& lo, double& hi) const {
        lo = 1e30; hi = -1e30;
        for (const auto& p : patches) {
            const double extent = p.step * (p.side - 1);
            if (x1 < p.ox || y1 < p.oy || x0 > p.ox + extent || y0 > p.oy + extent) continue;
            const int i0 = std::clamp(int(std::floor((x0 - p.ox) / p.step)), 0, p.side - 1), i1 = std::clamp(int(std::ceil((x1 - p.ox) / p.step)), 0, p.side - 1);
            const int j0 = std::clamp(int(std::floor((y0 - p.oy) / p.step)), 0, p.side - 1), j1 = std::clamp(int(std::ceil((y1 - p.oy) / p.step)), 0, p.side - 1);
            for (int j = j0; j <= j1; ++j)
                for (int i = i0; i <= i1; ++i) {
                    const double v = p.h[size_t(j) * p.side + i];
                    lo = std::min(lo, v);
                    hi = std::max(hi, v);
                }
        }
        return lo <= hi;
    }
};

struct CellsParams {
    double sizeXY = 256, sizeZ = 256;
    double eyeLow = 30, eyeHigh = 260, eyeStanding = 120;  // camera heights above a surface it can stand on
    double standing = 128;          // a standing sample per floor of each square of this size where occluders stand; 0: none
    double minWalkArea = 4096;      // walkable area a view cell needs below it
    double nearDistance = 512;      // chunks this close to a view cell are never hidden from it
    double boxPad = 16, depthMargin = 16;
    int minValidSamples = 4;        // fewer: the view cell hides nothing
    double minValidShare = 0.6;     // nor when it lost more than this share of its lattice samples
    double solidShare = 0.7;        // inside a solid: this share of the rays that do not go down meet a back face first
    int checkPoints = 4, checkTargets = 16;  // the ray check: camera points per view cell, surface points per hidden chunk
    unsigned threads = 4;
    bool hasArea = false;
    double area[4]{};               // x0, y0, x1, y1: an exterior camera cell's square (interiors: the navmesh's extent)
    CellCube cube;
};
struct WalkTri { double x0, y0, x1, y1, z0, z1, area; };
struct CellTarget {
    std::vector<std::array<float, 6>> boxes;  // world boxes of the chunk's geometry, unpadded
    std::vector<uint32_t> shapes;             // its member shapes: the surface the ray check aims at
};
struct CellSlot {
    PrevisTable::Slot slot;
    float lo[3], hi[3];
    std::vector<uint32_t> samples;
};
enum CellSampleKind : uint8_t { kLattice, kOnLand, kOnFloor, kMoved, kEdge };
// For each index in `wanted`, the hidden bits of every target into bits + index * words.
using CellRenderer = std::function<void(const std::vector<std::array<float, 3>>&, const std::vector<uint32_t>&, std::vector<uint64_t>&, uint32_t)>;

struct CellsBake {
    PrevisTable::Grid grid;
    std::vector<CellSlot> slots;
    std::vector<uint64_t> hidden;  // words per slot
    uint32_t words = 1;
    json stats = json::object();
};

std::vector<D3> sphereDirections(int count) {
    std::vector<D3> out;
    const double golden = 3.14159265358979323846 * (3.0 - std::sqrt(5.0));
    for (int i = 0; i < count; ++i) {
        const double z = 1.0 - 2.0 * (i + 0.5) / count, r = std::sqrt(std::max(0.0, 1.0 - z * z)), a = golden * i;
        out.push_back({r * std::cos(a), r * std::sin(a), z});
    }
    return out;
}
// Inside something closed: nearly every ray that does not go down meets the back of a single-sided occluder first. Rays going
// down are left out, since a hollow shell standing on terrain has a floor facing in. A camera cannot stand inside a solid.
bool insideSolid(const Scene& scene, const TriangleGrid& grid, D3 point, const std::vector<D3>& directions, double share) {
    int back = 0, count = 0;
    for (const D3& d : directions) {
        if (d.z < -0.2) continue;
        ++count;
        double t = 0;
        const int tri = grid.nearest(scene, point, d, 8192.0, t);
        if (tri < 0 || (scene.shapes[grid.shapeOf[tri]].flags & SF_DOUBLE_SIDED)) continue;
        const float* p0 = &scene.verts[3 * size_t(scene.tris[3 * size_t(tri)])];
        const float* p1 = &scene.verts[3 * size_t(scene.tris[3 * size_t(tri) + 1])];
        const float* p2 = &scene.verts[3 * size_t(scene.tris[3 * size_t(tri) + 2])];
        D3 nrm = cross(D3{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]}, D3{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]});
        if (!scene.ccwFront) nrm = nrm * -1.0;
        back += dot(nrm, d) > 0;
    }
    return count > 0 && back >= share * count;
}
double boxGap2(const float* lo0, const float* hi0, const float* lo1, const float* hi1) {
    double d2 = 0;
    for (int k = 0; k < 3; ++k) {
        const double gap = lo0[k] > hi1[k] ? lo0[k] - hi1[k] : (lo1[k] > hi0[k] ? lo1[k] - hi0[k] : 0.0);
        d2 += gap * gap;
    }
    return d2;
}

// The ray check: from random camera points of each view cell, does a ray reach a point on the surface of a chunk the view cell
// hides, past every occluder face the game draws? Such a chunk is put back for that view cell. Returns {pairs checked, put back}.
std::pair<uint64_t, uint64_t> checkCellRays(const Scene& scene, const TriangleGrid& grid, const std::vector<CellTarget>& targets, const LandField& land,
                                            const CellsParams& p, const std::vector<CellSlot>& slots, std::vector<uint64_t>& hidden, uint32_t words) {
    if (p.checkPoints <= 0 || p.checkTargets <= 0) return {0, 0};
    // Points on each chunk's surface (area-weighted, the same on every run), with the side they face.
    struct SurfacePoint { D3 p, n; bool twoSided; };
    std::vector<std::vector<SurfacePoint>> points(targets.size());
    parallelFor(targets.size(), p.threads, [&](size_t c) {
        std::vector<std::pair<double, uint32_t>> cumulative;  // running area, triangle
        double total = 0;
        for (const uint32_t si : targets[c].shapes) {
            const Shape& sh = scene.shapes[si];
            for (uint32_t k = 0; k < sh.numTris; ++k) {
                const uint32_t t = sh.firstTri + k;
                const D3 a = d3(&scene.verts[3 * size_t(scene.tris[3 * size_t(t)])]), b = d3(&scene.verts[3 * size_t(scene.tris[3 * size_t(t) + 1])]),
                         cc = d3(&scene.verts[3 * size_t(scene.tris[3 * size_t(t) + 2])]);
                const double area = 0.5 * length(cross(b - a, cc - a));
                if (!(area > 1e-6)) continue;
                total += area;
                cumulative.emplace_back(total, t);
            }
        }
        if (cumulative.empty()) return;
        std::mt19937_64 rng(0x9E3779B97F4A7C15ull ^ (uint64_t(c) * 0xD6E8FEB86659FD93ull));
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        for (int i = 0; i < p.checkTargets; ++i) {
            const double pick = unit(rng) * total;
            const auto it = std::lower_bound(cumulative.begin(), cumulative.end(), pick, [](const auto& e, double v) { return e.first < v; });
            const uint32_t t = (it == cumulative.end() ? cumulative.back() : *it).second;
            const D3 a = d3(&scene.verts[3 * size_t(scene.tris[3 * size_t(t)])]), b = d3(&scene.verts[3 * size_t(scene.tris[3 * size_t(t) + 1])]),
                     cc = d3(&scene.verts[3 * size_t(scene.tris[3 * size_t(t) + 2])]);
            double u = unit(rng), v = unit(rng);
            if (u + v > 1) { u = 1 - u; v = 1 - v; }
            D3 n = normalized(cross(b - a, cc - a));
            if (!scene.ccwFront) n = n * -1.0;
            uint32_t shape = 0;
            for (const uint32_t si : targets[c].shapes)
                if (t >= scene.shapes[si].firstTri && t < scene.shapes[si].firstTri + scene.shapes[si].numTris) shape = si;
            points[c].push_back({a + (b - a) * u + (cc - a) * v, n, (scene.shapes[shape].flags & SF_DOUBLE_SIDED) != 0});
        }
    });
    const auto directions = sphereDirections(32);
    std::atomic<uint64_t> pairs{0}, restored{0};
    parallelFor(slots.size(), p.threads, [&](size_t s) {
        const CellSlot& slot = slots[s];
        uint64_t* set = hidden.data() + s * words;
        bool any = false;
        for (uint32_t w = 0; w < words; ++w) any = any || set[w];
        if (!any) return;
        std::mt19937_64 rng(0xBF58476D1CE4E5B9ull ^ (uint64_t(s) * 0x94D049BB133111EBull));
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        std::vector<D3> cameras;
        for (int tries = 0; tries < p.checkPoints * 8 && int(cameras.size()) < p.checkPoints; ++tries) {
            const D3 q{slot.lo[0] + unit(rng) * (slot.hi[0] - slot.lo[0]), slot.lo[1] + unit(rng) * (slot.hi[1] - slot.lo[1]),
                       slot.lo[2] + unit(rng) * (slot.hi[2] - slot.lo[2])};
            const double ground = land.empty() ? std::numeric_limits<double>::quiet_NaN() : land.at(q.x, q.y);
            if (std::isfinite(ground) && q.z < ground + p.eyeLow) continue;
            if (insideSolid(scene, grid, q, directions, p.solidShare)) continue;
            cameras.push_back(q);
        }
        if (cameras.empty()) return;
        for (uint32_t w = 0; w < words; ++w)
            for (uint64_t left = set[w]; left; left &= left - 1) {
                const uint32_t c = w * 64u + uint32_t(std::countr_zero(left));
                if (c >= targets.size()) continue;
                ++pairs;
                bool reached = false;
                for (const D3& q : cameras) {
                    for (const auto& sp : points[c]) {
                        if (!sp.twoSided && dot(sp.n, q - sp.p) <= 0) continue;  // its back: not drawn
                        if (!grid.blocked(scene, q, sp.p, 2.0)) { reached = true; break; }
                    }
                    if (reached) break;
                }
                if (reached) {
                    set[w] &= ~(uint64_t{1} << (c & 63));
                    ++restored;
                }
            }
    });
    return {pairs.load(), restored.load()};
}

CellsBake bakeCells(const Scene& scene, const std::vector<CellTarget>& targets, const std::vector<WalkTri>& walk, const LandField& land,
                    const std::vector<std::array<double, 4>>& shadowLights, const CellsParams& p, const CellRenderer& render) {
    const auto started = Clock::now();
    CellsBake out;
    const uint32_t chunkCount = static_cast<uint32_t>(targets.size());
    require(chunkCount >= 1 && chunkCount <= PrevisTable::kMaxBits, "previs: chunk count out of range");
    out.words = PrevisTable::WordsFor(chunkCount);
    const uint32_t words = out.words;
    // The ray grid over every occluder, walkable surface and target.
    double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30};
    const auto extend = [&](double x, double y, double z) {
        lo[0] = std::min(lo[0], x); lo[1] = std::min(lo[1], y); lo[2] = std::min(lo[2], z);
        hi[0] = std::max(hi[0], x); hi[1] = std::max(hi[1], y); hi[2] = std::max(hi[2], z);
    };
    for (const auto& sh : scene.shapes)
        if (sh.flags & SF_OCCLUDER) { extend(sh.boxMin[0], sh.boxMin[1], sh.boxMin[2]); extend(sh.boxMax[0], sh.boxMax[1], sh.boxMax[2]); }
    for (const auto& w : walk) { extend(w.x0, w.y0, w.z0); extend(w.x1, w.y1, w.z1 + p.eyeHigh); }
    for (const auto& t : targets) for (const auto& b : t.boxes) { extend(b[0], b[1], b[2]); extend(b[3], b[4], b[5]); }
    if (lo[0] > hi[0]) { lo[0] = lo[1] = lo[2] = 0; hi[0] = hi[1] = hi[2] = 1; }
    for (int k = 0; k < 3; ++k) { lo[k] -= 64; hi[k] += 64 + (k == 2 ? p.eyeHigh : 0); }
    TriangleGrid grid;
    grid.build(scene, lo, hi, 256.0);
    const double gridSeconds = secondsSince(started);

    // View cell grid: an exterior camera cell's square, or the navmesh's footprint.
    const double sizeXY = p.sizeXY;
    double originX = 0, originY = 0;
    uint32_t columnsX = 0, columnsY = 0;
    if (p.hasArea) {
        originX = p.area[0];
        originY = p.area[1];
        columnsX = std::max(1u, uint32_t(std::ceil((p.area[2] - p.area[0]) / sizeXY - 1e-9)));
        columnsY = std::max(1u, uint32_t(std::ceil((p.area[3] - p.area[1]) / sizeXY - 1e-9)));
    } else if (!walk.empty()) {
        double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
        for (const auto& w : walk) { x0 = std::min(x0, w.x0); y0 = std::min(y0, w.y0); x1 = std::max(x1, w.x1); y1 = std::max(y1, w.y1); }
        originX = std::floor(x0 / sizeXY) * sizeXY;
        originY = std::floor(y0 / sizeXY) * sizeXY;
        columnsX = std::max(1u, uint32_t(std::ceil((x1 - originX) / sizeXY)));
        columnsY = std::max(1u, uint32_t(std::ceil((y1 - originY) / sizeXY)));
    } else {
        columnsX = columnsY = 1;
    }
    require(columnsX <= PrevisTable::kMaxColumns && columnsY <= PrevisTable::kMaxColumns, "previs: area too large for its view cells");
    out.grid = {originX, originY, sizeXY, p.sizeZ, columnsX, columnsY};
    const size_t columnCount = size_t(columnsX) * columnsY;

    // Where a camera can be: an eye height above terrain, and above walkable surfaces with enough area to stand on.
    struct Occupied {
        double area = 0, zLow = 1e30, zHigh = -1e30;
        void add(double a, double low, double high) { area += a; zLow = std::min(zLow, low); zHigh = std::max(zHigh, high); }
    };
    std::vector<std::map<int32_t, Occupied>> occupied(columnCount);
    const auto layerOf = [&](double z) { return static_cast<int32_t>(std::floor(z / p.sizeZ)); };
    const auto addBand = [&](std::map<int32_t, Occupied>& column, double area, double low, double high) {
        for (int32_t iz = layerOf(low); iz <= layerOf(high); ++iz) {
            const double layerLow = double(iz) * p.sizeZ;
            column[iz].add(area, std::max(low, layerLow), std::min(high, layerLow + p.sizeZ));
        }
    };
    if (!land.empty() && p.hasArea)
        for (uint32_t y = 0; y < columnsY; ++y)
            for (uint32_t x = 0; x < columnsX; ++x) {
                const double x0 = originX + x * sizeXY, y0 = originY + y * sizeXY;
                double landLo = 0, landHi = 0;
                if (land.range(x0, y0, x0 + sizeXY, y0 + sizeXY, landLo, landHi))
                    addBand(occupied[size_t(y) * columnsX + x], 1e30, landLo + p.eyeLow, landHi + p.eyeHigh);
            }
    for (const auto& w : walk) {
        const int64_t cx0 = int64_t(std::floor((w.x0 - originX) / sizeXY)), cx1 = int64_t(std::floor((w.x1 - originX) / sizeXY));
        const int64_t cy0 = int64_t(std::floor((w.y0 - originY) / sizeXY)), cy1 = int64_t(std::floor((w.y1 - originY) / sizeXY));
        const double boxArea = std::max((w.x1 - w.x0) * (w.y1 - w.y0), 1.0);
        for (int64_t cy = std::max<int64_t>(cy0, 0); cy <= cy1 && cy < int64_t(columnsY); ++cy)
            for (int64_t cx = std::max<int64_t>(cx0, 0); cx <= cx1 && cx < int64_t(columnsX); ++cx) {
                const double ax0 = originX + cx * sizeXY, ay0 = originY + cy * sizeXY;
                const double ox = std::min(w.x1, ax0 + sizeXY) - std::max(w.x0, ax0), oy = std::min(w.y1, ay0 + sizeXY) - std::max(w.y0, ay0);
                const double share = w.area * std::clamp(ox * oy / boxArea, 0.0, 1.0);
                addBand(occupied[size_t(cy) * columnsX + size_t(cx)], share, w.z0 + p.eyeLow, w.z1 + p.eyeHigh);
            }
    }

    // Slots and the sample lattice they share: corners at the bottom and top of the slot's heights, the centre at both and
    // halfway. Heights snap outwards to steps of 64, so neighbouring slots on level ground share samples.
    std::unordered_map<uint64_t, uint32_t> sampleIndex;
    std::vector<std::array<float, 3>> samples;
    std::vector<uint8_t> kinds;
    const double stepXY = sizeXY / 2;
    constexpr double kHeightStep = 64;
    const auto sampleAt = [&](int64_t qx, int64_t qy, double z) {
        const int64_t qz = int64_t(std::floor(z / 8.0));
        const uint64_t key = (uint64_t(qx + (1ll << 20)) << 42) ^ (uint64_t(qy + (1ll << 20)) << 21) ^ uint64_t(qz + (1ll << 20));
        const auto [it, added] = sampleIndex.try_emplace(key, static_cast<uint32_t>(samples.size()));
        if (added) {
            samples.push_back({float(originX + qx * stepXY), float(originY + qy * stepXY), float(z)});
            kinds.push_back(kLattice);
        }
        return it->second;
    };
    std::vector<CellSlot>& slots = out.slots;
    for (uint32_t y = 0; y < columnsY; ++y)
        for (uint32_t x = 0; x < columnsX; ++x) {
            const size_t column = size_t(y) * columnsX + x;
            for (const auto& [iz, band] : occupied[column]) {
                if (band.area < p.minWalkArea) continue;
                CellSlot slot;
                slot.lo[0] = float(originX + x * sizeXY);
                slot.lo[1] = float(originY + y * sizeXY);
                slot.lo[2] = float(std::floor(band.zLow / kHeightStep) * kHeightStep);
                slot.hi[0] = float(slot.lo[0] + sizeXY);
                slot.hi[1] = float(slot.lo[1] + sizeXY);
                slot.hi[2] = float(std::ceil(band.zHigh / kHeightStep) * kHeightStep);
                // The slot answers only inside its own layer, where the runtime looks it up.
                slot.slot = {static_cast<uint32_t>(column), iz, std::max(slot.lo[2], float(iz * p.sizeZ)), std::min(slot.hi[2], float((iz + 1) * p.sizeZ))};
                const double zMid = (slot.lo[2] + slot.hi[2]) * 0.5;
                for (int j = 0; j <= 1; ++j)
                    for (int i = 0; i <= 1; ++i)
                        for (const double z : {double(slot.lo[2]), double(slot.hi[2])}) slot.samples.push_back(sampleAt(int64_t(x) * 2 + i * 2, int64_t(y) * 2 + j * 2, z));
                for (const double z : {double(slot.lo[2]), zMid, double(slot.hi[2])}) slot.samples.push_back(sampleAt(int64_t(x) * 2 + 1, int64_t(y) * 2 + 1, z));
                slots.push_back(std::move(slot));
            }
        }
    const size_t latticeSamples = samples.size();
    uint64_t standingSamples = 0;
    // Standing samples where occluder geometry stands, one per floor level in each small square, on terrain and on walkable
    // surfaces: from inside a hall or alley none of the corners sees into, the chunks there are in plain sight.
    if (p.standing > 0 && !slots.empty()) {
        const double g = p.standing;
        const uint32_t fineX = uint32_t(std::ceil(columnsX * sizeXY / g)), fineY = uint32_t(std::ceil(columnsY * sizeXY / g));
        std::vector<uint8_t> busy(size_t(fineX) * fineY, 0);
        const auto clampIndex = [](double v, uint32_t n) { return std::clamp(int64_t(std::floor(v)), int64_t{0}, int64_t(n) - 1); };
        for (const auto& sh : scene.shapes) {
            if (!(sh.flags & SF_OCCLUDER) || sh.type == "LAND" || sh.boxMax[0] < originX || sh.boxMax[1] < originY) continue;
            const int64_t x0 = clampIndex((sh.boxMin[0] - originX) / g, fineX), x1 = clampIndex((sh.boxMax[0] - originX) / g, fineX);
            const int64_t y0 = clampIndex((sh.boxMin[1] - originY) / g, fineY), y1 = clampIndex((sh.boxMax[1] - originY) / g, fineY);
            if (sh.boxMin[0] > originX + columnsX * sizeXY || sh.boxMin[1] > originY + columnsY * sizeXY) continue;
            for (int64_t yy = y0; yy <= y1; ++yy)
                for (int64_t xx = x0; xx <= x1; ++xx) busy[size_t(yy) * fineX + size_t(xx)] = 1;
        }
        struct FloorSum { double area = 0, x = 0, y = 0; };  // x, y: summed by area, where the floor lies in the square
        std::map<std::tuple<uint32_t, uint32_t, int32_t>, FloorSum> floors;
        constexpr double kFloorStep = 64;
        for (const auto& w : walk) {
            const int64_t x0 = clampIndex((w.x0 - originX) / g, fineX), x1 = clampIndex((w.x1 - originX) / g, fineX);
            const int64_t y0 = clampIndex((w.y0 - originY) / g, fineY), y1 = clampIndex((w.y1 - originY) / g, fineY);
            const double boxArea = std::max((w.x1 - w.x0) * (w.y1 - w.y0), 1.0);
            for (int64_t yy = y0; yy <= y1; ++yy)
                for (int64_t xx = x0; xx <= x1; ++xx) {
                    const double ax0 = originX + xx * g, ay0 = originY + yy * g;
                    const double ox = std::min(w.x1, ax0 + g) - std::max(w.x0, ax0), oy = std::min(w.y1, ay0 + g) - std::max(w.y0, ay0);
                    const double share = w.area * std::clamp(ox * oy / boxArea, 0.0, 1.0);
                    if (share <= 0) continue;
                    FloorSum& sum = floors[{uint32_t(xx), uint32_t(yy), int32_t(std::floor((w.z0 + w.z1) * 0.5 / kFloorStep))}];
                    sum.area += share;
                    sum.x += share * 0.5 * (std::max(w.x0, ax0) + std::min(w.x1, ax0 + g));
                    sum.y += share * 0.5 * (std::max(w.y0, ay0) + std::min(w.y1, ay0 + g));
                }
        }
        std::vector<std::vector<uint32_t>> slotsOfColumn(columnCount);
        for (uint32_t si = 0; si < slots.size(); ++si) slotsOfColumn[slots[si].slot.column].push_back(si);
        const double areaNeeded = std::min(g * g * 0.125, 2048.0);
        const auto standAt = [&](double px, double py, double floorZ, CellSampleKind kind) {
            const size_t cx = std::min<size_t>(size_t(std::max(0.0, (px - originX) / sizeXY)), columnsX - 1);
            const size_t cy = std::min<size_t>(size_t(std::max(0.0, (py - originY) / sizeXY)), columnsY - 1);
            const double low = floorZ + p.eyeLow, high = floorZ + p.eyeHigh;
            for (const uint32_t si : slotsOfColumn[cy * columnsX + cx]) {
                CellSlot& slot = slots[si];
                if (high < slot.lo[2] || low > slot.hi[2]) continue;
                const double z = std::clamp(floorZ + p.eyeStanding, std::max(low, double(slot.lo[2])), std::min(high, double(slot.hi[2])));
                slot.samples.push_back(static_cast<uint32_t>(samples.size()));
                samples.push_back({float(px), float(py), float(z)});
                kinds.push_back(kind);
                ++standingSamples;
            }
        };
        if (!land.empty() && p.hasArea)
            for (uint32_t yy = 0; yy < fineY; ++yy)
                for (uint32_t xx = 0; xx < fineX; ++xx) {
                    if (!busy[size_t(yy) * fineX + xx]) continue;
                    const double px = originX + (xx + 0.5) * g, py = originY + (yy + 0.5) * g, ground = land.at(px, py);
                    if (std::isfinite(ground)) standAt(px, py, ground, kOnLand);
                }
        for (const auto& [key, sum] : floors) {
            const auto [xx, yy, q] = key;
            if (sum.area < areaNeeded || !busy[size_t(yy) * fineX + xx]) continue;
            // On the floor itself: the centre of its area inside the square, which a wall through the square's middle keeps.
            const double px = std::clamp(sum.x / sum.area, originX + xx * g + 0.5, originX + (xx + 1.0) * g - 0.5);
            const double py = std::clamp(sum.y / sum.area, originY + yy * g + 0.5, originY + (yy + 1.0) * g - 0.5);
            standAt(px, py, (q + 0.5) * kFloorStep, kOnFloor);
        }
    }

    // Every sample must stand for a place a camera can be. Under terrain it moves up onto it (a floor sample stays: the floor
    // proves the place); inside a solid it is lost, and a lost lattice sample moves towards the slot's centre, and a lost
    // corner also along its two cell edges, to the first free spot.
    const auto directions = sphereDirections(32);
    std::vector<uint32_t> alias(samples.size());
    std::iota(alias.begin(), alias.end(), 0u);
    uint64_t lifted = 0, moved = 0, edges = 0;
    if (!land.empty()) {
        std::unordered_map<uint64_t, uint32_t> liftedAt;
        for (size_t i = 0; i < samples.size(); ++i) {
            const double ground = land.at(samples[i][0], samples[i][1]);
            if (!std::isfinite(ground) || samples[i][2] >= ground + p.eyeLow || kinds[i] == kOnFloor) continue;
            samples[i][2] = float(ground + p.eyeLow);
            ++lifted;
            const uint64_t key = (uint64_t(std::bit_cast<uint32_t>(samples[i][0])) << 32) | std::bit_cast<uint32_t>(samples[i][1]);
            alias[i] = liftedAt.try_emplace(key, static_cast<uint32_t>(i)).first->second;
        }
    }
    std::vector<uint8_t> inSolid(samples.size(), 0);
    parallelFor(samples.size(), p.threads, [&](size_t i) {
        if (alias[i] == i && insideSolid(scene, grid, d3(samples[i].data()), directions, p.solidShare)) inSolid[i] = 1;
    });
    const auto freeAt = [&](double x, double y, double z) {
        std::array<float, 3> at{float(x), float(y), float(z)};
        const double ground = land.empty() ? std::numeric_limits<double>::quiet_NaN() : land.at(x, y);
        if (std::isfinite(ground)) at[2] = float(std::max(z, ground + p.eyeLow));
        return std::make_pair(at, !insideSolid(scene, grid, d3(at.data()), directions, p.solidShare));
    };
    for (CellSlot& slot : slots) {
        const double centreX = (slot.lo[0] + slot.hi[0]) * 0.5, centreY = (slot.lo[1] + slot.hi[1]) * 0.5;
        std::vector<uint32_t> alongEdges;
        for (uint32_t& si : slot.samples) {
            const uint32_t c = alias[si];
            if (!inSolid[c] || c >= latticeSamples) continue;
            const std::array<float, 3> at = samples[c];
            const bool isCentre = std::abs(at[0] - centreX) < 0.01 && std::abs(at[1] - centreY) < 0.01;
            const double quarter = sizeXY * 0.25;
            std::vector<std::array<double, 2>> tries;
            if (isCentre) tries = {{centreX - quarter, centreY - quarter}, {centreX + quarter, centreY - quarter}, {centreX - quarter, centreY + quarter}, {centreX + quarter, centreY + quarter}};
            else for (const double f : {0.25, 0.5, 0.75, 1.0}) tries.push_back({at[0] + (centreX - at[0]) * f, at[1] + (centreY - at[1]) * f});
            for (const auto& spot : tries) {
                const auto [movedAt, free] = freeAt(spot[0], spot[1], at[2]);
                if (!free) continue;
                si = static_cast<uint32_t>(samples.size());
                samples.push_back(movedAt);
                kinds.push_back(kMoved);
                alias.push_back(si);
                inSolid.push_back(0);
                ++moved;
                break;
            }
            // Moving a corner towards the centre can leave the cell's faces unseen (every corner of a cell between two blocks
            // ends in the same alley), so it also looks along its two cell edges.
            const bool atLowX = std::abs(at[0] - slot.lo[0]) < 0.01, atHighX = std::abs(at[0] - slot.hi[0]) < 0.01;
            const bool atLowY = std::abs(at[1] - slot.lo[1]) < 0.01, atHighY = std::abs(at[1] - slot.hi[1]) < 0.01;
            if (!(atLowX || atHighX) || !(atLowY || atHighY)) continue;
            for (int axis = 0; axis < 2; ++axis) {
                const double other = axis == 0 ? (atLowX ? slot.hi[0] : slot.lo[0]) : (atLowY ? slot.hi[1] : slot.lo[1]);
                for (const double share : {0.25, 0.5, 0.75}) {
                    double spot[2] = {at[0], at[1]};
                    spot[axis] = at[size_t(axis)] + (other - at[size_t(axis)]) * share;
                    const auto [edgeAt, free] = freeAt(spot[0], spot[1], at[2]);
                    if (!free) continue;
                    const uint32_t added = static_cast<uint32_t>(samples.size());
                    samples.push_back(edgeAt);
                    kinds.push_back(kEdge);
                    alias.push_back(added);
                    inSolid.push_back(0);
                    alongEdges.push_back(added);
                    ++edges;
                    break;
                }
            }
        }
        slot.samples.insert(slot.samples.end(), alongEdges.begin(), alongEdges.end());
    }
    const double planSeconds = secondsSince(started) - gridSeconds;

    // One depth cube per distinct valid sample.
    std::vector<uint64_t> sampleBits(samples.size() * words, 0);
    std::vector<uint32_t> wanted;
    for (uint32_t i = 0; i < samples.size(); ++i)
        if (alias[i] == i && !inSolid[i]) wanted.push_back(i);
    const auto renderBegin = Clock::now();
    if (!wanted.empty()) render(samples, wanted, sampleBits, words);
    const double renderSeconds = secondsSince(renderBegin);
    uint64_t solid = 0;
    for (size_t i = 0; i < samples.size(); ++i) solid += alias[i] == i && inSolid[i];

    // A view cell: what all of its valid samples hide, without what is near it.
    out.hidden.assign(slots.size() * words, 0);
    const double near2 = p.nearDistance * p.nearDistance;
    uint64_t noSamples = 0, hiddenTotal = 0;
    for (size_t s = 0; s < slots.size(); ++s) {
        const CellSlot& slot = slots[s];
        uint64_t* set = out.hidden.data() + s * words;
        std::fill(set, set + words, ~uint64_t{0});
        int valid = 0;
        std::vector<uint32_t> distinct;
        size_t latticeTotal = 0, latticeValid = 0;
        for (const uint32_t si : slot.samples) {
            const uint32_t c = alias[si];
            if (kinds[si] == kLattice) { ++latticeTotal; latticeValid += !inSolid[c]; }
            else if (kinds[si] == kMoved) { ++latticeTotal; ++latticeValid; }  // a corner moved out of a solid still stands for it
            if (inSolid[c] || std::find(distinct.begin(), distinct.end(), c) != distinct.end()) continue;
            distinct.push_back(c);
            ++valid;
            const uint64_t* bits = sampleBits.data() + size_t(c) * words;
            for (uint32_t w = 0; w < words; ++w) set[w] &= bits[w];
        }
        if (valid < p.minValidSamples || double(latticeValid) < p.minValidShare * double(latticeTotal)) {
            std::fill(set, set + words, uint64_t{0});
            ++noSamples;
        }
        if (chunkCount & 63u) set[words - 1] &= (uint64_t{1} << (chunkCount & 63u)) - 1;
        for (uint32_t c = 0; c < chunkCount; ++c) {
            if (!((set[c >> 6] >> (c & 63)) & 1)) continue;
            bool isNear = targets[c].boxes.empty();
            for (const auto& b : targets[c].boxes) isNear = isNear || boxGap2(slot.lo, slot.hi, b.data(), b.data() + 3) < near2;
            if (isNear) set[c >> 6] &= ~(uint64_t{1} << (c & 63));
        }
    }
    // Shadow lights (optional, for a runtime that hides chunks from every pass): a hidden chunk casts no shadow, so a light that
    // reaches the view cell or a chunk it shows keeps every chunk with geometry inside its sphere.
    if (!shadowLights.empty()) {
        // Per light: the chunks with geometry inside its sphere, and whether it reaches other geometry (not a chunk, so its
        // visibility is unknown here and it counts as seen).
        std::vector<std::vector<uint32_t>> lit(shadowLights.size());
        std::vector<uint8_t> member(scene.shapes.size(), 0), reachesOther(shadowLights.size(), 0);
        for (const auto& t : targets) for (const uint32_t si : t.shapes) member[si] = 1;
        for (size_t l = 0; l < shadowLights.size(); ++l) {
            const float centre[3] = {float(shadowLights[l][0]), float(shadowLights[l][1]), float(shadowLights[l][2])};
            const double r2 = shadowLights[l][3] * shadowLights[l][3];
            for (uint32_t c = 0; c < chunkCount; ++c)
                for (const auto& b : targets[c].boxes)
                    if (boxGap2(centre, centre, b.data(), b.data() + 3) <= r2) { lit[l].push_back(c); break; }
            for (size_t si = 0; si < scene.shapes.size() && !reachesOther[l]; ++si)
                reachesOther[l] = !member[si] && boxGap2(centre, centre, scene.shapes[si].boxMin, scene.shapes[si].boxMax) <= r2;
        }
        for (size_t s = 0; s < slots.size(); ++s) {
            uint64_t* set = out.hidden.data() + s * words;
            for (size_t l = 0; l < shadowLights.size(); ++l) {
                const float centre[3] = {float(shadowLights[l][0]), float(shadowLights[l][1]), float(shadowLights[l][2])};
                bool reaches = reachesOther[l] || boxGap2(centre, centre, slots[s].lo, slots[s].hi) <= shadowLights[l][3] * shadowLights[l][3];
                for (const uint32_t c : lit[l]) reaches = reaches || !((set[c >> 6] >> (c & 63)) & 1);
                if (reaches)
                    for (const uint32_t c : lit[l]) set[c >> 6] &= ~(uint64_t{1} << (c & 63));
            }
        }
    }
    uint64_t hiddenBefore = 0;
    for (const uint64_t w : out.hidden) hiddenBefore += uint64_t(std::popcount(w));
    const auto checkBegin = Clock::now();
    const auto [pairs, restored] = checkCellRays(scene, grid, targets, land, p, slots, out.hidden, words);
    const double checkSeconds = secondsSince(checkBegin);
    for (const uint64_t w : out.hidden) hiddenTotal += uint64_t(std::popcount(w));
    uint64_t rendered = wanted.size();
    out.stats = {{"view_cells", slots.size()}, {"columns", {columnsX, columnsY}}, {"samples", samples.size()},
                 {"lattice_samples", latticeSamples}, {"standing_samples", standingSamples}, {"samples_lifted", lifted},
                 {"samples_in_solid", solid}, {"samples_moved", moved}, {"samples_edge", edges}, {"samples_rendered", rendered},
                 {"view_cells_without_samples", noSamples}, {"chunks", chunkCount},
                 {"mean_hidden_chunks", slots.empty() ? 0.0 : double(hiddenTotal) / double(slots.size())},
                 {"hidden_before_check", hiddenBefore}, {"check_pairs", pairs}, {"check_restored", restored},
                 {"seconds_grid", gridSeconds}, {"seconds_plan", planSeconds}, {"seconds_render", renderSeconds}, {"seconds_check", checkSeconds}};
    return out;
}

// The CPU renderer for bakeCells: one cube per sample on each thread.
CellRenderer cpuCellRenderer(const Scene& scene, const std::vector<uint32_t>& occluders, const std::vector<CellTarget>& targets, const CellsParams& p) {
    return [&scene, &occluders, &targets, p](const std::vector<std::array<float, 3>>& samples, const std::vector<uint32_t>& wanted,
                                             std::vector<uint64_t>& bits, uint32_t words) {
        const unsigned workers = std::max(1u, p.threads);
        const auto pad = float(p.boxPad);
        std::atomic<size_t> next{0};
        parallelFor(workers, workers, [&](size_t) {
            DepthCube cube(p.cube);
            for (size_t i; (i = next++) < wanted.size();) {
                const uint32_t si = wanted[i];
                cube.Render(scene, occluders, samples[si].data());
                cube.Finish();
                uint64_t* out = bits.data() + size_t(si) * words;
                for (size_t c = 0; c < targets.size(); ++c) {
                    bool hidden = !targets[c].boxes.empty();
                    for (const auto& b : targets[c].boxes) {
                        if (!hidden) break;
                        const float lo[3] = {b[0] - pad, b[1] - pad, b[2] - pad}, hi[3] = {b[3] + pad, b[4] + pad, b[5] + pad};
                        hidden = cube.BoxHidden(lo, hi, float(p.depthMargin));
                    }
                    if (hidden) out[c >> 6] |= uint64_t{1} << (c & 63);
                }
            }
        });
    };
}

// Portal graph settings (request "portals" for the prototype, "pvs" {"method": "portals", "portals": {...}} for a bake).
struct PortalSettings {
    double voxel = 16, margin = 2048, porousHoles = 0.15, mergeOpen = 0.5, mergeExtent = 1024;
    int brick = 16, minCell = 27, interiorOpen = 4;
    bool mask = true, frontCells = true;
    static PortalSettings from(const json& j) {
        PortalSettings o;
        o.voxel = j.value("voxel", o.voxel); o.brick = j.value("brick", o.brick); o.margin = j.value("margin", o.margin);
        o.minCell = j.value("min_cell", o.minCell); o.porousHoles = j.value("porous_holes", o.porousHoles);
        o.mergeOpen = j.value("merge_open", o.mergeOpen); o.mergeExtent = j.value("merge_extent", o.mergeExtent);
        o.interiorOpen = j.value("interior_open", o.interiorOpen); o.mask = j.value("mask", o.mask);
        o.frontCells = j.value("front_cells", o.frontCells);
        require(o.voxel > 0 && o.brick >= 2 && o.brick <= 32, "Invalid portal graph settings");
        return o;
    }
};

// A shape (or a box, shape -1) tested by the portal graph: its box widened by one voxel and the cells it can be seen from.
struct PortalPart { double lo[3], hi[3]; std::vector<int> cells; bool always = false; int shape = -1; };

// "front_cells": a shape counts only for the cells it faces. A visible triangle is seen along a sightline whose last open
// voxel lies within one voxel of it, on its front side (either side when the shape is two-sided). So the cells of the
// open voxels in each triangle's box widened by one voxel, on its front side. (Prototype iteration 10: two thirds of the
// chunks the portals saw and the renderer did not were reached through the void around the dungeon, where the rooms show
// their backs.)
void collectFacedCells(const Scene& scene, const PortalGraph& graph, const Shape& sh, std::vector<int>& cells) {
    const bool both = (sh.flags & SF_DOUBLE_SIDED) != 0;
    const double hv = graph.voxel * 0.5;
    const int nv[3] = {graph.nx, graph.ny, graph.nz};
    for (uint32_t t = sh.firstTri; t < sh.firstTri + sh.numTris; ++t) {
        D3 v[3];
        double mn[3] = {1e30, 1e30, 1e30}, mx[3] = {-1e30, -1e30, -1e30};
        for (int c = 0; c < 3; ++c) {
            const float* q = &scene.verts[3 * size_t(scene.tris[3 * size_t(t) + c])];
            v[c] = {q[0], q[1], q[2]};
            for (int k = 0; k < 3; ++k) { mn[k] = std::min(mn[k], double(q[k])); mx[k] = std::max(mx[k], double(q[k])); }
        }
        D3 n = cross(v[1] - v[0], v[2] - v[0]);
        if (!scene.ccwFront) n = n * -1.0;
        if (length(n) < 1e-12) continue;
        const double reach = hv * (std::abs(n.x) + std::abs(n.y) + std::abs(n.z));
        int a[3], b[3];
        for (int k = 0; k < 3; ++k) {
            a[k] = std::max(0, int(std::floor((mn[k] - graph.origin[k]) / graph.voxel)) - 1);
            b[k] = std::min(nv[k] - 1, int(std::floor((mx[k] - graph.origin[k]) / graph.voxel)) + 1);
        }
        for (int z = a[2]; z <= b[2]; ++z)
            for (int y = a[1]; y <= b[1]; ++y)
                for (int x = a[0]; x <= b[0]; ++x) {
                    const int c = graph.cellAt(x, y, z);
                    if (c < 0) continue;
                    if (!both) {
                        const D3 centre{graph.origin[0] + (x + 0.5) * graph.voxel, graph.origin[1] + (y + 0.5) * graph.voxel,
                                        graph.origin[2] + (z + 0.5) * graph.voxel};
                        if (dot(n, centre - v[0]) + reach <= 0) continue;  // wholly behind the triangle
                    }
                    cells.push_back(c);
                }
    }
}

// Fills a part whose lo/hi hold its box: widens it, flags it when it reaches outside the grid (the graph cannot speak
// for it: always visible), and lists its cells (faced cells of its shape, or every cell of the bricks the box touches),
// interior cells only when it has any.
void makePortalPart(const Scene& scene, const PortalGraph& graph, PortalPart& o, bool frontCells) {
    for (int a = 0; a < 3; ++a) { o.lo[a] -= graph.voxel; o.hi[a] += graph.voxel; }
    const int nv[3] = {graph.nx, graph.ny, graph.nz};
    for (int a = 0; a < 3; ++a)
        o.always |= o.lo[a] < graph.origin[a] || o.hi[a] > graph.origin[a] + nv[a] * graph.voxel;
    if (frontCells && o.shape >= 0) {
        collectFacedCells(scene, graph, scene.shapes[o.shape], o.cells);
    } else {
        int b0[3], b1[3];
        const int nb[3] = {graph.bx, graph.by, graph.bz};
        for (int a = 0; a < 3; ++a) {
            b0[a] = std::clamp(int(std::floor((o.lo[a] - graph.origin[a]) / (graph.voxel * graph.brick))), 0, nb[a] - 1);
            b1[a] = std::clamp(int(std::floor((o.hi[a] - graph.origin[a]) / (graph.voxel * graph.brick))), 0, nb[a] - 1);
        }
        for (int z = b0[2]; z <= b1[2]; ++z)
            for (int y = b0[1]; y <= b1[1]; ++y)
                for (int x = b0[0]; x <= b1[0]; ++x) {
                    const int b = (z * graph.by + y) * graph.bx + x;
                    for (int c = 0; c < graph.brickCellCount[b]; ++c) o.cells.push_back(graph.merged(graph.brickFirstCell[b] + c));
                }
    }
    std::sort(o.cells.begin(), o.cells.end());
    o.cells.erase(std::unique(o.cells.begin(), o.cells.end()), o.cells.end());
    std::vector<int> inside;
    for (const int c : o.cells) if (graph.interior[c]) inside.push_back(c);
    if (!inside.empty()) o.cells = std::move(inside);
}

// Whether a part is visible to `cam` after the traversal `reach`; the cell that showed it in `via` (-1 when always).
bool portalPartVisible(const Camera& cam, const PortalReach& reach, const PortalPart& part, int* via = nullptr) {
    if (via) *via = -1;
    if (part.always) return true;
    double r[4];
    if (!projectBox(cam, part.lo, part.hi, r, cam.nearZ)) return false;
    for (const int c : part.cells)
        if (reach.overlaps(c, r)) {
            if (via) *via = c;
            return true;
        }
    return false;
}

json run(const json& request) {
    require(request.at("schema") == 1, "Unsupported request schema");
    const auto started = Clock::now();
    const unsigned threads = request.value("threads", 4u);
    const double nearZ = request.value("near", 15.0);
    const double eps = request.value("depth_epsilon", 1e-4);
    json out = {{"schema", 1}};

    // Models and scene.
    std::map<std::string, Model> models;
    for (const auto& [key, file] : request.at("assets").items()) models[key] = loadModel(pathOf(file.get<std::string>()));
    Scene scene;
    json modelReport = {{"loaded", 0}, {"failed", json::object()}, {"non_identity_roots", json::array()},
                        {"skips", json::object()}, {"non_occluders", json::object()}};
    size_t agree = 0, disagree = 0;
    for (const auto& [key, model] : models) {
        if (!model.ok) { modelReport["failed"][key] = model.error; continue; }
        modelReport["loaded"] = modelReport["loaded"].get<int>() + 1;
        if (model.nonIdentityRoot) modelReport["non_identity_roots"].push_back(key);
    }
    size_t missing = 0;
    json instances = request.at("instances");  // terrain adds pseudo-instances below
    std::map<std::string, size_t> skipTotals, nonOccluderTotals;
    for (size_t i = 0; i < instances.size(); ++i) {
        const auto& inst = instances[i];
        const auto it = models.find(inst.at("model").get<std::string>());
        if (it == models.end() || !it->second.ok) { ++missing; continue; }
        const Model& model = it->second;
        const size_t firstShape = scene.shapes.size();
        addInstance(scene, model, static_cast<int>(i), referenceTransform(inst), inst.at("base_type") == "STAT");
        // "occluder": false (a reference that can vanish in play, e.g. behind an enable parent): drawn, never trusted to hide.
        if (!inst.value("occluder", true))
            for (size_t s = firstShape; s < scene.shapes.size(); ++s) scene.shapes[s].flags &= static_cast<uint8_t>(~SF_OCCLUDER);
        for (const auto& [k, v] : model.skips) skipTotals[k] += v;
        for (const auto& [k, v] : model.nonOccluders) nonOccluderTotals[k] += v;
        agree += model.windingAgree;
        disagree += model.windingDisagree;
    }
    scene.ccwFront = agree >= disagree;
    size_t terrainTris = 0;
    for (const auto& land : request.value("terrain", json::array())) terrainTris += addTerrain(scene, instances, land);
    out["terrain"] = {{"cells", request.value("terrain", json::array()).size()}, {"triangles", terrainTris}};
    modelReport["skips_per_instance"] = skipTotals;
    modelReport["non_occluders_per_instance"] = nonOccluderTotals;
    modelReport["instances_without_model"] = missing;
    out["models"] = modelReport;
    out["winding"] = {{"agree", agree}, {"disagree", disagree}, {"ccw_front", scene.ccwFront}};
    std::cerr << "scene: " << scene.shapes.size() << " shapes, " << scene.tris.size() / 3 << " triangles, "
              << secondsSince(started) << " s\n";

    // Shapes (columnar).
    json shapes = {{"instance", json::array()}, {"path", json::array()}, {"shader", json::array()},
                   {"type", json::array()}, {"flags", json::array()}, {"triangles", json::array()},
                   {"vertices", json::array()}, {"sphere", json::array()}, {"box", json::array()},
                   {"bounds_too_small", json::array()}};
    size_t boundsTooSmall = 0;
    for (const auto& s : scene.shapes) {
        shapes["instance"].push_back(s.instance);
        shapes["path"].push_back(s.path);
        shapes["shader"].push_back(s.shader);
        shapes["type"].push_back(s.type);
        shapes["flags"].push_back(s.flags);
        shapes["triangles"].push_back(s.numTris);
        shapes["vertices"].push_back(s.numVerts);
        shapes["sphere"].push_back({s.sphere[0], s.sphere[1], s.sphere[2], s.sphere[3]});
        shapes["box"].push_back({s.boxMin[0], s.boxMin[1], s.boxMin[2], s.boxMax[0], s.boxMax[1], s.boxMax[2]});
        shapes["bounds_too_small"].push_back(s.boundsTooSmall);
        boundsTooSmall += s.boundsTooSmall;
    }
    out["shapes"] = std::move(shapes);
    out["shape_count"] = scene.shapes.size();
    out["triangle_count"] = scene.tris.size() / 3;
    out["stored_bounds_too_small"] = boundsTooSmall;

    // Groupings: match manifest sources to shapes, verify transforms and chunk geometry.
    std::unordered_map<std::string, int> lookup;
    for (size_t i = 0; i < scene.shapes.size(); ++i) {
        const auto& s = scene.shapes[i];
        const std::string key = std::to_string(instances[s.instance].at("ref").get<uint32_t>()) + '|' + s.path;
        auto [it, inserted] = lookup.emplace(key, static_cast<int>(i));
        if (!inserted) it->second = -1;  // ambiguous path: never a precombine source
    }
    out["groupings"] = json::array();
    for (const auto& g : request.value("groupings", json::array())) {
        if (g.contains("by_reference")) {
            // One target per listed reference: all of its shapes, no chunk file (an all-references previs, as in
            // Fallout 4, measured against the chunk-only tables). The sphere encloses the members' world boxes.
            std::unordered_map<uint32_t, std::vector<int>> byRef;
            for (size_t i = 0; i < scene.shapes.size(); ++i)
                byRef[instances[scene.shapes[i].instance].at("ref").get<uint32_t>()].push_back(static_cast<int>(i));
            json chunks = json::array();
            size_t missingRefs = 0;
            for (const auto& r : g.at("by_reference")) {
                const auto found = byRef.find(r.get<uint32_t>());
                if (found == byRef.end()) { ++missingRefs; chunks.push_back({{"ref", r}, {"members", json::array()}, {"sphere", {0, 0, 0, 0}}}); continue; }
                float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
                size_t verts = 0, tris = 0;
                for (const int si : found->second) {
                    const Shape& sh = scene.shapes[si];
                    verts += sh.numVerts; tris += sh.numTris;
                    for (int k = 0; k < 3; ++k) { lo[k] = std::min(lo[k], sh.boxMin[k]); hi[k] = std::max(hi[k], sh.boxMax[k]); }
                }
                const float c[3] = {(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2};
                const float radius = std::sqrt((hi[0] - c[0]) * (hi[0] - c[0]) + (hi[1] - c[1]) * (hi[1] - c[1]) + (hi[2] - c[2]) * (hi[2] - c[2]));
                chunks.push_back({{"ref", r}, {"members", found->second}, {"triangles", tris}, {"vertices", verts},
                                  {"sphere", {c[0], c[1], c[2], radius}}});
            }
            out["groupings"].push_back({{"name", g.at("name")}, {"chunks", std::move(chunks)}, {"unmatched_sources", 0},
                                        {"missing_references", missingRefs}, {"duplicate_members", 0}, {"count_mismatches", 0},
                                        {"max_aabb_error", 0}, {"max_world_error", 0}});
            continue;
        }
        json chunks = json::array();
        size_t unmatched = 0, duplicateMembers = 0;
        double maxAabb = 0, maxWorld = 0;
        size_t countMismatch = 0;
        std::set<int> used;
        for (const auto& c : g.at("chunks")) {
            std::vector<int> members;
            float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
            size_t verts = 0, tris = 0;
            for (const auto& src : c.at("sources")) {
                std::vector<std::string> names;
                for (const auto& n : src.at("path")) names.push_back(n.get<std::string>());
                const auto it = lookup.find(std::to_string(src.at("ref").get<uint32_t>()) + '|' + joinPath(names));
                if (it == lookup.end() || it->second < 0) { ++unmatched; continue; }
                const int si = it->second;
                if (!used.insert(si).second) ++duplicateMembers;
                members.push_back(si);
                const Shape& sh = scene.shapes[si];
                verts += sh.numVerts;
                tris += sh.numTris;
                for (int k = 0; k < 3; ++k) { lo[k] = std::min(lo[k], sh.boxMin[k]); hi[k] = std::max(hi[k], sh.boxMax[k]); }
                if (src.contains("world")) {
                    const auto& w = src.at("world");
                    const D3 p = d3(w.at("position"));
                    double e = length(p - d3(sh.world.translation)) + std::abs(w.at("scale").get<double>() - sh.world.scale);
                    for (int r = 0; r < 3; ++r)
                        for (int k = 0; k < 3; ++k)
                            e = std::max(e, std::abs(w.at("matrix").at(r).at(k).get<double>() - sh.world.rotation[r][k]));
                    maxWorld = std::max(maxWorld, e);
                }
            }
            json chunk = {{"members", members}, {"triangles", tris}, {"vertices", verts}};
            const D3 origin = d3(c.at("origin"));
            NifFile nif;
            require(nif.Load(pathOf(c.at("file").get<std::string>())) == 0 && nif.IsValid(),
                    "Cannot load chunk " + c.at("file").get<std::string>());
            const auto chunkShapes = nif.GetShapes();
            require(chunkShapes.size() == 1, "Chunk must contain one shape");
            std::vector<Vector3> cv;
            std::vector<Triangle> ct;
            nif.GetVertsForShape(chunkShapes[0], cv);
            chunkShapes[0]->GetTriangles(ct);
            float clo[3] = {1e30f, 1e30f, 1e30f}, chi[3] = {-1e30f, -1e30f, -1e30f};
            for (const auto& v : cv) {
                const double p[3] = {v.x + origin.x, v.y + origin.y, v.z + origin.z};
                for (int k = 0; k < 3; ++k) {
                    clo[k] = std::min(clo[k], static_cast<float>(p[k]));
                    chi[k] = std::max(chi[k], static_cast<float>(p[k]));
                }
            }
            double aabb = 0;
            for (int k = 0; k < 3; ++k) aabb = std::max({aabb, double(std::abs(clo[k] - lo[k])), double(std::abs(chi[k] - hi[k]))});
            maxAabb = std::max(maxAabb, aabb);
            if (cv.size() != verts || ct.size() != tris) ++countMismatch;
            const auto b = chunkShapes[0]->GetBounds();
            chunk["sphere"] = {b.center.x + origin.x, b.center.y + origin.y, b.center.z + origin.z, b.radius};
            chunk["nif_vertices"] = cv.size();
            chunk["nif_triangles"] = ct.size();
            chunk["aabb_error"] = aabb;
            chunk["box"] = {clo[0], clo[1], clo[2], chi[0], chi[1], chi[2]};  // the chunk's own vertices, placed
            chunks.push_back(std::move(chunk));
        }
        out["groupings"].push_back({{"name", g.at("name")}, {"chunks", std::move(chunks)}, {"unmatched_sources", unmatched},
                                    {"duplicate_members", duplicateMembers}, {"count_mismatches", countMismatch},
                                    {"max_aabb_error", maxAabb}, {"max_world_error", maxWorld}});
    }
    std::cerr << "groupings verified, " << secondsSince(started) << " s\n";

    // Previs bake (request key "pvs"): for each view cell, the chunks of the first grouping that a
    // valid sample point inside it can see under `rule_mask`, plus every chunk with a member box
    // within `margin` of the cell (near geometry must not pop), plus every chunk inside a
    // `shadow_lights` sphere that reaches the cell or a visible shape (see bakeViewCell). A point whose
    // cube sees more than `max_back_fraction` back faces lies inside geometry and is ignored, unless
    // every point of the cell is. Bit k of a cell is bit k % 8 of byte k / 8.
    if (request.contains("pvs")) {
        const auto& pv = request.at("pvs");
        require(!out["groupings"].empty(), "A previs bake needs a chunk grouping");
        const auto& chunkList = out["groupings"][0]["chunks"];
        PvsBake bake;
        bake.chunkOf.assign(scene.shapes.size(), -1);
        for (size_t k = 0; k < chunkList.size(); ++k) {
            for (const auto& m : chunkList[k].at("members")) bake.chunkOf[m.get<size_t>()] = static_cast<int>(k);
            const auto& s = chunkList[k].at("sphere");
            bake.spheres.push_back({s[0].get<double>(), s[1].get<double>(), s[2].get<double>(), s[3].get<double>()});
        }
        const size_t chunkCount = bake.spheres.size();
        const double size = pv.at("view_cell_size").get<double>();
        bake.face = pv.value("face_size", 128);
        bake.margin = pv.value("margin", 1024.0);
        bake.ruleMask = static_cast<uint8_t>(pv.value("rule_mask", 20));
        bake.maxBack = pv.value("max_back_fraction", 0.10);
        bake.skipOccluded = pv.value("skip_occluded", true);
        bake.debugShapes = pv.value("debug_shapes", false);
        bake.nearZ = nearZ;
        bake.eps = eps;
        require(size > 0 && bake.face >= 16 && bake.face <= 2048 && bake.margin >= 0, "Invalid previs bake settings");
        for (const auto& p : pv.at("points")) bake.points.push_back(d3(p));
        require(!bake.points.empty(), "A previs bake needs sample points");
        for (const auto& l : pv.value("shadow_lights", json::array())) {
            bake.shadowLights.push_back({l.at(0).get<double>(), l.at(1).get<double>(), l.at(2).get<double>(), l.at(3).get<double>()});
            require(bake.shadowLights.back()[3] > 0, "Shadow light radius must be positive");
        }
        const auto& cells = pv.at("view_cells");
        std::vector<std::string> encoded(cells.size());
        std::vector<std::vector<uint32_t>> debugShapes(cells.size());
        std::vector<std::vector<std::vector<std::pair<uint32_t, uint8_t>>>> debugPoints(cells.size());
        std::atomic<uint64_t> visibleTotal{0}, seenTotal{0}, shadowTotal{0}, insidePoints{0}, allInside{0};
        std::atomic<size_t> pvsDone{0};
        std::mutex pvsLog;
        // "gpu": "hardware" or "warp" renders the cubes on a Direct3D 11 device, one cell at a time (rules built from
        // VIS_ANY and SUBPIXEL_PASS only); the margin, shadow-light and inside rules stay on the CPU.
        const std::string gpuMode = pv.value("gpu", std::string());
        CubeRender gpuRender;
#ifdef _WIN32
        std::unique_ptr<GpuCube> gpuCube;
        if (!gpuMode.empty()) {
            require(gpuMode == "hardware" || gpuMode == "warp", "pvs gpu must be \"hardware\" or \"warp\"");
            require(!(bake.ruleMask & ~(B_VIS_ANY | B_SUBPIXEL_PASS)), "GPU previs supports only rules built from VIS_ANY and SUBPIXEL_PASS");
            // "gpu_duty": the share of time the bake keeps the GPU busy (1: flat out; a game beside it wants less).
            gpuCube = std::make_unique<GpuCube>(scene, bake.face, gpuMode == "warp", pv.value("gpu_duty", 1.0));
            gpuRender = [&](D3 point, RenderStats& st) { return gpuCube->cube(point, bake.nearZ, bake.eps, st); };
        }
#else
        require(gpuMode.empty(), "GPU previs needs Windows");
#endif
        // "method": "portals": each sample point is answered by the portal graph (exact sightlines through the voxelized
        // occluders, no rendering): a chunk member is visible when the query reaches a cell it faces within its screen
        // bounds. A camera outside the graph sees every chunk. The bake's margin and shadow-light rules apply as before.
        const std::string method = pv.value("method", std::string("render"));
        require(method == "render" || method == "portals", "pvs method must be \"render\" or \"portals\"");
        std::unique_ptr<PortalGraph> portalGraph;
        std::vector<PortalPart> portalParts;
        PortalSettings portalSettings;
        json portalStats;
        // Read by the point renderer after this block: declared here.
        TriangleGrid triangles;
        double insideShare = 0.05, backLimit = 0.005, backDistance = 1e9, nearLimit = 30.0;
        CubeRender renderPoint;
        std::mutex renderLock;
        std::atomic<uint64_t> renderedPoints{0}, backPoints{0};
        if (method == "portals") {
            portalSettings = PortalSettings::from(pv.value("portals", json::object()));
            std::vector<D3> seeds;
            // "seed_cells" (optional, same form as view_cells): the cells whose points seed the graph, when only some
            // view cells are baked.
            for (const auto& cell : pv.value("seed_cells", pv.at("view_cells"))) {
                const D3 lo{cell[0].get<double>() * size, cell[1].get<double>() * size, cell[2].get<double>() * size};
                if (cell.size() > 3) for (const auto& q : cell[3]) seeds.push_back(lo + d3(q) * size);
                else for (const auto& q : bake.points) seeds.push_back(lo + q * size);
            }
            const auto& ps = portalSettings;
            portalGraph = std::make_unique<PortalGraph>(buildPortalGraph(scene, seeds, ps.voxel, ps.brick, ps.margin, ps.minCell, ps.porousHoles,
                                                                         ps.mergeOpen, ps.mergeExtent, ps.interiorOpen, threads, portalStats));
            // Every shape, not only chunk members: the shadow-light rule keeps a light's chunks when any visible shape
            // lies within its radius.
            for (size_t sIndex = 0; sIndex < scene.shapes.size(); ++sIndex) {
                PortalPart part;
                part.shape = int(sIndex);
                for (int a = 0; a < 3; ++a) { part.lo[a] = scene.shapes[sIndex].boxMin[a]; part.hi[a] = scene.shapes[sIndex].boxMax[a]; }
                portalParts.push_back(std::move(part));
            }
            parallelFor(portalParts.size(), threads, [&](size_t i) { makePortalPart(scene, *portalGraph, portalParts[i], ps.frontCells); });
            std::cerr << "pvs portal graph: " << portalGraph->cells.size() << " cells, " << portalGraph->portals.size() << " portals, "
                      << portalParts.size() << " chunk members, " << secondsSince(started) << " s\n";
            insideShare = pv.value("portals", json::object()).value("inside_share", 0.05);
            // A point that sees the back of a single-sided occluder ("back_share" of 128 rays or more, at any distance
            // by default: "back_distance") is rendered instead, when a GPU is given ("gpu"): the renderer looks through such backs as
            // the game does, the voxels cannot. Without a GPU such a point sees everything (conservative).
            backLimit = pv.value("portals", json::object()).value("back_share", 0.005);
            backDistance = pv.value("portals", json::object()).value("back_distance", 1e9);  // the renderer's validity has no limit
            // A point closer to an occluder than "near_limit" (default twice the near plane) is rendered as well: the
            // near plane clips that occluder away and the renderer looks through it.
            nearLimit = pv.value("portals", json::object()).value("near_limit", 2.0 * bake.nearZ);
            {
                double lo[3], hi[3];
                for (int k = 0; k < 3; ++k) {
                    lo[k] = portalGraph->origin[k];
                    hi[k] = portalGraph->origin[k] + (k == 0 ? portalGraph->nx : k == 1 ? portalGraph->ny : portalGraph->nz) * portalGraph->voxel;
                }
                triangles.build(scene, lo, hi, 256.0);
            }
            renderPoint = gpuRender;  // the GPU renderer when given
            gpuRender = [&](D3 point, RenderStats& st) {
                double closest = 1e30;
                const double share = backLimit > 0 ? triangles.backShare(scene, point, backDistance, &closest) : 0.0;
                if (backLimit > 0 && (share >= backLimit || closest < nearLimit)) {
                    ++backPoints;
                    if (renderPoint) {
                        ++renderedPoints;
                        std::lock_guard<std::mutex> lock(renderLock);
                        return renderPoint(point, st);
                    }
                    std::vector<uint8_t> all(scene.shapes.size(), 0);
                    st.pixels = 1;
                    st.backPixels = 1;
                    for (const auto& part : portalParts) all[part.shape] |= B_VIS_ANY;
                    return all;
                }
                std::vector<uint8_t> bits(scene.shapes.size(), 0);
                st.pixels = 1;
                // A point in a sealed pocket (inside geometry) is the renderer's "inside" point: it sees every member
                // (used only when all of a view cell's points are inside, as the renderer's back-face rule does).
                const double pp[3] = {point.x, point.y, point.z};
                if (portalGraph->inside(pp, insideShare)) {
                    st.backPixels = 1;
                    for (const auto& part : portalParts) bits[part.shape] |= B_VIS_ANY;
                    return bits;
                }
                std::vector<char> seen(portalParts.size(), 0);
                for (const auto& [fwd, up] : cubeFaces()) {
                    const Camera cam = makeCamera(point, cross(fwd, up), up, fwd, 1.0, 1.0, bake.face, bake.face, bake.nearZ);
                    bool fallback = false;
                    size_t visits = 0;
                    const auto reach = traversePortals(*portalGraph, cam, portalSettings.mask, fallback, visits);
                    for (size_t i = 0; i < portalParts.size(); ++i) {
                        if (seen[i] || !(fallback || portalPartVisible(cam, reach, portalParts[i]))) continue;
                        seen[i] = 1;
                        bits[portalParts[i].shape] |= B_VIS_ANY;
                    }
                    if (fallback) break;
                }
                return bits;
            };
        }
        // Portals: thread-safe (const graph; GPU points serialized).
        parallelFor(cells.size(), gpuMode.empty() || method == "portals" ? threads : 1, [&](size_t i) {
            const auto& cell = cells[i];
            const D3 lo{cell[0].get<double>() * size, cell[1].get<double>() * size, cell[2].get<double>() * size};
            // An optional fourth element lists this cell's own sample points (fractions of the edge).
            std::vector<D3> own;
            if (cell.size() > 3)
                for (const auto& p : cell[3]) own.push_back(d3(p));
            require(cell.size() <= 3 || !own.empty(), "A view cell's own point list is empty");
            const auto r = bakeViewCell(scene, bake, lo, size, own.empty() ? nullptr : &own, gpuRender ? &gpuRender : nullptr);
            visibleTotal += r.visible;
            seenTotal += r.seen;
            shadowTotal += r.shadowLights;
            insidePoints += r.insidePoints;
            allInside += r.allInside;
            encoded[i] = base64(r.bits);
            debugShapes[i] = r.visibleShapes;
            debugPoints[i] = r.pointBits;
            const size_t n = ++pvsDone;
            if (n % 100 == 0 || n == cells.size()) {
                std::lock_guard<std::mutex> lock(pvsLog);
                std::cerr << "pvs " << n << "/" << cells.size() << ", " << secondsSince(started) << " s\n";
            }
        });
        json viewCells = json::array();
        for (size_t i = 0; i < cells.size(); ++i) viewCells.push_back({cells[i][0], cells[i][1], cells[i][2], encoded[i]});
        // (Per-cell point lists are inputs only; the output keeps the table's [ix, iy, iz, base64] form.)
        if (bake.debugShapes) { out["pvs_debug_shapes"] = debugShapes; out["pvs_debug_points"] = debugPoints; }
        out["pvs"] = {{"view_cells", std::move(viewCells)}, {"chunks", chunkCount},
                      {"stats", {{"view_cells", cells.size()}, {"points_per_cell", bake.points.size()}, {"face_size", bake.face},
                                 {"margin", bake.margin}, {"rule_mask", bake.ruleMask}, {"max_back_fraction", bake.maxBack},
                                 {"renderer", method == "portals" ? std::string("portals") : gpuMode.empty() ? std::string("cpu") : "gpu-" + gpuMode},
                                 {"mean_visible_chunks", cells.empty() ? 0.0 : double(visibleTotal.load()) / double(cells.size())},
                                 {"mean_seen_chunks", cells.empty() ? 0.0 : double(seenTotal.load()) / double(cells.size())},
                                 {"shadow_lights", bake.shadowLights.size()},
                                 {"mean_reaching_shadow_lights", cells.empty() ? 0.0 : double(shadowTotal.load()) / double(cells.size())},
                                 {"inside_points", insidePoints.load()}, {"cells_all_points_inside", allInside.load()}}}};
        if (method == "portals") {
            out["pvs"]["stats"]["portal_graph"] = portalStats;
            out["pvs"]["stats"]["back_points"] = backPoints.load();
            out["pvs"]["stats"]["rendered_points"] = renderedPoints.load();
        }
        std::cerr << "pvs done, " << secondsSince(started) << " s\n";
    }

    // Previs tables, schema 2 (request key "previs"; see bakeCells): view cells where a camera can stand ("walk": navmesh
    // triangles, and with an "area" the request's "terrain"), against the chunks of the first grouping. Each chunk is tested
    // by the boxes of its member shapes, or by its own vertex box when those do not hold it. "splits" ([start, count] ranges
    // of chunks, default all) give one compressed table each, with the occluder references that could stand between a
    // camera of the area and those chunks (the runtime drops a table when one of them is gone or moved).
    if (request.contains("previs")) {
        const auto& pv = request.at("previs");
        require(!out["groupings"].empty(), "A previs bake needs a chunk grouping");
        const auto& chunkList = out["groupings"][0]["chunks"];
        CellsParams p;
        p.sizeXY = pv.value("view_cell_xy", 256.0);
        p.sizeZ = pv.value("view_cell_z", 256.0);
        p.eyeLow = pv.value("eye_low", p.eyeLow);
        p.eyeHigh = pv.value("eye_high", p.eyeHigh);
        p.eyeStanding = pv.value("eye_standing", p.eyeStanding);
        p.standing = pv.value("standing", p.standing);
        p.minWalkArea = pv.value("min_walk_area", p.minWalkArea);
        p.nearDistance = pv.value("near_distance", p.nearDistance);
        p.boxPad = pv.value("box_pad", p.boxPad);
        p.depthMargin = pv.value("depth_margin", p.depthMargin);
        p.minValidSamples = pv.value("min_valid_samples", p.minValidSamples);
        p.minValidShare = pv.value("min_valid_share", p.minValidShare);
        p.solidShare = pv.value("solid_share", p.solidShare);
        p.checkPoints = pv.value("check_points", p.checkPoints);
        p.checkTargets = pv.value("check_targets", p.checkTargets);
        p.threads = threads;
        p.cube.inner = pv.value("face_size", 256);
        p.cube.guard = pv.value("guard", 32);
        p.cube.nearZ = pv.value("near_plane", 4.0f);
        p.cube.shrink = pv.value("shrink", 32.0f);
        require(p.sizeXY >= 32 && p.sizeXY <= 4096 && p.sizeZ >= 32 && p.sizeZ <= 4096 && p.eyeLow >= 0 && p.eyeHigh > p.eyeLow &&
                    p.cube.inner >= 32 && p.cube.inner <= 1024 && p.cube.inner % 32 == 0 && p.cube.guard >= 0 && p.cube.guard <= 128 &&
                    p.cube.nearZ > 0 && p.cube.shrink >= 0 && p.nearDistance >= 0 && p.boxPad >= 0 && p.depthMargin >= 0,
                "Invalid previs settings");
        if (pv.contains("area")) {
            p.hasArea = true;
            for (int k = 0; k < 4; ++k) p.area[k] = pv.at("area").at(k).get<double>();
            require(p.area[2] > p.area[0] && p.area[3] > p.area[1], "Invalid previs area");
        }
        std::vector<WalkTri> walk;
        for (const auto& t : pv.value("walk", json::array())) {
            require(t.size() == 9, "A walk triangle has nine numbers");
            double v[9];
            for (int k = 0; k < 9; ++k) v[k] = t[k].get<double>();
            bool finite = true;
            for (const double x : v) finite = finite && std::isfinite(x) && std::abs(x) < 1e7;
            if (!finite) continue;
            const D3 a{v[0], v[1], v[2]}, b{v[3], v[4], v[5]}, c{v[6], v[7], v[8]};
            const double area = 0.5 * std::abs(cross(b - a, c - a).z);
            walk.push_back({std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}),
                            std::min({a.z, b.z, c.z}), std::max({a.z, b.z, c.z}), area});
        }
        LandField land;
        for (const auto& l : request.value("terrain", json::array())) land.add(l);
        std::vector<std::array<double, 4>> lights;
        for (const auto& l : pv.value("shadow_lights", json::array())) lights.push_back({l.at(0).get<double>(), l.at(1).get<double>(), l.at(2).get<double>(), l.at(3).get<double>()});
        // Targets: member shape boxes, or the chunk's own box when the members do not hold its vertices (the grouping's error).
        std::vector<CellTarget> targets(chunkList.size());
        json boxes = json::array();
        size_t ownBoxes = 0;
        for (size_t k = 0; k < chunkList.size(); ++k) {
            const auto& c = chunkList[k];
            const auto& own = c.at("box");
            const std::array<float, 6> chunkBox{own[0].get<float>(), own[1].get<float>(), own[2].get<float>(), own[3].get<float>(), own[4].get<float>(), own[5].get<float>()};
            boxes.push_back(own);
            for (const auto& m : c.at("members")) targets[k].shapes.push_back(m.get<uint32_t>());
            if (c.value("aabb_error", 0.0) > 1.0 || targets[k].shapes.empty()) {
                targets[k].boxes.push_back(chunkBox);
                ++ownBoxes;
                continue;
            }
            for (const uint32_t si : targets[k].shapes) {
                const auto& sh = scene.shapes[si];
                targets[k].boxes.push_back({sh.boxMin[0], sh.boxMin[1], sh.boxMin[2], sh.boxMax[0], sh.boxMax[1], sh.boxMax[2]});
            }
        }
        std::vector<uint32_t> occluders;
        for (uint32_t i = 0; i < scene.shapes.size(); ++i)
            if (scene.shapes[i].flags & SF_OCCLUDER) occluders.push_back(i);
        const std::string gpuMode = pv.value("gpu", std::string());
        CellRenderer renderer;
#ifdef _WIN32
        std::unique_ptr<GpuCells> gpu;
        if (!gpuMode.empty()) {
            require(gpuMode == "hardware" || gpuMode == "warp", "previs gpu must be \"hardware\" or \"warp\"");
            gpu = std::make_unique<GpuCells>(scene, occluders, p.cube, gpuMode == "warp", pv.value("gpu_duty", 1.0));
            std::vector<float> flat;
            std::vector<uint32_t> ranges;
            for (const auto& t : targets) {
                ranges.push_back(static_cast<uint32_t>(flat.size() / 8));
                ranges.push_back(static_cast<uint32_t>(t.boxes.size()));
                const auto pad = float(p.boxPad);
                for (const auto& b : t.boxes) flat.insert(flat.end(), {b[0] - pad, b[1] - pad, b[2] - pad, 0.f, b[3] + pad, b[4] + pad, b[5] + pad, 0.f});
            }
            gpu->SetTargets(flat, ranges, float(p.depthMargin));
            renderer = [&](const std::vector<std::array<float, 3>>& eyes, const std::vector<uint32_t>& wanted, std::vector<uint64_t>& bits, uint32_t words) {
                gpu->Run(eyes, wanted, bits, words);
            };
        }
#else
        require(gpuMode.empty(), "GPU previs needs Windows");
#endif
        if (!renderer) renderer = cpuCellRenderer(scene, occluders, targets, p);
        const auto bake = bakeCells(scene, targets, walk, land, lights, p, renderer);
        // Occluder references (pseudo-instances of terrain apart): each with the box of its occluding shapes.
        std::map<int, std::array<float, 6>> occluderBoxes;
        for (const uint32_t si : occluders) {
            const auto& sh = scene.shapes[si];
            if (sh.instance < 0 || instances[size_t(sh.instance)].value("base_type", std::string()) == "LAND") continue;
            auto [it, added] = occluderBoxes.try_emplace(sh.instance, std::array<float, 6>{1e30f, 1e30f, 1e30f, -1e30f, -1e30f, -1e30f});
            for (int k = 0; k < 3; ++k) { it->second[k] = std::min(it->second[k], sh.boxMin[k]); it->second[3 + k] = std::max(it->second[3 + k], sh.boxMax[k]); }
        }
        std::vector<std::pair<size_t, size_t>> splits;
        for (const auto& s : pv.value("splits", json::array())) splits.emplace_back(s.at(0).get<size_t>(), s.at(1).get<size_t>());
        if (splits.empty()) splits.emplace_back(0, chunkList.size());
        std::vector<PrevisTable::Slot> slotRows;
        for (const auto& s : bake.slots) slotRows.push_back(s.slot);
        json tables = json::array();
        for (const auto& [start, count] : splits) {
            require(count >= 1 && start + count <= chunkList.size(), "Invalid previs split");
            const uint32_t words = PrevisTable::WordsFor(static_cast<uint32_t>(count));
            std::vector<uint64_t> part(bake.slots.size() * words, 0);
            for (size_t s = 0; s < bake.slots.size(); ++s)
                for (size_t k = 0; k < count; ++k)
                    if ((bake.hidden[s * bake.words + (start + k) / 64] >> ((start + k) % 64)) & 1) part[s * words + k / 64] |= uint64_t{1} << (k % 64);
            const auto sets = PrevisTable::Compress(part, bake.slots.size(), static_cast<uint32_t>(count));
            // Occluders that can stand between a camera of the area (or the view cells) and these chunks: their boxes meet the
            // box around both in x and y. Interiors have no area: every occluder.
            float lo[2] = {float(bake.grid.originX), float(bake.grid.originY)};
            float hi[2] = {float(bake.grid.originX + bake.grid.columnsX * bake.grid.sizeXY), float(bake.grid.originY + bake.grid.columnsY * bake.grid.sizeXY)};
            for (size_t k = start; k < start + count; ++k)
                for (const auto& b : targets[k].boxes)
                    for (int a = 0; a < 2; ++a) { lo[a] = std::min(lo[a], b[a]); hi[a] = std::max(hi[a], b[3 + a]); }
            json used = json::array();
            for (const auto& [instance, b] : occluderBoxes)
                if (!p.hasArea || (b[0] <= hi[0] && b[3] >= lo[0] && b[1] <= hi[1] && b[4] >= lo[1])) used.push_back(instance);
            uint64_t hiddenBits = 0;
            for (const uint64_t w : part) hiddenBits += uint64_t(std::popcount(w));
            auto table = PrevisTable::SetsJson(sets);
            table["start"] = start;
            table["occluders"] = std::move(used);
            table["unique_sets"] = sets.uniqueSets;
            table["keyframe_count"] = sets.keyframes.size() / std::max<uint32_t>(1, sets.words);
            table["flip_count"] = sets.flips.size();
            table["hidden_bits"] = hiddenBits;
            tables.push_back(std::move(table));
        }
        auto stats = bake.stats;
        stats["chunks_by_own_box"] = ownBoxes;
        stats["occluder_references"] = occluderBoxes.size();
        stats["renderer"] = gpuMode.empty() ? std::string("cpu") : "gpu-" + gpuMode;
        out["previs"] = {{"grid", PrevisTable::GridJson(bake.grid)}, {"slots", PrevisTable::SlotsJson(slotRows)}, {"boxes", std::move(boxes)},
                         {"tables", std::move(tables)}, {"shadow_lights", !lights.empty()},
                         {"settings", {{"view_cell_xy", p.sizeXY}, {"view_cell_z", p.sizeZ}, {"face_size", p.cube.inner}, {"guard", p.cube.Guard()},
                                       {"shrink", p.cube.shrink}, {"near_plane", p.cube.nearZ}, {"near_distance", p.nearDistance},
                                       {"box_pad", p.boxPad}, {"depth_margin", p.depthMargin}, {"eye", {p.eyeLow, p.eyeHigh, p.eyeStanding}},
                                       {"standing", p.standing}, {"min_valid_samples", p.minValidSamples}, {"min_valid_share", p.minValidShare},
                                       {"check", {p.checkPoints, p.checkTargets}}}},
                         {"stats", std::move(stats)}};
        std::cerr << "previs done: " << bake.slots.size() << " view cells, " << secondsSince(started) << " s\n";
    }

    // Portal prototype (request key "portals"): build the graph, then compare its query with the cube renderer at
    // sample points. Chunks come from the first grouping; a chunk is visible to the renderer when one of its members has
    // a bit of the depth_probe rule, and to the portals when its widened member box meets a reached cell's brick and
    // its projection meets that cell's rectangle, on any of the six faces.
    if (request.contains("portals")) {
        const auto& pc = request.at("portals");
        require(!out["groupings"].empty(), "The portal prototype needs a chunk grouping");
        std::vector<D3> seeds, points;
        for (const auto& v : pc.at("seeds")) seeds.push_back(d3(v));
        for (const auto& v : pc.at("points")) points.push_back(d3(v));
        json graphStats;
        const PortalGraph graph = buildPortalGraph(scene, seeds, pc.value("voxel", 16.0), pc.value("brick", 16), pc.value("margin", 2048.0),
                                                   pc.value("min_cell", 27), pc.value("porous_holes", 0.15), pc.value("merge_open", 0.5),
                                                   pc.value("merge_extent", 1024.0), pc.value("interior_open", 4), threads, graphStats);
        std::cerr << "portal graph: " << graph.cells.size() << " cells, " << graph.portals.size() << " portals, "
                  << graphStats["seconds_total"].get<double>() << " s\n";
        const auto& chunkList = out["groupings"][0]["chunks"];
        // A chunk is tested by part: each member's own box ("member_boxes", default), or the union of its members' boxes.
        // A chunk spans many bricks; its union box reaches cells none of its members is near (iteration 6: 327 chunks
        // visible to the portals at a point against 70 to the renderer).
        using Part = PortalPart;
        struct Obj { std::vector<Part> parts; std::vector<int> members; };
        const bool memberBoxes = pc.value("member_boxes", true);
        const bool frontCells = pc.value("front_cells", true);
        const auto makePart = [&](Part& o) { makePortalPart(scene, graph, o, frontCells); };
        std::vector<Obj> objs(chunkList.size());
        size_t partCount = 0;
        for (size_t k = 0; k < chunkList.size(); ++k) {
            auto& o = objs[k];
            Part whole;
            for (int a = 0; a < 3; ++a) { whole.lo[a] = 1e30; whole.hi[a] = -1e30; }
            for (const auto& m : chunkList[k].at("members")) {
                const auto& sh = scene.shapes[m.get<size_t>()];
                o.members.push_back(m.get<int>());
                Part own;
                own.shape = m.get<int>();
                for (int a = 0; a < 3; ++a) {
                    own.lo[a] = sh.boxMin[a]; own.hi[a] = sh.boxMax[a];
                    whole.lo[a] = std::min(whole.lo[a], own.lo[a]); whole.hi[a] = std::max(whole.hi[a], own.hi[a]);
                }
                if (memberBoxes) o.parts.push_back(std::move(own));
            }
            if (o.members.empty()) continue;
            if (!memberBoxes) o.parts.push_back(std::move(whole));
            partCount += o.parts.size();
        }
        parallelFor(objs.size(), threads, [&](size_t k) { for (auto& part : objs[k].parts) makePart(part); });
        const int face = pc.value("face_size", 128);
        const uint8_t ruleMask = static_cast<uint8_t>(pc.value("rule_mask", 36));
        CubeRender truth;
#ifdef _WIN32
        std::unique_ptr<GpuCube> truthCube;
        Scene twoSided;
        const Scene* truthScene = &scene;
        if (pc.value("two_sided_truth", false)) {
            // Back faces then occlude in the ground truth too, as voxels always do: separates misses caused by
            // single-sided geometry seen from behind from misses in the graph itself.
            twoSided = scene;
            for (auto& sh : twoSided.shapes) sh.flags |= SF_DOUBLE_SIDED;
            truthScene = &twoSided;
        }
        if (pc.value("gpu", std::string()) == "hardware") {
            truthCube = std::make_unique<GpuCube>(*truthScene, face, false);
            truth = [&](D3 point, RenderStats& st) { return truthCube->cube(point, nearZ, eps, st); };
        }
#endif
        if (!truth) {
            truth = [&](D3 point, RenderStats& st) {
                RenderOptions o;
                o.occluderMask = SF_OCCLUDER;
                o.eps = eps;
                o.validity = true;
                o.skipOccluded = true;
                return renderCube(*truthScene, point, face, nearZ, o, st);
            };
        }
        // Diagnostic ("diagnose": N): for up to N missed (point, chunk) pairs, look for an exact sightline (a segment from
        // the camera to a point on a member triangle that no occluder triangle crosses, either side) and walk it through
        // the voxels: where does the traversal lose it?
        const int diagnose = pc.value("diagnose", 0);
        const bool useMask = pc.value("mask", true);
        json diagnoses = json::array();
        json diagnoseCounts = json::object();
        const double triCell = 128;
        int tn[3] = {0, 0, 0};
        std::vector<std::vector<uint32_t>> triCells;
        std::vector<uint32_t> triStamp;
        std::vector<int> triShape;
        uint32_t stamp = 0;
        if (diagnose > 0) {
            const int nv[3] = {graph.nx, graph.ny, graph.nz};
            for (int k = 0; k < 3; ++k) tn[k] = int(std::ceil(nv[k] * graph.voxel / triCell));
            triCells.resize(size_t(tn[0]) * tn[1] * tn[2]);
            triStamp.assign(scene.tris.size() / 3, 0);
            triShape.assign(scene.tris.size() / 3, -1);
            for (size_t si = 0; si < scene.shapes.size(); ++si) {
                const auto& sh = scene.shapes[si];
                if (!(sh.flags & SF_OCCLUDER)) continue;
                for (uint32_t t = sh.firstTri; t < sh.firstTri + sh.numTris; ++t) {
                    triShape[t] = int(si);
                    int a[3], b[3];
                    for (int k = 0; k < 3; ++k) {
                        double mn = 1e30, mx = -1e30;
                        for (int c = 0; c < 3; ++c) {
                            const double v = scene.verts[3 * size_t(scene.tris[3 * size_t(t) + c]) + k];
                            mn = std::min(mn, v); mx = std::max(mx, v);
                        }
                        a[k] = std::max(0, int(std::floor((mn - graph.origin[k]) / triCell)));
                        b[k] = std::min(tn[k] - 1, int(std::floor((mx - graph.origin[k]) / triCell)));
                    }
                    for (int z = a[2]; z <= b[2]; ++z)
                        for (int y = a[1]; y <= b[1]; ++y)
                            for (int x = a[0]; x <= b[0]; ++x) triCells[(size_t(z) * tn[1] + y) * tn[0] + x].push_back(t);
                }
            }
        }
        const auto vertOf = [&](uint32_t t, int c) {
            const float* v = &scene.verts[3 * size_t(scene.tris[3 * size_t(t) + c])];
            return D3{v[0], v[1], v[2]};
        };
        // True when an occluder triangle (either side) crosses the open segment a -> b.
        const auto blocked = [&](D3 a, D3 b) {
            ++stamp;
            const D3 d = b - a;
            bool hit = false;
            walkGrid(graph.origin, triCell, tn, a, b, [&](int x, int y, int z) {
                for (const uint32_t t : triCells[(size_t(z) * tn[1] + y) * tn[0] + x]) {
                    if (triStamp[t] == stamp) continue;
                    triStamp[t] = stamp;
                    const D3 v0 = vertOf(t, 0), e1 = vertOf(t, 1) - v0, e2 = vertOf(t, 2) - v0;
                    const D3 pv = cross(d, e2);
                    const double det = dot(e1, pv);
                    if (std::abs(det) < 1e-12) continue;
                    const double inv = 1.0 / det;
                    const D3 tv = a - v0;
                    const double u = dot(tv, pv) * inv;
                    if (u < 0 || u > 1) continue;
                    const D3 qv = cross(tv, e1);
                    const double w = dot(d, qv) * inv;
                    if (w < 0 || u + w > 1) continue;
                    const double tt = dot(e2, qv) * inv;
                    if (tt > 1e-6 && tt < 1 - 1e-6) { hit = true; return false; }
                }
                return true;
            });
            return hit;
        };
        const auto voxelShapes = [&](int x, int y, int z) {
            std::set<int> found;
            const double c[3] = {graph.origin[0] + (x + 0.5) * graph.voxel, graph.origin[1] + (y + 0.5) * graph.voxel,
                                 graph.origin[2] + (z + 0.5) * graph.voxel};
            int t3[3];
            for (int k2 = 0; k2 < 3; ++k2) t3[k2] = std::clamp(int(std::floor((c[k2] - graph.origin[k2]) / triCell)), 0, tn[k2] - 1);
            for (const uint32_t t : triCells[(size_t(t3[2]) * tn[1] + t3[1]) * tn[0] + t3[0]]) {
                double v[3][3];
                for (int cc = 0; cc < 3; ++cc) {
                    const D3 vv = vertOf(t, cc);
                    v[cc][0] = vv.x; v[cc][1] = vv.y; v[cc][2] = vv.z;
                }
                if (triBoxOverlap(c, graph.voxel * 0.5, v[0], v[1], v[2])) found.insert(triShape[t]);
            }
            json names = json::array();
            for (const int si : found) {
                if (names.size() >= 3) break;
                names.push_back(si >= 0 ? scene.shapes[si].path : std::string("?"));
            }
            return names;
        };
        const auto connectedFrom = [&](D3 point) {
            std::vector<char> seen(graph.cells.size(), 0);
            const double pp[3] = {point.x, point.y, point.z};
            int x, y, z;
            std::vector<int> work;
            if (graph.voxelOf(pp, x, y, z)) {
                if (const int own = graph.cellAt(x, y, z); own >= 0) work.push_back(own);
                else
                    for (int dz = -1; dz <= 1; ++dz)
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dx = -1; dx <= 1; ++dx)
                                if (const int c = graph.cellAt(x + dx, y + dy, z + dz); c >= 0) work.push_back(c);
            }
            for (const int c : work) seen[c] = 1;
            while (!work.empty()) {
                const int c = work.back();
                work.pop_back();
                for (const int pi2 : graph.cellPortals[c]) {
                    const auto& pt = graph.portals[pi2];
                    const int d = pt.a == c ? pt.b : pt.a;
                    if (!seen[d]) { seen[d] = 1; work.push_back(d); }
                }
            }
            return seen;
        };
        const auto diagnoseMiss = [&](D3 point, size_t k, const std::vector<PortalReach>& faceReach) {
            json r = {{"point", {point.x, point.y, point.z}}, {"chunk", k}};
            const auto connected = connectedFrom(point);
            // Targets: per member triangle (strided to about 6000), its centroid and three inner points, moved half a
            // unit towards the camera.
            size_t total = 0;
            for (const int m : objs[k].members) total += scene.shapes[m].numTris;
            const size_t stride = std::max<size_t>(1, total / 1500);
            size_t tested = 0, visible = 0;
            std::vector<D3> sightlines;
            size_t idx = 0;
            for (const int m : objs[k].members) {
                const auto& sh = scene.shapes[m];
                for (uint32_t t = sh.firstTri; t < sh.firstTri + sh.numTris; ++t, ++idx) {
                    if (idx % stride) continue;
                    const D3 v0 = vertOf(t, 0), v1 = vertOf(t, 1), v2 = vertOf(t, 2);
                    const double bary[4][3] = {{1 / 3.0, 1 / 3.0, 1 / 3.0}, {0.7, 0.15, 0.15}, {0.15, 0.7, 0.15}, {0.15, 0.15, 0.7}};
                    for (const auto& bc : bary) {
                        D3 q = v0 * bc[0] + v1 * bc[1] + v2 * bc[2];
                        const D3 toCam = point - q;
                        const double dist = length(toCam);
                        if (dist < nearZ + 1) continue;
                        q = q + toCam * (0.5 / dist);
                        ++tested;
                        if (blocked(point, q)) continue;
                        ++visible;
                        if (sightlines.size() < 3) sightlines.push_back(q);
                    }
                }
            }
            r["targets"] = tested;
            r["exact_sightlines"] = visible;
            if (sightlines.empty()) { r["reason"] = "no_exact_sightline"; return r; }
            json walks = json::array();
            std::string reason = "reached";
            for (const D3 q : sightlines) {
                const D3 dir = q - point;
                int best = 0;
                double bestDot = -1e30;
                const auto faces = cubeFaces();
                for (int f = 0; f < 6; ++f)
                    if (const double dd = dot(dir, faces[f].first); dd > bestDot) { bestDot = dd; best = f; }
                const auto& [fwd, up] = faces[best];
                const Camera cam = makeCamera(point, cross(fwd, up), up, fwd, 1.0, 1.0, face, face, nearZ);
                const float qf[3] = {float(q.x), float(q.y), float(q.z)};
                const ViewVert v = toView(cam, qf);
                const double ndc[2] = {v.x / (v.z * cam.tanX), v.y / (v.z * cam.tanY)};
                const auto& reach = faceReach[best];
                const int nv[3] = {graph.nx, graph.ny, graph.nz};
                struct Step { int x, y, z, cell; bool solid; };
                std::vector<Step> path;
                walkGrid(graph.origin, graph.voxel, nv, point, q, [&](int x, int y, int z) {
                    path.push_back({x, y, z, graph.cellAt(x, y, z), PortalGraph::test(graph.solid, graph.index(x, y, z))});
                    return true;
                });
                // Open steps whose cell is unreached or whose rectangle misses the sightline.
                json w = {{"distance", length(dir)}, {"face", best}, {"ndc", {ndc[0], ndc[1]}}, {"voxels", path.size()}};
                int solidSteps = 0, firstFail = -1, solidBeforeFail = 0, lastOpenCell = -1, openAfterFail = 0, noPortal = 0;
                int lastReached = -1;
                for (size_t i = 0; i < path.size(); ++i) {
                    const auto& st = path[i];
                    if (st.solid) { ++solidSteps; continue; }
                    if (st.cell < 0) continue;
                    if (lastOpenCell >= 0 && st.cell != lastOpenCell) {
                        bool linked = false;
                        for (const int pi2 : graph.cellPortals[lastOpenCell]) {
                            const auto& pt = graph.portals[pi2];
                            if ((pt.a == lastOpenCell && pt.b == st.cell) || (pt.b == lastOpenCell && pt.a == st.cell)) { linked = true; break; }
                        }
                        noPortal += !linked;
                    }
                    lastOpenCell = st.cell;
                    const double at[4] = {ndc[0], ndc[1], ndc[0], ndc[1]};
                    const bool in = reach.overlaps(st.cell, at);
                    if (in && firstFail < 0) lastReached = int(i);
                    if (!in && firstFail < 0) {
                        firstFail = int(i);
                        solidBeforeFail = solidSteps;
                        w["fail"] = {{"step", i}, {"cell", st.cell}, {"reached", reach.reached(st.cell)},
                                     {"distance", (double(i) / std::max<size_t>(1, path.size())) * length(dir)},
                                     {"brick_cells", graph.brickCellCount[graph.cells[st.cell].brick]},
                                     {"connected", bool(connected[st.cell])}, {"voxel", {st.x, st.y, st.z}},
                                     {"air_brick", bool(graph.airBrick[graph.cells[st.cell].brick])}};
                        // The solid voxels between the last reached open voxel and this one, and the geometry in them.
                        json gap = json::array();
                        for (int j = lastReached + 1; j < int(i) && gap.size() < 6; ++j)
                            if (path[j].solid) gap.push_back({{"voxel", {path[j].x, path[j].y, path[j].z}}, {"shapes", voxelShapes(path[j].x, path[j].y, path[j].z)}});
                        w["fail"]["gap"] = gap;
                        w["fail"]["last_reached_step"] = lastReached;
                    }
                    if (firstFail >= 0 && in) ++openAfterFail;
                }
                w["solid_steps"] = solidSteps;
                w["transitions_without_portal"] = noPortal;
                if (firstFail >= 0) {
                    w["solid_before_fail"] = solidBeforeFail;
                    w["open_reached_after_fail"] = openAfterFail;
                }
                if (firstFail >= 0 && reason == "reached")
                    reason = !connected[path[firstFail].cell] ? "sealed_by_voxels" : solidBeforeFail > 0 ? "lost_after_solid" : "lost_in_open";
                walks.push_back(w);
            }
            r["walks"] = walks;
            r["reason"] = reason;
            return r;
        };
        uint64_t truthVisible = 0, portalVisible = 0, missed = 0, fallbacks = 0, visitsTotal = 0, pointsWithMiss = 0, insidePoints = 0;
        double queryMs = 0, traverseMs = 0;
        // Leak diagnostic ("leak_points": N): for the first N points, why chunks the renderer does not see are visible.
        const int leakPoints = pc.value("leak_points", 0);
        size_t leakTotal = 0, leakTriggerAir = 0, leakChainAir = 0, leakChainLength = 0, leakSmallest[4] = {0, 0, 0, 0};
        json leakExamples = json::array();
        json misses = json::array(), pointStats = json::array();
        // "shape_misses": every shape tested on its own; shapes the renderer sees and the portals do not are listed.
        const bool shapeMisses = pc.value("shape_misses", false);
        std::vector<PortalPart> shapeParts;
        if (shapeMisses) {
            for (size_t si = 0; si < scene.shapes.size(); ++si) {
                PortalPart part;
                part.shape = int(si);
                for (int a = 0; a < 3; ++a) { part.lo[a] = scene.shapes[si].boxMin[a]; part.hi[a] = scene.shapes[si].boxMax[a]; }
                shapeParts.push_back(std::move(part));
            }
            parallelFor(shapeParts.size(), threads, [&](size_t i) { makePortalPart(scene, graph, shapeParts[i], frontCells); });
        }
        json shapeMissList = json::array();
        TriangleGrid rayGrid;  // the bake's back-face rays, compared with the renderer's back share per point
        {
            double lo[3], hi[3];
            for (int k = 0; k < 3; ++k) {
                lo[k] = graph.origin[k];
                hi[k] = graph.origin[k] + (k == 0 ? graph.nx : k == 1 ? graph.ny : graph.nz) * graph.voxel;
            }
            rayGrid.build(scene, lo, hi, 256.0);
        }
        for (size_t pi = 0; pi < points.size(); ++pi) {
            const D3 point = points[pi];
            RenderStats st;
            const auto bits = truth(point, st);
            const double backShare = double(st.backPixels) / double(std::max<uint64_t>(1, st.pixels));
            if (backShare > 0.10) {
                ++insidePoints;
                if (pointStats.size() < 400) {
                    double closest = 1e30;
                    const double rays = rayGrid.backShare(scene, point, 1e9, &closest);
                    pointStats.push_back({{"point", {point.x, point.y, point.z}}, {"back_share", backShare}, {"inside", true},
                                          {"ray_back_share", rays}, {"ray_nearest", closest}});
                }
                continue;
            }
            std::vector<char> seenTruth(objs.size(), 0), seenPortal(objs.size(), 0);
            for (size_t k = 0; k < objs.size(); ++k)
                for (const int m : objs[k].members) if (bits[m] & ruleMask) { seenTruth[k] = 1; break; }
            const auto q0 = std::chrono::steady_clock::now();
            bool anyFallback = false;
            std::vector<PortalReach> faceReach;  // kept for the diagnostic
            std::vector<PortalReach> leakReach;  // kept for the leak diagnostic
            std::vector<std::pair<int, int>> trigger(objs.size(), {-1, -1});  // face, cell that made the chunk visible
            std::vector<char> shapeSeen;
            int faceIndex = -1;
            const bool traceLeaks = int(pi) < leakPoints;
            for (const auto& [fwd, up] : cubeFaces()) {
                ++faceIndex;
                const Camera cam = makeCamera(point, cross(fwd, up), up, fwd, 1.0, 1.0, face, face, nearZ);
                bool fallback = false;
                size_t visits = 0;
                const auto t0 = std::chrono::steady_clock::now();
                const auto reach = traversePortals(graph, cam, useMask, fallback, visits);
                traverseMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                visitsTotal += visits;
                if (int(diagnoses.size()) < diagnose) faceReach.push_back(reach);
                if (traceLeaks) leakReach.push_back(reach);
                if (shapeMisses) {
                    shapeSeen.resize(shapeParts.size(), 0);
                    for (size_t i = 0; i < shapeParts.size(); ++i)
                        if (!shapeSeen[i] && (fallback || portalPartVisible(cam, reach, shapeParts[i]))) shapeSeen[i] = 1;
                }
                if (fallback) { anyFallback = true; std::fill(seenPortal.begin(), seenPortal.end(), 1); break; }
                for (size_t k = 0; k < objs.size(); ++k) {
                    if (seenPortal[k] || objs[k].members.empty()) continue;
                    for (const auto& part : objs[k].parts) {
                        int via = -1;
                        if (!portalPartVisible(cam, reach, part, &via)) continue;
                        seenPortal[k] = 1;
                        if (via >= 0) trigger[k] = {faceIndex, via};
                        break;
                    }
                }
            }
            queryMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count();
            fallbacks += anyFallback;
            bool any = false;
            for (size_t k = 0; k < objs.size(); ++k) {
                truthVisible += seenTruth[k];
                portalVisible += seenPortal[k];
                if (seenTruth[k] && !seenPortal[k]) {
                    ++missed;
                    any = true;
                    if (misses.size() < 40) misses.push_back({{"point", {point.x, point.y, point.z}}, {"chunk", k}});
                    if (int(diagnoses.size()) < diagnose && faceReach.size() == 6) {
                        json dg = diagnoseMiss(point, k, faceReach);
                        diagnoseCounts[dg["reason"].get<std::string>()] = diagnoseCounts.value(dg["reason"].get<std::string>(), 0) + 1;
                        diagnoses.push_back(std::move(dg));
                    }
                }
            }
            pointsWithMiss += any;
            if (shapeMisses && shapeSeen.size() == shapeParts.size())
                for (size_t i = 0; i < shapeParts.size() && shapeMissList.size() < 300; ++i) {
                    const auto& sh = scene.shapes[shapeParts[i].shape];
                    if ((bits[shapeParts[i].shape] & ruleMask) && !shapeSeen[i])
                        shapeMissList.push_back({{"point", {point.x, point.y, point.z}}, {"shape", sh.path}, {"flags", sh.flags},
                                                 {"centre", {(sh.boxMin[0] + sh.boxMax[0]) / 2, (sh.boxMin[1] + sh.boxMax[1]) / 2, (sh.boxMin[2] + sh.boxMax[2]) / 2}},
                                                 {"cells", shapeParts[i].cells.size()}, {"always", shapeParts[i].always}});
                }
            if (pointStats.size() < 400) {
                size_t nTruth = 0, nPortal = 0, nMiss = 0;
                for (size_t k = 0; k < objs.size(); ++k) { nTruth += seenTruth[k]; nPortal += seenPortal[k]; nMiss += seenTruth[k] && !seenPortal[k]; }
                double closest = 1e30;
                const double rays = rayGrid.backShare(scene, point, 1e9, &closest);
                pointStats.push_back({{"point", {point.x, point.y, point.z}}, {"back_share", backShare}, {"truth", nTruth}, {"portals", nPortal},
                                      {"missed", nMiss}, {"ray_back_share", rays}, {"ray_nearest", closest}});
            }
            if (traceLeaks && leakReach.size() == 6) {
                // False positives: visible to the portals, not to the renderer. Walk back from the cell that made each
                // one visible to the camera's cell.
                const auto isAir = [&](int c) { return bool(graph.airBrick[graph.cells[c].brick]); };
                for (size_t k = 0; k < objs.size(); ++k) {
                    if (!seenPortal[k] || seenTruth[k] || trigger[k].first < 0) continue;
                    const auto& reach = leakReach[trigger[k].first];
                    int c = trigger[k].second, length = 0, airInChain = 0;
                    double smallest = 1e30;
                    while (c >= 0 && length < 100000) {
                        airInChain += isAir(c);
                        const int portal = reach.parentPortal[c];
                        if (portal >= 0) {
                            const auto& pt = graph.portals[portal];
                            double area = 1;
                            for (int a = 0; a < 3; ++a) if (pt.hi[a] > pt.lo[a]) area *= pt.hi[a] - pt.lo[a];
                            smallest = std::min(smallest, area);
                        }
                        c = reach.parent[c];
                        ++length;
                    }
                    ++leakTotal;
                    leakTriggerAir += isAir(trigger[k].second);
                    leakChainAir += airInChain > 0;
                    leakChainLength += length;
                    const int bucket = smallest <= 48.0 * 48.0 ? 0 : smallest <= 96.0 * 96.0 ? 1 : smallest <= 256.0 * 256.0 ? 2 : 3;
                    ++leakSmallest[bucket];
                    if (leakExamples.size() < 30)
                        leakExamples.push_back({{"point", {point.x, point.y, point.z}}, {"chunk", k}, {"face", trigger[k].first},
                                                {"trigger_air", isAir(trigger[k].second)}, {"chain", length}, {"air_in_chain", airInChain},
                                                {"smallest_portal_area", smallest}});
                }
            }
        }
        const size_t used = points.size() - insidePoints;
        out["portals"] = {{"graph", graphStats}, {"points", points.size()}, {"inside_points", insidePoints}, {"fallback_points", fallbacks},
                          {"chunks", objs.size()}, {"object_parts", partCount}, {"member_boxes", memberBoxes}, {"front_cells", frontCells},
                          {"mask", useMask},
                          {"mean_visible_truth", used ? double(truthVisible) / used : 0.0},
                          {"mean_visible_portals", used ? double(portalVisible) / used : 0.0},
                          {"missed_chunk_points", missed}, {"points_with_miss", pointsWithMiss},
                          {"mean_cell_visits_per_point", used ? double(visitsTotal) / used : 0.0},
                          {"mean_query_ms_per_point_6_faces", used ? queryMs / used : 0.0},
                          {"mean_traverse_ms_per_point_6_faces", used ? traverseMs / used : 0.0}, {"misses", misses},
                          {"point_stats", pointStats}, {"shape_misses", shapeMissList}};
        if (diagnose > 0) {
            out["portals"]["diagnoses"] = diagnoses;
            out["portals"]["diagnose_counts"] = diagnoseCounts;
        }
        if (leakPoints > 0)
            out["portals"]["leaks"] = {{"points", leakPoints}, {"false_positives", leakTotal}, {"trigger_in_air_box", leakTriggerAir},
                                       {"chain_through_air_box", leakChainAir},
                                       {"mean_chain", leakTotal ? double(leakChainLength) / leakTotal : 0.0},
                                       {"smallest_portal_le48", leakSmallest[0]}, {"smallest_portal_le96", leakSmallest[1]},
                                       {"smallest_portal_le256", leakSmallest[2]}, {"smallest_portal_larger", leakSmallest[3]},
                                       {"examples", leakExamples}};
        std::cerr << "portals done\n";
    }

    // Views and render tasks.
    std::vector<ViewSpec> views;
    for (const auto& v : request.at("views")) views.push_back(viewSpec(v));
    const auto modes = request.value("occluder_modes", json::array({"all_opaque"}));

    struct MainTask { size_t view; json frame; std::string mode; std::vector<uint8_t> bits; RenderStats stats; double seconds = 0; };
    std::vector<MainTask> mainTasks;
    for (size_t v = 0; v < views.size(); ++v)
        for (const auto& frame : request.value("frames", json::array()))
            for (const auto& mode : modes) mainTasks.push_back({v, frame, mode.get<std::string>(), {}, {}, 0});

    struct Point { D3 offset; std::vector<double> sizes; };
    std::vector<Point> points;
    const auto regions = request.value("regions", json::object());
    if (!regions.empty()) {
        const int grid = regions.at("grid").get<int>();
        require(grid >= 2 && grid <= 9, "Region grid must be 2..9");
        std::map<std::array<long long, 3>, size_t> seen;
        for (const auto& sizeJson : regions.at("sizes")) {
            const double size = sizeJson.get<double>();
            for (int i = 0; i < grid; ++i)
                for (int j = 0; j < grid; ++j)
                    for (int k = 0; k < grid; ++k) {
                        const D3 o{-size / 2 + size * i / (grid - 1), -size / 2 + size * j / (grid - 1), -size / 2 + size * k / (grid - 1)};
                        const std::array<long long, 3> key{std::llround(o.x * 1000), std::llround(o.y * 1000), std::llround(o.z * 1000)};
                        auto [it, inserted] = seen.emplace(key, points.size());
                        if (inserted) points.push_back({o, {}});
                        points[it->second].sizes.push_back(size);
                    }
        }
    }
    const int faceSize = regions.value("face_size", 512);
    struct RegionTask { size_t view; std::string mode; size_t point; std::vector<uint8_t> bits; RenderStats stats; };
    std::vector<RegionTask> regionTasks;
    for (size_t v = 0; v < views.size(); ++v)
        for (const auto& mode : modes)
            for (size_t p = 0; p < points.size(); ++p) regionTasks.push_back({v, mode.get<std::string>(), p, {}, {}});

    const auto debugRenders = request.value("debug_renders", json::array());
    auto findView = [&](const std::string& name) -> const ViewSpec& {
        for (const auto& v : views)
            if (v.name == name) return v;
        throw std::runtime_error("Unknown view " + name);
    };
    auto frameCamera = [&](const ViewSpec& v, const json& frame) {
        const double fov = frame.at("fov").get<double>();
        const int w = frame.at("width").get<int>(), h = frame.at("height").get<int>();
        require(fov > 1 && fov < 179 && w > 0 && h > 0 && w <= 8192 && h <= 8192, "Invalid frame");
        const double tanX = std::tan(fov * 0.5 * 3.14159265358979323846 / 180.0);
        return makeCamera(v.pos, v.right, v.up, v.fwd, tanX, tanX * h / w, w, h, nearZ);
    };

    const size_t total = mainTasks.size() + regionTasks.size() + debugRenders.size();
    std::atomic<size_t> done{0};
    std::mutex logMutex;
    parallelFor(total, threads, [&](size_t i) {
        if (i < mainTasks.size()) {
            auto& t = mainTasks[i];
            const auto start = Clock::now();
            RenderOptions o;
            o.occluderMask = occluderMask(t.mode);
            o.eps = eps;
            t.bits = renderView(scene, frameCamera(views[t.view], t.frame), o, t.stats);
            t.seconds = secondsSince(start);
        } else if (i < mainTasks.size() + regionTasks.size()) {
            auto& t = regionTasks[i - mainTasks.size()];
            RenderOptions o;
            o.occluderMask = occluderMask(t.mode);
            o.eps = eps;
            o.validity = true;
            t.bits = renderCube(scene, views[t.view].pos + points[t.point].offset, faceSize, nearZ, o, t.stats);
        } else {
            const auto& d = debugRenders[i - mainTasks.size() - regionTasks.size()];
            debugRender(scene, frameCamera(findView(d.at("view").get<std::string>()), d), pathOf(d.at("file").get<std::string>()));
        }
        const size_t n = ++done;
        if (n % 25 == 0 || n == total) {
            std::lock_guard<std::mutex> lock(logMutex);
            std::cerr << "renders " << n << "/" << total << ", " << secondsSince(started) << " s\n";
        }
    });

    out["renders"] = json::array();
    for (const auto& t : mainTasks)
        out["renders"].push_back({{"view", views[t.view].name}, {"fov", t.frame.at("fov")}, {"width", t.frame.at("width")},
                                  {"height", t.frame.at("height")}, {"occluders", t.mode},
                                  {"shapes_in_frustum", t.stats.shapesInFrustum}, {"seconds", t.seconds},
                                  {"bits", hexBits(t.bits)}});
    out["regions"] = json::array();
    for (size_t v = 0; v < views.size(); ++v)
        for (const auto& mode : modes) {
            json pts = json::array();
            for (const auto& t : regionTasks) {
                if (t.view != v || t.mode != mode.get<std::string>()) continue;
                const auto& p = points[t.point];
                const double pixels = double(std::max<uint64_t>(1, t.stats.pixels));
                pts.push_back({{"offset", {p.offset.x, p.offset.y, p.offset.z}}, {"sizes", p.sizes},
                               {"back_fraction", t.stats.backPixels / pixels}, {"empty_fraction", t.stats.emptyPixels / pixels},
                               {"bits", hexBits(t.bits)}});
            }
            if (!pts.empty())
                out["regions"].push_back({{"view", views[v].name}, {"occluders", mode}, {"face_size", faceSize},
                                          {"grid", regions.value("grid", 0)}, {"points", std::move(pts)}});
        }

    out["probes"] = json::array();
    for (const auto& v : views) {
        const auto down = raycast(scene, v.pos, {0, 0, -1});
        const auto ahead = raycast(scene, v.pos, normalized(v.fwd));
        out["probes"].push_back({{"view", v.name}, {"down", {{"shape", down.first}, {"distance", down.second}}},
                                 {"forward", {{"shape", ahead.first}, {"distance", ahead.second}}}});
    }
    out["settings"] = {{"near", nearZ}, {"depth_epsilon", eps}, {"threads", threads}, {"face_size", faceSize}};
    out["seconds"] = secondsSince(started);
    return out;
}

// ---------------------------------------------------------------------------------------------
// Self-test with synthetic geometry

struct Builder {
    Scene scene;
    uint32_t add(const std::vector<D3>& v, const std::vector<std::array<uint32_t, 3>>& t, uint8_t flags, double radius = -1) {
        Shape s;
        s.flags = flags;
        s.firstVert = static_cast<uint32_t>(scene.verts.size() / 3);
        s.numVerts = static_cast<uint32_t>(v.size());
        D3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
        for (const auto& p : v) {
            scene.verts.insert(scene.verts.end(), {float(p.x), float(p.y), float(p.z)});
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
        }
        const D3 c = (lo + hi) * 0.5;
        double r = 0;
        for (const auto& p : v) r = std::max(r, length(p - c));
        s.sphere[0] = float(c.x); s.sphere[1] = float(c.y); s.sphere[2] = float(c.z);
        s.sphere[3] = float(radius > 0 ? radius : r);
        std::copy(s.sphere, s.sphere + 4, s.cull);
        s.boxMin[0] = float(lo.x); s.boxMin[1] = float(lo.y); s.boxMin[2] = float(lo.z);
        s.boxMax[0] = float(hi.x); s.boxMax[1] = float(hi.y); s.boxMax[2] = float(hi.z);
        s.firstTri = static_cast<uint32_t>(scene.tris.size() / 3);
        s.numTris = static_cast<uint32_t>(t.size());
        for (const auto& tri : t)
            for (uint32_t k : tri) scene.tris.push_back(s.firstVert + k);
        scene.shapes.push_back(s);
        return static_cast<uint32_t>(scene.shapes.size() - 1);
    }
    // Quad c +- u +- v; its front side is along u x v.
    uint32_t quad(D3 c, D3 u, D3 v, uint8_t flags, double radius = -1) {
        return add({c - u - v, c + u - v, c + u + v, c - u + v}, {{{0, 1, 2}}, {{0, 2, 3}}}, flags, radius);
    }
    uint32_t box(D3 c, D3 h, uint8_t flags) {
        std::vector<D3> v;
        for (int i = 0; i < 8; ++i) v.push_back({c.x + (i & 1 ? h.x : -h.x), c.y + (i & 2 ? h.y : -h.y), c.z + (i & 4 ? h.z : -h.z)});
        // Outward counter-clockwise faces.
        return add(v, {{{0, 2, 3}}, {{0, 3, 1}}, {{4, 5, 7}}, {{4, 7, 6}}, {{0, 1, 5}}, {{0, 5, 4}},
                       {{2, 6, 7}}, {{2, 7, 3}}, {{0, 4, 6}}, {{0, 6, 2}}, {{1, 3, 7}}, {{1, 7, 5}}},
                   flags);
    }
};

void selfTest(const fs::path& dir) {
    require(!fs::exists(dir), "Self-test needs a fresh directory");
    fs::create_directories(dir);
    const uint8_t opaque = SF_OCCLUDER | SF_STATIC | SF_LIGHTING;
    const uint8_t candidateOnly = SF_STATIC | SF_LIGHTING;  // e.g. alpha-tested: never an occluder
    // Camera at the origin looking along +Y, 90 x 90 degrees, 256 x 256.
    const Camera cam = makeCamera({0, 0, 0}, {1, 0, 0}, {0, 0, 1}, {0, 1, 0}, 1.0, 1.0, 256, 256, 15.0);
    auto render = [&](const Scene& s, uint8_t mask = SF_OCCLUDER) {
        RenderOptions o;
        o.occluderMask = mask;
        RenderStats st;
        return renderView(s, cam, o, st);
    };
    {
        Builder b;
        // Box faces must be outward with the counter-clockwise convention.
        const uint32_t probe = b.box({0, 300, 0}, {20, 20, 20}, opaque);
        size_t agree = 0;
        for (uint32_t k = 0; k < b.scene.shapes[probe].numTris; ++k) {
            const uint32_t* t = &b.scene.tris[3 * k];
            const D3 p0 = d3(&b.scene.verts[3 * t[0]]), p1 = d3(&b.scene.verts[3 * t[1]]), p2 = d3(&b.scene.verts[3 * t[2]]);
            const D3 centroid = (p0 + p1 + p2) * (1.0 / 3);
            agree += dot(cross(p1 - p0, p2 - p0), centroid - D3{0, 300, 0}) > 0;
        }
        require(agree == 12, "Self-test box winding is not outward");
    }
    {
        Builder b;
        const uint32_t wall = b.quad({0, 100, 0}, {50, 0, 0}, {0, 0, 50}, opaque);       // faces -Y (camera)
        const uint32_t hidden = b.box({0, 300, 0}, {20, 20, 20}, opaque);
        const uint32_t partial = b.box({150, 300, 0}, {40, 40, 40}, opaque);
        const uint32_t edge = b.box({300, 300, 0}, {20, 20, 20}, candidateOnly);         // crosses the right plane
        const uint32_t outside = b.quad({400, 300, 0}, {20, 0, 0}, {0, 0, 20}, candidateOnly, 200.0);
        const uint32_t tinyFree = b.quad({0, 5000, 3000}, {0.5, 0, 0}, {0, 0, 0.5}, candidateOnly);
        const uint32_t tinyHidden = b.quad({0, 5000, 0}, {0.5, 0, 0}, {0, 0, 0.5}, candidateOnly);
        const uint32_t floor = b.quad({0, 0, -50}, {10000, 0, 0}, {0, 10000, 0}, candidateOnly);  // faces +Z, crosses near plane
        const auto bits = render(b.scene);
        require(bits[wall] & B_VIS_FRONT, "Wall must be visible");
        require(!(bits[hidden] & (B_VIS_ANY | B_SUBPIXEL)) && (bits[hidden] & B_COVERED), "Box behind the wall must be occluded");
        require(bits[partial] & B_VIS_FRONT, "Partially covered box must be visible");
        require((bits[edge] & B_VIS_FRONT) && (bits[edge] & B_IN_VIEW), "Box crossing the frustum edge must be visible");
        require(cam.sphereVisible(b.scene.shapes[outside].sphere) && !(bits[outside] & (B_IN_VIEW | B_VIS_ANY)),
                "Bounds-only shape must be in the frustum set but not in view");
        require((bits[tinyFree] & B_SUBPIXEL) && (bits[tinyFree] & B_SUBPIXEL_PASS) && !(bits[tinyFree] & B_COVERED),
                "Unoccluded sub-pixel object must be flagged and pass its probe");
        require((bits[tinyHidden] & B_SUBPIXEL) && !(bits[tinyHidden] & B_SUBPIXEL_PASS), "Occluded sub-pixel object must fail its probe");
        require(bits[floor] & B_VIS_FRONT, "Near-clipped floor must be visible");
        // Back faces never occlude; two-sided geometry does.
        Builder flipped = b;
        auto& w = flipped.scene.shapes[wall];
        std::swap(flipped.scene.tris[3 * size_t(w.firstTri) + 1], flipped.scene.tris[3 * size_t(w.firstTri) + 2]);
        std::swap(flipped.scene.tris[3 * size_t(w.firstTri) + 4], flipped.scene.tris[3 * size_t(w.firstTri) + 5]);
        const auto backBits = render(flipped.scene);
        require((backBits[hidden] & B_VIS_FRONT) && (backBits[wall] & B_VIS_ANY) && !(backBits[wall] & B_VIS_FRONT),
                "A culled back face must not occlude, and is visible only under the any-facing rule");
        w.flags |= SF_DOUBLE_SIDED;
        const auto twoSided = render(flipped.scene);
        require(!(twoSided[hidden] & B_VIS_ANY) && (twoSided[wall] & B_VIS_FRONT), "Two-sided wall must occlude");
        // Static-only occluders: a non-static wall no longer hides the box.
        b.scene.shapes[wall].flags &= static_cast<uint8_t>(~SF_STATIC);
        const auto staticOnly = render(b.scene, SF_OCCLUDER | SF_STATIC);
        require(staticOnly[hidden] & B_VIS_FRONT, "Static-only mode must ignore non-static occluders");
    }
    {
        // Near-plane clipping: a floor below the camera covers the lower half of the image.
        Builder b;
        b.quad({0, 0, -50}, {10000, 0, 0}, {0, 10000, 0}, opaque);
        Target t(cam.width, cam.height, false);
        RenderOptions o;
        drawOccluders(b.scene, cam, {0}, o, t);
        size_t lower = 0, upper = 0;
        for (int y = 0; y < cam.height; ++y)
            for (int x = 0; x < cam.width; ++x)
                if (t.depth[size_t(y) * cam.width + x] > 0) (y >= cam.height / 2 ? lower : upper)++;
        require(lower >= size_t(cam.width) * (cam.height / 2 - 2) && upper <= size_t(cam.width) * 2,
                "Near-clipped floor must cover the lower half only");
    }
    {
        // Cube map: one box per axis direction, each visible from the centre.
        Builder b;
        std::vector<uint32_t> boxes;
        for (const auto& [fwd, up] : cubeFaces()) boxes.push_back(b.box(fwd * 500.0, {20, 20, 20}, opaque));
        RenderOptions o;
        o.validity = true;
        RenderStats st;
        const auto bits = renderCube(b.scene, {0, 0, 0}, 128, 15.0, o, st);
        for (uint32_t i : boxes) require(bits[i] & B_VIS_FRONT, "Cube map missed a direction");
        require(st.backPixels == 0 && st.emptyPixels > 0, "Validity counters wrong outside geometry");
        // Inside a closed box every direction sees its back faces.
        Builder inside;
        inside.box({0, 0, 0}, {100, 100, 100}, opaque);
        RenderStats st2;
        renderCube(inside.scene, {0, 0, 0}, 64, 15.0, o, st2);
        require(st2.backPixels == st2.pixels, "A point inside closed geometry must see only back faces");
    }
    {
        // NIF loader: hidden nodes, editor markers and alpha-tested shapes; reference transform.
        NifFile fixture;
        fixture.Create(NiVersion::getSSE());
        std::vector<Vector3> v{{0, 0, 0}, {2, 0, 0}, {0, 2, 0}}, normals(3, Vector3{0, 0, 1});
        std::vector<Vector2> uv{{0, 0}, {1, 0}, {0, 1}};
        std::vector<Triangle> t{{0, 1, 2}};
        auto* visible = fixture.CreateShapeFromData("Visible", &v, &t, &uv, &normals);
        auto* hiddenShape = fixture.CreateShapeFromData("HiddenChild", &v, &t, &uv, &normals);
        auto* marker = fixture.CreateShapeFromData("MarkerChild", &v, &t, &uv, &normals);
        auto* tested = fixture.CreateShapeFromData("AlphaTested", &v, &t, &uv, &normals);
        require(visible && hiddenShape && marker && tested, "Fixture shapes missing");
        auto* hiddenNode = fixture.AddNode("Hidden", MatTransform{});
        hiddenNode->flags |= 1;
        fixture.SetParentNode(hiddenShape, hiddenNode);
        fixture.SetParentNode(marker, fixture.AddNode("EditorMarker", MatTransform{}));
        auto alpha = std::make_unique<NiAlphaProperty>();
        alpha->flags = 0x200 | 0xEC;  // alpha test, no blending
        fixture.AssignAlphaProperty(tested, std::move(alpha));
        const fs::path file = dir / "fixture.nif";
        require(fixture.Save(file) == 0, "Fixture save failed");
        const Model model = loadModel(file);
        require(model.ok && model.shapes.size() == 2, "Loader must skip hidden and editor-marker subtrees");
        std::map<std::string, uint8_t> byPath;
        for (const auto& s : model.shapes) byPath[s.path] = s.flags;
        require(byPath.count("Visible") && (byPath["Visible"] & SF_OCCLUDER), "Opaque shape must occlude");
        require(byPath.count("AlphaTested") && !(byPath["AlphaTested"] & SF_OCCLUDER), "Alpha-tested shape must not occlude");
        require(model.windingAgree == 2 && model.windingDisagree == 0, "Winding statistic wrong");
        // Request paths are UTF-8 (review B3): a model in a folder outside ASCII loads through the request's text.
        const fs::path unicodeDir = dir / fs::path(u8"Cache \u00e9 \u0418\u0433\u0440\u044b");
        fs::create_directories(unicodeDir);
        fs::copy_file(file, unicodeDir / "fixture.nif");
        const auto named = json::parse(json{{"file", utf8(unicodeDir / "fixture.nif")}}.dump());
        require(loadModel(pathOf(named.at("file").get<std::string>())).shapes.size() == 2, "A model in a non-ASCII folder did not load");
        Scene s;
        const json inst = {{"position", {100, 100, 100}}, {"rotation", {0, 0, 1.57079632679}}, {"scale", 2}};
        addInstance(s, model, 0, referenceTransform(inst), true);
        // Positive Skyrim Z rotation is clockwise (same check as the baker's self-test).
        const float* p = &s.verts[3 * 1];
        require(std::abs(p[0] - 100) < 1e-3 && std::abs(p[1] - 96) < 1e-3 && std::abs(p[2] - 100) < 1e-3,
                "Reference transform convention differs from the baker");
        require((s.shapes[0].flags & SF_STATIC) && s.shapes[0].sphere[3] > 0, "Instance flags or bounds missing");
    }
    {
        // Previs bake: view cell [-50, 50]^3 with one sample point at its centre. A wall at y = 200
        // (facing the cell) hides chunk 1 (y = 1500, beyond the margin; large enough to cover
        // pixels, so the sub-pixel rule does not keep it) but not chunk 0 in front of it; chunk 2
        // is behind the wall yet within the margin, so it stays visible.
        Builder b;
        const uint32_t wall = b.quad({0, 200, 0}, {4000, 0, 0}, {0, 0, 4000}, opaque);
        const uint32_t frontBox = b.box({0, 100, 0}, {20, 20, 20}, opaque);
        const uint32_t farBox = b.box({0, 1500, 0}, {100, 100, 100}, opaque);
        const uint32_t marginBox = b.box({0, 400, 0}, {20, 20, 20}, opaque);
        PvsBake bake;
        bake.chunkOf.assign(b.scene.shapes.size(), -1);
        bake.chunkOf[frontBox] = 0;
        bake.chunkOf[farBox] = 1;
        bake.chunkOf[marginBox] = 2;
        for (const uint32_t s : {frontBox, farBox, marginBox}) {
            const auto& sh = b.scene.shapes[s];
            bake.spheres.push_back({sh.sphere[0], sh.sphere[1], sh.sphere[2], sh.sphere[3]});
        }
        bake.points = {{0.5, 0.5, 0.5}};
        bake.face = 64;
        bake.margin = 500;
        const auto r = bakeViewCell(b.scene, bake, {-50, -50, -50}, 100);
        require(!r.allInside && r.bits.size() == 1, "Previs bake: wrong validity or size");
        require((r.bits[0] & 1) && !(r.bits[0] & 2) && (r.bits[0] & 4) && r.visible == 2,
                "Previs bake must keep the front chunk and the margin chunk, and cull the hidden chunk");
        bake.margin = 0;
        const auto tight = bakeViewCell(b.scene, bake, {-50, -50, -50}, 100);
        require((tight.bits[0] & 1) && !(tight.bits[0] & 6) && tight.seen == 1, "Without a margin both hidden chunks must be culled");
        // A shadow light behind the wall that reaches the (visible) wall keeps the hidden chunk in
        // its sphere; a light that reaches nothing visible keeps nothing.
        bake.shadowLights = {{0, 1500, 300, 1500}};
        const auto shadowed = bakeViewCell(b.scene, bake, {-50, -50, -50}, 100);
        require((shadowed.bits[0] & 2) && shadowed.shadowLights == 1, "A reaching shadow light must keep the chunks it covers");
        bake.shadowLights = {{0, 1500, 6000, 1000}};
        const auto unreached = bakeViewCell(b.scene, bake, {-50, -50, -50}, 100);
        require(!(unreached.bits[0] & 6) && unreached.shadowLights == 0, "A light that reaches nothing visible keeps nothing");
        // The tile-depth early-out must not change any depth-probe result.
        bake.shadowLights.clear();
        bake.ruleMask = B_VIS_ANY | B_SUBPIXEL_PASS;
        for (const double margin : {0.0, 500.0}) {
            bake.margin = margin;
            bake.skipOccluded = true;
            const auto fast = bakeViewCell(b.scene, bake, {-50, -50, -50}, 100);
            bake.skipOccluded = false;
            const auto full = bakeViewCell(b.scene, bake, {-50, -50, -50}, 100);
            require(fast.bits == full.bits && fast.seen == full.seen && (fast.bits[0] & 1) && !(fast.bits[0] & 2),
                    "Tile-depth early-out changed a depth-probe result");
        }
#ifdef _WIN32
        // The GPU cube renderer (on WARP) gives the CPU's depth-probe results on this scene: per cell, and per shape every
        // shape the CPU sees (its 3 x 3 depth test and SUBPIXEL_PASS may only add), with the same validity pixel counts.
        {
            GpuCube gpu(b.scene, bake.face, true);
            const CubeRender render = [&](D3 point, RenderStats& st) { return gpu.cube(point, bake.nearZ, bake.eps, st); };
            for (const double margin : {0.0, 500.0}) {
                bake.margin = margin;
                bake.skipOccluded = true;
                const auto cpu = bakeViewCell(b.scene, bake, {-50, -50, -50}, 100);
                const auto onGpu = bakeViewCell(b.scene, bake, {-50, -50, -50}, 100, nullptr, &render);
                if (onGpu.bits != cpu.bits || onGpu.seen != cpu.seen || onGpu.insidePoints != cpu.insidePoints) {
                    RenderOptions d;
                    d.occluderMask = SF_OCCLUDER;
                    d.eps = bake.eps;
                    d.validity = true;
                    d.skipOccluded = true;
                    RenderStats dc, dg;
                    const auto cb = renderCube(b.scene, {0, 0, 0}, bake.face, bake.nearZ, d, dc);
                    const auto gb = gpu.cube({0, 0, 0}, bake.nearZ, bake.eps, dg);
                    std::cout << "DEBUG margin " << margin << ": cell bits cpu " << int(cpu.bits[0]) << " gpu " << int(onGpu.bits[0])
                              << ", seen " << cpu.seen << "/" << onGpu.seen << ", inside " << cpu.insidePoints << "/" << onGpu.insidePoints
                              << "; back " << dc.backPixels << "/" << dg.backPixels << ", empty " << dc.emptyPixels << "/" << dg.emptyPixels
                              << " of " << dc.pixels << "/" << dg.pixels << "\n";
                    for (size_t i = 0; i < cb.size(); ++i)
                        std::cout << "DEBUG shape " << i << " flags " << int(b.scene.shapes[i].flags) << ": cpu " << int(cb[i]) << " gpu " << int(gb[i]) << "\n";
                }
                require(onGpu.bits == cpu.bits && onGpu.seen == cpu.seen && onGpu.insidePoints == cpu.insidePoints,
                        "GPU previs differs from the CPU on the wall scene");
            }
            RenderOptions o;
            o.occluderMask = SF_OCCLUDER;
            o.eps = bake.eps;
            o.validity = true;
            o.skipOccluded = true;
            RenderStats cs, gs;
            const auto cpuBits = renderCube(b.scene, {0, 0, 0}, bake.face, bake.nearZ, o, cs);
            const auto gpuBits = gpu.cube({0, 0, 0}, bake.nearZ, bake.eps, gs);
            for (size_t i = 0; i < cpuBits.size(); ++i) {
                require(!(cpuBits[i] & B_VIS_ANY) || (gpuBits[i] & B_VIS_ANY), "GPU previs lost a shape the CPU sees");
                require(!(cpuBits[i] & B_SUBPIXEL_PASS) || (gpuBits[i] & (B_VIS_ANY | B_SUBPIXEL_PASS)),
                        "GPU previs lost a sub-pixel pass");
            }
            std::cout << "INFO GPU previs on WARP: back pixels " << gs.backPixels << " (CPU " << cs.backPixels << "), empty "
                      << gs.emptyPixels << " (CPU " << cs.emptyPixels << ") of " << gs.pixels << "\n";
            require(gs.pixels == cs.pixels && gs.emptyPixels == cs.emptyPixels &&
                        std::abs(double(gs.backPixels) - double(cs.backPixels)) <= 0.01 * double(cs.pixels),
                    "GPU previs: validity counts differ from the CPU");
        }
#endif
        (void)wall;
        require(base64({0xFF}) == "/w==" && base64({1, 2, 3}) == "AQID", "Base64 encoding wrong");
    }
    {
        // Terrain: a ridge between the camera and a box hides it; a sheet seen from below (its back
        // faces) does not; a quad takes its lower diagonal.
        json instances = json::array();
        Builder b;
        std::vector<double> ridge;
        for (int j = 0; j < 5; ++j)
            for (int i = 0; i < 5; ++i) ridge.push_back(j == 2 ? 200.0 : -100.0);
        const uint32_t box = b.box({0, 700, 0}, {20, 20, 20}, opaque);
        addTerrain(b.scene, instances, {{"land", 1}, {"origin", {-200, 100}}, {"step", 100}, {"side", 5}, {"heights", ridge}});
        require(instances.size() == 1 && b.scene.shapes.back().numTris == 32 && (b.scene.shapes.back().flags & SF_OCCLUDER),
                "Terrain shape wrong");
        require(!(render(b.scene)[box] & B_VIS_ANY), "A terrain ridge must hide the box behind it");
        Builder below;
        const uint32_t high = below.box({0, 700, 300}, {20, 20, 20}, opaque);
        addTerrain(below.scene, instances, {{"land", 2}, {"origin", {-400, 100}}, {"step", 100}, {"side", 9},
                                            {"heights", std::vector<double>(81, 50.0)}});
        require(render(below.scene)[high] & B_VIS_FRONT, "Terrain seen from below must not occlude");
        Builder saddle;
        addTerrain(saddle.scene, instances, {{"land", 3}, {"origin", {0, 0}}, {"step", 100}, {"side", 2},
                                             {"heights", {0.0, 100.0, 100.0, 0.0}}});
        const std::set<uint32_t> first{saddle.scene.tris[0], saddle.scene.tris[1], saddle.scene.tris[2]};
        require(first == std::set<uint32_t>{0, 1, 3}, "Terrain quad must use its lower diagonal");
    }
    {
        // Previs schema 2 (bakeCells): view cells over a 512 x 512 floor around the origin (four columns of 256, two layers
        // for eye heights 30..260). A wall at y = 600 faces them, from x = -4000 to x = 300.
        //  - far: behind the wall from every sample: hidden from every view cell;
        //  - peek: seen past the wall's end from the x = 256 corners only: hidden from the x < 0 view cells, kept by the others;
        //  - near: behind the wall but within 512 units of every view cell: never hidden.
        Builder b;
        b.quad({-1850, 600, 100}, {2150, 0, 0}, {0, 0, 4000}, opaque);  // front side towards -y
        const uint32_t far = b.box({-1000, 2000, 0}, {50, 50, 50}, opaque);
        const uint32_t peek = b.box({500, 3000, 0}, {50, 50, 50}, opaque);
        const uint32_t nearBox = b.box({-1000, 700, 0}, {40, 40, 40}, opaque);
        std::vector<CellTarget> targets(3);
        const uint32_t members[3] = {far, peek, nearBox};
        for (int k = 0; k < 3; ++k) {
            const auto& sh = b.scene.shapes[members[k]];
            targets[size_t(k)].shapes = {members[k]};
            targets[size_t(k)].boxes = {{sh.boxMin[0], sh.boxMin[1], sh.boxMin[2], sh.boxMax[0], sh.boxMax[1], sh.boxMax[2]}};
        }
        std::vector<WalkTri> walk = {{-256, -256, 256, 256, 0, 0, 0.5 * 512 * 512}, {-256, -256, 256, 256, 0, 0, 0.5 * 512 * 512}};
        CellsParams p;
        p.threads = 2;
        std::vector<uint32_t> occluders;
        for (uint32_t i = 0; i < b.scene.shapes.size(); ++i) occluders.push_back(i);
        const LandField noLand;
        const auto cpu = bakeCells(b.scene, targets, walk, noLand, {}, p, cpuCellRenderer(b.scene, occluders, targets, p));
        require(cpu.grid.columnsX == 2 && cpu.grid.columnsY == 2 && cpu.slots.size() == 8, "Previs cells: wrong view cell grid");
        require(cpu.stats.at("view_cells_without_samples").get<uint64_t>() == 0, "Previs cells: a view cell lost its samples");
        const auto bit = [&](const CellsBake& r, size_t slot, uint32_t c) { return ((r.hidden[slot * r.words + c / 64] >> (c % 64)) & 1) != 0; };
        const auto expect = [&](const CellsBake& r, const char* who) {
            for (size_t s = 0; s < r.slots.size(); ++s) {
                const bool left = r.slots[s].lo[0] < 0;
                if (!bit(r, s, 0)) throw std::runtime_error(std::string(who) + ": the box behind the wall must be hidden from every view cell");
                if (bit(r, s, 1) != left) throw std::runtime_error(std::string(who) + ": the box seen past the wall's end from one corner must stay visible there only");
                if (bit(r, s, 2)) throw std::runtime_error(std::string(who) + ": a box within the near distance must never be hidden");
            }
        };
        expect(cpu, "Previs cells (CPU)");
        require(cpu.stats.at("check_restored").get<uint64_t>() == 0, "Previs cells: the ray check put back a chunk no ray can reach");
        // The ray check puts back a chunk a ray reaches: no wall, every chunk marked hidden.
        {
            Builder open;
            const uint32_t box = open.box({0, 2000, 100}, {50, 50, 50}, opaque);
            std::vector<CellTarget> one(1);
            one[0].shapes = {box};
            const auto& sh = open.scene.shapes[box];
            one[0].boxes = {{sh.boxMin[0], sh.boxMin[1], sh.boxMin[2], sh.boxMax[0], sh.boxMax[1], sh.boxMax[2]}};
            double lo[3] = {-1000, -1000, -1000}, hi[3] = {1000, 3000, 1000};
            TriangleGrid grid;
            grid.build(open.scene, lo, hi, 256.0);
            CellSlot slot;
            slot.lo[0] = 0; slot.lo[1] = 0; slot.lo[2] = 0; slot.hi[0] = 256; slot.hi[1] = 256; slot.hi[2] = 256;
            std::vector<uint64_t> hidden{1};
            const auto [pairs, restored] = checkCellRays(open.scene, grid, one, noLand, p, {slot}, hidden, 1);
            require(pairs == 1 && restored == 1 && hidden[0] == 0, "Previs cells: the ray check must put back a chunk in plain sight");
        }
#ifdef _WIN32
        {
            GpuCells gpu(b.scene, occluders, p.cube, true);
            std::vector<float> flat;
            std::vector<uint32_t> ranges;
            for (const auto& t : targets) {
                ranges.push_back(static_cast<uint32_t>(flat.size() / 8));
                ranges.push_back(static_cast<uint32_t>(t.boxes.size()));
                const auto pad = float(p.boxPad);
                for (const auto& bx : t.boxes) flat.insert(flat.end(), {bx[0] - pad, bx[1] - pad, bx[2] - pad, 0.f, bx[3] + pad, bx[4] + pad, bx[5] + pad, 0.f});
            }
            gpu.SetTargets(flat, ranges, float(p.depthMargin));
            const auto onGpu = bakeCells(b.scene, targets, walk, noLand, {}, p,
                                         [&](const std::vector<std::array<float, 3>>& eyes, const std::vector<uint32_t>& wanted, std::vector<uint64_t>& bits, uint32_t words) {
                                             gpu.Run(eyes, wanted, bits, words);
                                         });
            expect(onGpu, "Previs cells (GPU on WARP)");
            require(onGpu.hidden == cpu.hidden, "Previs cells: the GPU's sets differ from the CPU's");
            // The bake's default device is the hardware one: the same scene there gives the same sets. A machine without a
            // Direct3D 11 GPU skips this part.
            std::unique_ptr<GpuCells> hardware;
            try { hardware = std::make_unique<GpuCells>(b.scene, occluders, p.cube, false); } catch (const std::exception&) {}
            if (hardware) {
                hardware->SetTargets(flat, ranges, float(p.depthMargin));
                const auto onHardware = bakeCells(b.scene, targets, walk, noLand, {}, p,
                                                  [&](const std::vector<std::array<float, 3>>& eyes, const std::vector<uint32_t>& wanted, std::vector<uint64_t>& bits, uint32_t words) {
                                                      hardware->Run(eyes, wanted, bits, words);
                                                  });
                expect(onHardware, "Previs cells (GPU on hardware)");
                require(onHardware.hidden == cpu.hidden, "Previs cells: the hardware GPU's sets differ from the CPU's");
                std::cout << "INFO previs cells on the hardware GPU match the CPU\n";
            } else {
                std::cout << "INFO no hardware Direct3D 11 device; the hardware previs check was skipped\n";
            }
            // Every face direction: a wall facing the eye hides a box behind it; turned away, it hides nothing.
            for (int f = 0; f < 6; ++f) {
                const CubeFace& a = kCubeFaces[f];
                D3 axis{}, side1{}, side2{};
                (&axis.x)[a.forward] = a.sign;
                (&side1.x)[a.right] = 1;
                (&side2.x)[a.up] = 1;
                for (const bool facing : {true, false}) {
                    Builder s;
                    // Front side along u x v: towards the eye (-axis) when facing.
                    const D3 u = side1 * 400.0, v = side2 * 400.0;
                    const bool ccwTowardsEye = dot(cross(u, v), axis * -1.0) > 0;
                    s.quad(axis * 300.0, facing == ccwTowardsEye ? u : u * -1.0, v, opaque);
                    const uint32_t target = s.box(axis * 900.0, {40, 40, 40}, opaque);
                    std::vector<uint32_t> occ{0};
                    GpuCells g(s.scene, occ, p.cube, true);
                    const auto& sh = s.scene.shapes[target];
                    g.SetTargets({sh.boxMin[0], sh.boxMin[1], sh.boxMin[2], 0.f, sh.boxMax[0], sh.boxMax[1], sh.boxMax[2], 0.f}, {0, 1}, float(p.depthMargin));
                    std::vector<uint64_t> bits(1, 0);
                    g.Run({{0.f, 0.f, 0.f}}, {0}, bits, 1);
                    DepthCube c(p.cube);
                    const float eye[3] = {0, 0, 0};
                    c.Render(s.scene, occ, eye);
                    c.Finish();
                    const bool cpuHidden = c.BoxHidden(sh.boxMin, sh.boxMax, float(p.depthMargin));
                    if ((bits[0] & 1) != (facing ? 1u : 0u) || cpuHidden != facing)
                        throw std::runtime_error("Previs cells: face " + std::to_string(f) + (facing ? ": a facing wall must hide" : ": a wall turned away must not hide") +
                                                 " (GPU " + std::to_string(bits[0] & 1) + ", CPU " + std::to_string(cpuHidden) + ")");
                }
            }
        }
#endif
        // Erosion: a box wholly behind the wall on screen, but within the occluder shrink of its end (its outermost corner
        // projects 15 units inside the end at the wall's distance, about 6 pixels; the shrink is 32 units there), stays visible.
        {
            Builder s;
            s.quad({-150, 300, 0}, {250, 0, 0}, {0, 0, 400}, opaque);  // facing -y, x -400..100
            const uint32_t edge = s.box({-150, 700, 0}, {40, 40, 40}, opaque);
            const uint32_t past = s.box({243, 1040, 0}, {40, 40, 40}, opaque);  // corner (283, 1000) projects to x = 85 at y = 300
            {
                // Without the shrink the same box is hidden: the test is about erosion, not about a gap.
                CellCube sharp = p.cube;
                sharp.shrink = 0;
                DepthCube c(sharp);
                const float eye[3] = {0, 0, 0};
                const std::vector<uint32_t> occ{0};
                c.Render(s.scene, occ, eye);
                c.Finish();
                require(c.BoxHidden(s.scene.shapes[past].boxMin, s.scene.shapes[past].boxMax, float(p.depthMargin)), "Previs cells: without erosion the box behind the wall's end must be hidden");
            }
            std::vector<uint32_t> occ{0};
            DepthCube c(p.cube);
            const float eye[3] = {0, 0, 0};
            c.Render(s.scene, occ, eye);
            c.Finish();
            require(c.BoxHidden(s.scene.shapes[edge].boxMin, s.scene.shapes[edge].boxMax, float(p.depthMargin)), "Previs cells: a wall must hide the box behind its middle");
            require(!c.BoxHidden(s.scene.shapes[past].boxMin, s.scene.shapes[past].boxMax, float(p.depthMargin)), "Previs cells: erosion must keep a box just past the wall's end");
        }
        // Tables: compression and the reader give back every set, and a camera finds its own view cell only.
        {
            std::mt19937_64 rng(12345);
            const uint32_t bits = 300, words = PrevisTable::WordsFor(bits);
            const size_t count = 200;
            std::vector<uint64_t> sets(count * words, 0);
            for (size_t s = 0; s < count; ++s) {
                uint64_t* row = sets.data() + s * words;
                if (s % 7 == 3) continue;                                           // hides nothing
                if (s > 10 && s % 5 == 0) { std::memcpy(row, sets.data() + (s - 7) * words, words * 8); continue; }  // a repeat
                if (s > 10 && s % 3 == 0) {                                         // close to an earlier one
                    std::memcpy(row, sets.data() + (s - 4) * words, words * 8);
                    for (int f = 0; f < 3; ++f) { const uint32_t k = uint32_t(rng() % bits); row[k / 64] ^= uint64_t{1} << (k % 64); }
                    continue;
                }
                for (uint32_t k = 0; k < bits; ++k) if (rng() % 3 == 0) row[k / 64] |= uint64_t{1} << (k % 64);
            }
            const auto packed = PrevisTable::Compress(sets, count, bits);
            require(packed.uniqueSets < count && !packed.flips.empty() && packed.keyframes.size() / words < packed.uniqueSets,
                    "Previs table: repeats and close sets must be stored once and as flips");
            // Slots: 10 x 10 columns of 256 from (-1280, 512), two layers each.
            PrevisTable::Grid g{-1280, 512, 256, 256, 10, 10};
            std::vector<PrevisTable::Slot> slots;
            for (uint32_t c = 0; c < 100; ++c) { slots.push_back({c, 0, 30, 256}); slots.push_back({c, 1, 256, 290}); }
            json j = PrevisTable::SetsJson(packed);
            j["grid"] = PrevisTable::GridJson(g);
            j["slots"] = PrevisTable::SlotsJson(slots);
            const auto table = PrevisTable::Parse(json::parse(j.dump()));
            std::vector<uint64_t> decoded(words);
            for (size_t s = 0; s < count; ++s) {
                table.DecodeSlot(int32_t(s), decoded.data());
                require(std::memcmp(decoded.data(), sets.data() + s * words, words * 8) == 0, "Previs table: a set did not survive compression");
            }
            require(table.FindSlot(-1280 + 3 * 256 + 10, 512 + 4 * 256 + 10, 100) == int32_t(2 * (4 * 10 + 3)), "Previs table: wrong slot for a camera");
            require(table.FindSlot(-1280 + 3 * 256 + 10, 512 + 4 * 256 + 10, 280) == int32_t(2 * (4 * 10 + 3) + 1), "Previs table: wrong slot in the upper layer");
            require(table.FindSlot(-1280 + 10, 512 + 10, 10) == -1 && table.FindSlot(-1280 + 10, 512 + 10, 300) == -1, "Previs table: a camera outside the sampled heights must find no slot");
            require(table.FindSlot(-1300, 600, 100) == -1 && table.FindSlot(2000, 600, 100) == -1, "Previs table: a camera outside the grid must find no slot");
            json bad = j;
            bad["flips"] = PrevisTable::Base64Of(std::vector<uint16_t>{uint16_t(bits)});
            bad["sets"] = json::array({json::array({0, 0, 1})});
            bad["slot_sets"] = json::array();
            for (size_t s = 0; s < slots.size(); ++s) bad["slot_sets"].push_back(-1);
            bool refused = false;
            try { PrevisTable::Parse(bad); } catch (const std::exception&) { refused = true; }
            require(refused, "Previs table: a flip past the chunk count must be refused");
        }
    }
    {
        // The "previs" request end to end, as the runtime bake sends it: fixture NIFs (a wall and a box), a chunk per box
        // reference, navmesh floor triangles, two splits; the tables read back with the plugin's reader.
        const auto save = [&](const std::string& name, const std::vector<Vector3>& v, const std::vector<Triangle>& t, const Vector3& normal) {
            NifFile f;
            f.Create(NiVersion::getSSE());
            std::vector<Vector3> normals(v.size(), normal);
            std::vector<Vector2> uv(v.size(), Vector2{0, 0});
            require(f.CreateShapeFromData(name, &v, &t, &uv, &normals) != nullptr, "Fixture shape missing");
            const fs::path file = dir / (name + ".nif");
            require(f.Save(file) == 0, "Fixture save failed");
            return utf8(file);
        };
        // Wall: x -4000..300, z -4000..4000 in its own space, front side towards -y.
        const std::string wallFile = save("Wall", {{-4000, 0, -4000}, {300, 0, -4000}, {300, 0, 4000}, {-4000, 0, 4000}}, {{0, 1, 2}, {0, 2, 3}}, {0, -1, 0});
        std::vector<Vector3> cube;
        for (int i = 0; i < 8; ++i) cube.push_back({float(i & 1 ? 50 : -50), float(i & 2 ? 50 : -50), float(i & 4 ? 50 : -50)});
        const std::vector<Triangle> faces{{0, 2, 3}, {0, 3, 1}, {4, 5, 7}, {4, 7, 6}, {0, 1, 5}, {0, 5, 4}, {2, 6, 7}, {2, 7, 3}, {0, 4, 6}, {0, 6, 2}, {1, 3, 7}, {1, 7, 5}};
        const std::string boxFile = save("Box", cube, faces, {0, 0, 1});
        {
            // The winding check of the wall: cross(v1 - v0, v2 - v0) must point along -y (its normal) for the scene to agree.
            const D3 a{-4000, 0, -4000}, b{300, 0, -4000}, c{300, 0, 4000};
            require(cross(b - a, c - a).y < 0, "Fixture wall winding");
        }
        json instances = json::array();
        const auto inst = [&](uint32_t ref, const std::string& model, double x, double y, double z) {
            instances.push_back({{"ref", ref}, {"base", 1}, {"base_type", "STAT"}, {"model", model}, {"position", {x, y, z}}, {"rotation", {0, 0, 0}}, {"scale", 1}});
        };
        inst(1, "wall", 0, 600, 0);
        inst(2, "box", -1000, 2000, 0);   // behind the wall from everywhere
        inst(3, "box", -1000, 700, 0);    // behind it, but near
        inst(4, "box", 500, 3000, 0);     // seen past its end from x = 256
        instances[2]["occluder"] = false; // as a reference behind an enable parent: drawn, never trusted to hide
        json chunks = json::array();
        for (const uint32_t ref : {2u, 3u, 4u}) {
            const auto& at = instances[ref - 1].at("position");
            chunks.push_back({{"file", boxFile}, {"origin", at}, {"sources", json::array({json{{"ref", ref}, {"path", json::array({"Box"})}}})}});
        }
        const json request = {{"schema", 1}, {"threads", 2}, {"assets", {{"wall", wallFile}, {"box", boxFile}}}, {"instances", instances},
                              {"groupings", json::array({json{{"name", "test"}, {"chunks", chunks}}})}, {"views", json::array()}, {"frames", json::array()},
                              {"previs", {{"view_cell_xy", 256}, {"walk", json::array({json::array({-256, -256, 0, 256, -256, 0, 256, 256, 0}), json::array({-256, -256, 0, 256, 256, 0, -256, 256, 0})})},
                                          {"splits", json::array({json::array({0, 2}), json::array({2, 1})})}}}};
        const json result = run(request);
        const auto& pv = result.at("previs");
        require(result.at("groupings").at(0).value("unmatched_sources", 1) == 0 && pv.at("tables").size() == 2 && pv.at("boxes").size() == 3,
                "Previs request: grouping or splits wrong");
        std::vector<PrevisTable::Table> tables;
        for (const auto& part : pv.at("tables")) {
            json t = part;
            t["grid"] = pv.at("grid");
            t["slots"] = pv.at("slots");
            tables.push_back(PrevisTable::Parse(json::parse(t.dump())));
            // Every opaque reference occludes (the boxes too) except one marked "occluder": false; an interior lists them all.
            require(part.at("occluders") == json::array({0, 1, 3}), "Previs request: wrong occluder references");
        }
        require(tables[0].sets.bits == 2 && tables[1].sets.bits == 1, "Previs request: split sizes wrong");
        // A camera at eye height in each column: the far box hidden everywhere, the near one nowhere, the peeking box hidden
        // from the x < 0 columns only.
        std::vector<uint64_t> words(1);
        for (const double x : {-200.0, -60.0, 60.0, 200.0})
            for (const double y : {-200.0, 200.0}) {
                const int32_t s0 = tables[0].FindSlot(x, y, 120), s1 = tables[1].FindSlot(x, y, 120);
                require(s0 >= 0 && s0 == s1, "Previs request: a camera above the navmesh must find its view cell in both tables");
                tables[0].DecodeSlot(s0, words.data());
                require((words[0] & 1) && !(words[0] & 2), "Previs request: wrong far or near box");
                tables[1].DecodeSlot(s1, words.data());
                require(((words[0] & 1) != 0) == (x < 0), "Previs request: wrong peeking box");
            }
        require(tables[0].FindSlot(0, 0, 400) == -1 && tables[0].FindSlot(600, 0, 120) == -1, "Previs request: no view cell above eye height or off the navmesh");
    }
    std::cout << "PASS: occlusion, partial visibility, frustum edge, bounds-only, sub-pixel probes, back-face culling, "
                 "two-sided and static-only occluders, near-plane clipping, cube-map coverage, validity counters, "
                 "NIF hidden/editor-marker/alpha rules, winding statistic, reference transform, previs bake, "
                 "terrain occluders, non-ASCII paths, previs cells (all-samples rule, near rule, erosion, ray check, CPU/GPU "
                 "agreement on every face), previs table compression and lookup, previs request end to end\n";
}

}  // namespace

// Windows: the arguments as the runtime bake passes them (CreateProcessW), so a request in a folder outside the ANSI code
// page opens (char argv would hold '?' for such characters; review B3).
#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
    try {
        if (argc == 3 && fs::path(argv[1]) == fs::path("--self-test")) {
            selfTest(fs::path(argv[2]));
            return 0;
        }
        require(argc == 3, "Usage: VisibilityEstimate request.json output.json | VisibilityEstimate --self-test fresh-directory");
        std::ifstream in{fs::path(argv[1])};
        require(bool(in), "Cannot read request");
        const auto request = json::parse(in);
        const auto result = run(request);
        std::ofstream out{fs::path(argv[2])};
        out << result.dump();
        require(bool(out), "Output write failed");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "VisibilityEstimate: " << e.what() << '\n';
        return 1;
    }
}
