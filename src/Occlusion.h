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

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <dxgiformat.h>
#include <vector>

// Hi-Z occlusion culling for the main camera only (SE 1.5.97, AE 1.6.1170 / 1.6.1179 GOG / 1.7.104; VR 1.4.15 behind
// "hiz_vr", off by default: both eyes, see Occlusion.cpp StereoProjection).
//
// After the engine's depth prepass, a compute shader reduces the prepass depth copy to a small grid of
// farthest depths, which is read back a frame or two later without stalling. Before the main view is
// culled, the newest grid is reprojected into the current camera and turned into a max pyramid. Fade
// nodes and appended geometry are skipped when that pyramid proves them hidden, but only in culling
// processes whose camera is the world root camera: reflections, shadow maps and cubemaps never see a
// skipped object, so they stay correct by construction.

// Engine-free part, also compiled by tests/hiz (define PRECOMBINES_OCCLUSION_REDUCE_ONLY before including):
// the reduction shader, its constants, the rendered area of the depth copy and the shader-view format.
namespace Occlusion::Reduce {
    // Reduces the rendered area of the prepass depth copy (Sizes.xy, anchored at the top left) to one farthest depth
    // per grid texel (Sizes.zw), so the grid always spans the viewport, NDC -1..1. Depths nearer than the exemption
    // (first-person arms, anything at the eye) count as far: they never hide anything. So do texels touching an
    // excluded rectangle (NDC x0, y0, x1, y1, y up): the screen bounds of actors and doors,
    // which must not hide what stands behind them once they move.
    // Stereo (Skyrim VR, Options.w = 2): the depth copy holds both eyes side by side, and the grid's left and right halves
    // reduce the left and right eye's halves. Each half spans its own eye's NDC, and its rectangles are in that NDC: the
    // first eye's in Excluded[0..63], the second's in Excluded[64..127], Options.z counting first + 256 x second.
    inline constexpr uint32_t kMaxExcluded=128, kMaxExcludedPerEye=kMaxExcluded/2;
    inline constexpr char kShader[]=R"(
Texture2D<float> Depth : register(t0);
RWTexture2D<float> Grid : register(u0);
cbuffer Params : register(b0) { uint4 Sizes; float4 Options; float4 Excluded[128]; };
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= Sizes.z || id.y >= Sizes.w) return;
    bool stereo = Options.w > 1.5;
    uint width = stereo ? Sizes.z / 2 : Sizes.z;
    uint eye = stereo && id.x >= width ? 1 : 0;
    uint gx = id.x - eye * width;
    uint total = (uint)Options.z;
    uint count = stereo ? min(eye ? total / 256 : total % 256, 64u) : min(total, 128u);
    if (count > 0) {
        float4 t = float4(gx * 2.0 / width - 1, 1 - (id.y + 1) * 2.0 / Sizes.w, (gx + 1) * 2.0 / width - 1, 1 - id.y * 2.0 / Sizes.w);
        for (uint i = 0; i < count; ++i) {
            float4 r = Excluded[eye * 64 + i];
            if (r.x <= t.z && r.z >= t.x && r.y <= t.w && r.w >= t.y) { Grid[id.xy] = 1; return; }
        }
    }
    uint x0 = id.x * Sizes.x / Sizes.z, x1 = max(x0 + 1, (id.x + 1) * Sizes.x / Sizes.z);
    uint y0 = id.y * Sizes.y / Sizes.w, y1 = max(y0 + 1, (id.y + 1) * Sizes.y / Sizes.w);
    float farthest = 0;
    for (uint y = y0; y < y1; ++y)
        for (uint x = x0; x < x1; ++x) {
            float d = Depth.Load(int3(x, y, 0));
            if (Options.y > 0.5) d = 1 - d;
            if (d < Options.x) d = 1;
            farthest = max(farthest, d);
        }
    Grid[id.xy] = farthest;
}
)";

    // kShader's constant buffer: Sizes = rendered width and height, grid width and height; Options = near-exemption
    // NDC depth, reversed-depth flag, number of excluded rectangles, 2 for stereo; Excluded = those rectangles.
    struct alignas(16) Params {
        uint32_t sizes[4];
        float options[4];
        float excluded[kMaxExcluded][4];
    };
    static_assert(sizeof(Params)==32+16*kMaxExcluded);

    // The part of the depth copy that this frame's prepass rendered.
    struct Area {
        uint32_t width=0,height=0;
        bool partial=false;  // dynamic resolution: smaller than the texture
        bool clamped=false;  // a ratio above 1 was clamped to the texture
    };

    // Dynamic resolution (the engine's own, Community Shaders upscaling, Skyrim Upscaler) renders the world into the
    // top-left widthRatio x heightRatio of full-size targets; the rest of the depth keeps its far clear value. The area
    // is the texture's own size times the ratios, rounded up: a partly covered column or row belongs to the area, and
    // one column past it holds the cleared far depth, which only makes the grid farther. A ratio that is not a finite
    // number in (0, 1] (above 1 is clamped), or an area below 1/8 of the texture, is unusable: skip the frame.
    inline bool RenderedArea(uint32_t textureWidth,uint32_t textureHeight,float widthRatio,float heightRatio,Area& area) {
        area=Area{};
        if(!textureWidth || !textureHeight || !std::isfinite(widthRatio) || !std::isfinite(heightRatio) || !(widthRatio>0.f) || !(heightRatio>0.f))
            return false;
        const auto side=[&](uint32_t size,float ratio) {
            if(ratio>=1.f) { area.clamped|=ratio>1.f+1e-4f; return size; }
            const double scaled=std::ceil(double(size)*double(ratio)-1e-3);
            return static_cast<uint32_t>(std::clamp(scaled,1.0,double(size)));
        };
        area.width=side(textureWidth,widthRatio);
        area.height=side(textureHeight,heightRatio);
        area.partial=area.width<textureWidth || area.height<textureHeight;
        return uint64_t(area.width)*8>=textureWidth && uint64_t(area.height)*8>=textureHeight;
    }

    inline Params MakeParams(const Area& area,uint32_t gridWidth,uint32_t gridHeight,float nearExemptNdc,bool reversed,bool stereo=false) {
        return Params{{area.width,area.height,gridWidth,gridHeight},{nearExemptNdc,reversed ? 1.f:0.f,0.f,stereo ? 2.f:0.f},{}};
    }

    // Adds one excluded rectangle; rectangles wholly off screen are dropped. False when the list is full.
    inline bool Exclude(Params& params,const float rect[4]) {
        if(rect[2]<-1.f || rect[0]>1.f || rect[3]<-1.f || rect[1]>1.f) return true;
        const auto count=static_cast<uint32_t>(params.options[2]);
        if(count>=kMaxExcluded) return false;
        for(int k=0;k<4;++k) params.excluded[count][k]=rect[k];
        params.options[2]=static_cast<float>(count+1);
        return true;
    }
    // Stereo: one excluded rectangle in eye `eye`'s NDC (0 or 1); false when that eye's kMaxExcludedPerEye are taken.
    inline bool ExcludeEye(Params& params,uint32_t eye,const float rect[4]) {
        if(rect[2]<-1.f || rect[0]>1.f || rect[3]<-1.f || rect[1]>1.f) return true;
        const auto total=static_cast<uint32_t>(params.options[2]);
        const uint32_t count=eye ? total/256 : total%256;
        if(count>=kMaxExcludedPerEye) return false;
        for(int k=0;k<4;++k) params.excluded[eye*kMaxExcludedPerEye+count][k]=rect[k];
        params.options[2]=static_cast<float>(total+(eye ? 256u : 1u));
        return true;
    }

    // Format of a shader view that reads the depth plane of a depth texture, or DXGI_FORMAT_UNKNOWN. Only the
    // typeless formats a depth-stencil texture with a shader view must have are accepted; anything else in the
    // engine's depth slot is not the prepass depth (vanilla SE: R24G8_TYPELESS).
    inline DXGI_FORMAT DepthViewFormat(DXGI_FORMAT textureFormat) {
        switch(textureFormat) {
        case DXGI_FORMAT_R24G8_TYPELESS: return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
        case DXGI_FORMAT_R32G8X24_TYPELESS: return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
        case DXGI_FORMAT_R32_TYPELESS: return DXGI_FORMAT_R32_FLOAT;
        case DXGI_FORMAT_R16_TYPELESS: return DXGI_FORMAT_R16_UNORM;
        default: return DXGI_FORMAT_UNKNOWN;
        }
    }
}

// The GPU box test (developer "box_occlusion", off by default), engine-free part: Skyrim VR's own depth-buffer culling
// tests each geometry's box against the prepass depth and hid 3-5 times as many draws as the sphere test of the Hi-Z grid
// (vrhiz01); SE and AE keep only a sphere per geometry, so the boxes come from each mesh's own vertices (Occlusion.cpp).
// After Main::RenderDepth the depth copy is reduced to a depth target of farthest depths (kFillShader), eroded for the eye's
// motion (kErodeShader), and every box the main view registered this frame is drawn against it with the depth test on
// (kBoxShader): a box any of whose fragments passes is visible. The results are read back a frame or two later without stalling.
// The false-cull self-check (developer "hiz_audit"), engine-free part. Hi-Z hides an object only when every texel its sphere
// covers is nearer than the sphere's nearest point, and the box test only when no fragment of its box passed an older depth.
// So on an audit frame every sphere a culler hid is drawn against that same frame's prepass depth, each pixel's view ray is
// intersected with the sphere, and where the sphere's front lies in front of the depth there the cull was wrong: the sphere
// (and with it, possibly, the object) was in view. Image comparisons of ON against OFF captures missed a missing rock of
// 18x15 pixels among swaying trees (user, 20 Oct, Fort Amol; review_hiz_captures.py compares the frame's densest change with
// its noisiest); this counts such culls directly, at any draw distance and in any pass the lab runs.
namespace Occlusion::Audit {
    // Spheres per audit frame; a sphere with at least kMinPixels pixels in front of the depth is a false cull, kMargin the
    // share of view depth (plus a unit) it must be in front by, above the depth buffer's precision at 20,000 units.
    inline constexpr uint32_t kMaxSpheres=4096, kMinPixels=2;
    inline constexpr float kMargin=0.002f;
    enum Culler : uint8_t { kHiZGeometry, kHiZReference, kBoxTest, kChunkBoxFrustum, kChunkBoxHiZ, kCullers };
    // Each instance is four float4: a sphere (centre relative to the eye of the frame's culling camera, radius) or, with a
    // negative radius, a box (the same centre and, in the next three, its half-axis vectors), as the object was culled. It is
    // drawn as its bounding cube or the box itself (both faces); the pixel shader adds one to the instance's count where its
    // ray meets the sphere or the box in front of the depth copy (standard depth after Model.z's flip: view depth = Model.y /
    // (z - Model.x)). Area: the rendered area's width and height in pixels and their reciprocals; FromClip inverts ToClip.
    inline constexpr char kShader[]=R"(
StructuredBuffer<float4> Spheres : register(t0);
Texture2D<float> Depth : register(t0);
cbuffer Params : register(b0) { row_major float4x4 ToClip; row_major float4x4 FromClip; float4 Area; float4 Model; };
RWByteAddressBuffer Visible : register(u0);
struct Fragment { float4 position : SV_Position; nointerpolation float4 sphere : SPHERE; nointerpolation float3 a0 : AXIS0;
                  nointerpolation float3 a1 : AXIS1; nointerpolation float3 a2 : AXIS2; nointerpolation uint index : INDEX; };
static const uint kIndex[36] = { 0,2,1, 1,2,3, 4,5,6, 5,7,6, 0,1,4, 1,5,4, 2,6,3, 3,6,7, 0,4,2, 2,4,6, 1,3,5, 3,7,5 };
Fragment vs(uint id : SV_VertexID, uint sphere : SV_InstanceID) {
    uint c = kIndex[id];
    float4 s = Spheres[sphere * 4];
    float3 a0 = Spheres[sphere * 4 + 1].xyz, a1 = Spheres[sphere * 4 + 2].xyz, a2 = Spheres[sphere * 4 + 3].xyz;
    // Keep right-handed box basis so kIndex's far (CW) faces stay consistently wound for single-face culling.
    if (s.w < 0 && dot(cross(a0, a1), a2) < 0) a2 = -a2;
    float3 signs = float3((c & 1) ? 1 : -1, (c & 2) ? 1 : -1, (c & 4) ? 1 : -1);
    float3 corner = s.w >= 0 ? s.xyz + s.w * signs : s.xyz + signs.x * a0 + signs.y * a1 + signs.z * a2;
    Fragment f;
    f.position = mul(ToClip, float4(corner, 1));
    f.sphere = s; f.a0 = a0; f.a1 = a1; f.a2 = a2;
    f.index = sphere;
    return f;
}
void ps(Fragment f, bool frontFace : SV_IsFrontFace) {
    // Count only the far (CW) faces so each pixel is evaluated once (never double-counted) even if near-clipped.
    if (!frontFace) return;
    uint2 p = uint2(f.position.xy);
    float d = Depth.Load(int3(p, 0));
    if (Model.z > 0.5) d = 1 - d;
    float2 ndc = float2((p.x + 0.5) * Area.z * 2 - 1, 1 - (p.y + 0.5) * Area.w * 2);
    float4 a = mul(FromClip, float4(ndc, 0, 1)), b = mul(FromClip, float4(ndc, 1, 1));
    float3 o = a.xyz / a.w, dir = normalize(b.xyz / b.w - o), oc = o - f.sphere.xyz;
    float t;
    if (f.sphere.w >= 0) {
        float half_b = dot(oc, dir), disc = half_b * half_b - (dot(oc, oc) - f.sphere.w * f.sphere.w);
        if (disc < 0) return;
        t = max(0, -half_b - sqrt(disc));
    } else {
        // The ray against the box's three slabs, in half-axis units (the box spans -1..1 on each axis).
        float nearest = -3.0e38, farthest = 3.0e38;
        float3 axes[3] = { f.a0, f.a1, f.a2 };
        [unroll] for (uint i = 0; i < 3; ++i) {
            float length2 = dot(axes[i], axes[i]);
            if (length2 <= 1e-20) return;
            float from = dot(oc, axes[i]) / length2, along = dot(dir, axes[i]) / length2;
            if (abs(along) < 1e-20) { if (abs(from) > 1) return; continue; }
            float t1 = (-1 - from) / along, t2 = (1 - from) / along;
            nearest = max(nearest, min(t1, t2)); farthest = min(farthest, max(t1, t2));
        }
        if (nearest > farthest || farthest < 0) return;
        t = max(0, nearest);
    }
    float w = mul(ToClip, float4(o + dir * t, 1)).w;
    float scene = d < 1 ? Model.y / (d - Model.x) : 3.0e38;
    if (w < scene * (1 - Model.w) - 1) Visible.InterlockedAdd(f.index * 4, 1);
}
)";
    struct alignas(16) Params { float toClip[4][4]; float fromClip[4][4]; float area[4]; float model[4]; };
    static_assert(sizeof(Params)==160);
}

namespace Occlusion::Boxes {
    inline constexpr uint32_t kMaxBoxes=16384;
    // One box relative to the eye of the frame's culling camera (Occlusion.cpp RegisterBox): the centre and its three
    // half-extent axes (w unused). Relative, because a world-space float projection far from the origin is off by about
    // 0.15% in depth, close to a box's own growth (review 20 Oct, C1). An empty slot is all zeros and rasterizes nothing, so it
    // reads as hidden and is ignored (it names no object).
    struct alignas(16) Box { float center[4]; float axis[3][4]; };
    static_assert(sizeof(Box)==64);
    // False for a slot that holds no box: an axis of zero length (a slot taken but not yet written, or an empty one) draws
    // nothing, which reads as hidden.
    inline bool Solid(const Box& box) {
        for(const auto& axis:box.axis) if(axis[0]==0.f && axis[1]==0.f && axis[2]==0.f) return false;
        return true;
    }
    // The depth target: one farthest standard depth per texel of the depth copy's rendered area (Sizes.xy) reduced to
    // the target (Sizes.zw), with Reduce::kShader's near exemption, reversed depth and excluded rectangles
    // (Reduce::Params), written as SV_Depth by one full-screen triangle (vs, ps).
    inline constexpr char kFillShader[]=R"(
Texture2D<float> Depth : register(t0);
cbuffer Params : register(b0) { uint4 Sizes; float4 Options; float4 Excluded[128]; };
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
float ps(float4 position : SV_Position) : SV_Depth {
    uint2 t = uint2(position.xy);
    uint count = min((uint)Options.z, 128u);
    if (count > 0) {
        float4 own = float4(t.x * 2.0 / Sizes.z - 1, 1 - (t.y + 1) * 2.0 / Sizes.w, (t.x + 1) * 2.0 / Sizes.z - 1, 1 - t.y * 2.0 / Sizes.w);
        for (uint i = 0; i < count; ++i) {
            float4 r = Excluded[i];
            if (r.x <= own.z && r.z >= own.x && r.y <= own.w && r.w >= own.y) return 1;
        }
    }
    uint x0 = t.x * Sizes.x / Sizes.z, x1 = max(x0 + 1, (t.x + 1) * Sizes.x / Sizes.z);
    uint y0 = t.y * Sizes.y / Sizes.w, y1 = max(y0 + 1, (t.y + 1) * Sizes.y / Sizes.w);
    float farthest = 0;
    for (uint y = y0; y < y1; ++y)
        for (uint x = x0; x < x1; ++x) {
            float d = Depth.Load(int3(x, y, 0));
            if (Options.y > 0.5) d = 1 - d;
            if (d < Options.x) d = 1;
            farthest = max(farthest, d);
        }
    return farthest;
}
)";
    // Each instance is one box (36 vertices, both faces drawn); a fragment that passes the early depth test marks its
    // box visible. Standard depth: the clip matrix is the main camera's standard projection (Occlusion.cpp Projection) for
    // points relative to the eye the boxes are given relative to (HiZ::Relative).
    inline constexpr char kBoxShader[]=R"(
struct Box { float4 center; float4 axis[3]; };
StructuredBuffer<Box> Boxes : register(t0);
cbuffer Params : register(b0) { row_major float4x4 ToClip; uint4 Count; };
RWByteAddressBuffer Visible : register(u0);
struct Fragment { float4 position : SV_Position; nointerpolation uint box : BOX; };
static const uint kIndex[36] = { 0,2,1, 1,2,3, 4,5,6, 5,7,6, 0,1,4, 1,5,4, 2,6,3, 3,6,7, 0,4,2, 2,4,6, 1,3,5, 3,7,5 };
Fragment vs(uint id : SV_VertexID, uint box : SV_InstanceID) {
    uint c = kIndex[id];
    float3 s = float3((c & 1) ? 1 : -1, (c & 2) ? 1 : -1, (c & 4) ? 1 : -1);
    Box b = Boxes[box];
    float3 at = b.center.xyz + s.x * b.axis[0].xyz + s.y * b.axis[1].xyz + s.z * b.axis[2].xyz;
    Fragment f;
    f.position = mul(ToClip, float4(at, 1));
    f.box = box;
    return f;
}
[earlydepthstencil] void ps(Fragment f) { Visible.Store(f.box * 4, 1); }
)";
    // toClip: HiZ::Relative of the main camera's world-to-clip for the boxes' eye.
    struct alignas(16) BoxParams { float toClip[4][4]; uint32_t count[4]; };
    static_assert(sizeof(BoxParams)==80);

    // Motion erosion. A result drawn from eye E is used while the eye stays within S of E (box_occlusion_max_shift) for up to
    // 4 frames, and moving uncovers what lay behind an occluder's edge: through the gaps between the planks of stairs and
    // bridges, ground went missing while walking and came back when standing still or with the box test off (user, 20 Oct).
    // So before the boxes are drawn, every texel of the depth target that an eye within S of E might see past an edge counts
    // as far:
    //  - A cliff is a texel nearer than one of its eight neighbours by more than kCliffRatio in view depth (or than a far one),
    //    or by enough that the two shift against each other by over a texel for an eye moved by S (f S k (1/d - 1/d_n) > 1,
    //    k as below at the texel), or on the border of the target (nothing is known beyond it). Its depth goes into a mip
    //    chain of the nearest cliff per block (edges, down).
    //  - A texel t is exposed when a cliff n lies within f S k / d_n + 2 texels of it: d_n is the cliff's view depth, f the
    //    target's texels per unit of view tangent, k = sqrt(1 + a^2) with a = ((|tangent at t| + 3 / f) z0 + S) / (z0 - S),
    //    and z0 the nearest view depth a registered box reaches (the near plane or the near exemption, at least 2S:
    //    MotionShift). The search (expose) runs per level-1 texel and writes 1 where it finds one; apply makes those far.
    // Why no box an eye within S sees is hidden. Let q be a point of a geometry visible from E' = E + s, |s| <= S, that from E
    // lies behind the depth target at its texel; its view depth z > z0. In E's view the line of sight from E' to q, at view
    // depth w, has the view tangent a + (s_xy - s_z a) / w (a the tangent of its direction): as w falls from z the line runs
    // straight across the screen, at f |s_xy - s_z a| (1/w - 1/z) < f S k / w texels from q (|s_xy - s_z a| <= |s|
    // sqrt(1 + |a|^2), and |a| <= (|tangent of q| z + S) / (z - S), which is largest at z0). It starts behind the target and
    // must end in front of it (every depth in the target is beyond z0 > S), so at some depth w it passes from a texel nearer
    // than w to a neighbour farther than w, or leaves the screen behind a border texel nearer than w. If that step is no
    // cliff, its two depths shift against each other by at most a texel for an eye within S, so a q between them (z up to
    // the farther depth) is within a texel of the step, where its grown box covers the farther texel's centre: q's box is
    // visible from E already. A q beyond both depths would need a second opening hidden behind the near texel. Here lies the
    // one assumption: a step of less than 6.25% in view depth is one continuous surface, or a background that continues
    // behind the nearer one (the occluders themselves stay put, as moving references are cut out of the target and a
    // geometry whose bound changed gets no result). Otherwise the near texel is a cliff with d_n < w, within f S k / d_n + 1
    // texels of q's texel. The other texel of slack covers the grown box's texel centre near q (RegisterBox grows boxes by
    // about a texel). That texel is exposed, so q's box is visible. The erosion only ever makes texels far: it never hides
    // what the plain target shows. (The texel rule, review 20 Oct: with 6.25% alone, slats near the eye with a wall a few
    // units behind could hide from a moved eye what lay between them.)
    // The search: a mip texel holds the nearest cliff of its block (the last row and column of a level take what is left
    // over). For the level-1 texel T and each level L >= 1, the 5x5 blocks around the one holding T cover everything within 2
    // blocks of it, so a cliff not found at level L - 1 is more than 2^L texels from T (L > 1), and no cliff in a block is
    // nearer than the block. A block with cliff depth d whose distance bound D gives d (D - 2) < reach (f S k at T's farthest
    // corner) exposes T: a cliff that exposes a texel of T passes this at the first level that holds it. Above the level
    // where reach < z0 (D - 2), nothing can pass (no cliff is nearer than z0) and the search stops. Compared with an exact
    // search over every cliff, this exposes 1.3-1.5 times the area and misses nothing (a CPU model of these passes on the
    // HiZTest scenes, 20 Oct).
    inline constexpr char kErodeShader[]=R"(
Texture2D<float> Input : register(t0);
RWTexture2D<float> Output : register(u0);
cbuffer Params : register(b0) { uint4 Sizes; float4 Model; float4 Frustum; float4 Reach; };
float View(float z) { return z < 1 ? Model.y / (z - Model.x) : 3.0e38; }
[numthreads(8, 8, 1)]
void edges(uint3 id : SV_DispatchThreadID) {
    int2 size = int2(Sizes.xy), at = int2(id.xy);
    if (at.x >= size.x || at.y >= size.y) return;
    float z = Input.Load(int3(at, 0)), cliff = 1;
    if (z < 1) {
        float d = View(z), limit = d * Reach.w;
        // f S k at this texel, with expose's bound on a.
        float2 tangent = float2(Frustum.x + (at.x + 0.5) * (Frustum.y - Frustum.x) / size.x, Frustum.z - (at.y + 0.5) * (Frustum.z - Frustum.w) / size.y);
        float a = ((length(tangent) + 3 / Reach.x) * Reach.z + Reach.y) / (Reach.z - Reach.y);
        float shift = Reach.x * Reach.y * sqrt(1 + a * a);
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                int2 p = at + int2(dx, dy);
                float n = p.x < 0 || p.y < 0 || p.x >= size.x || p.y >= size.y ? 1 : Input.Load(int3(p, 0));
                if (n >= 1 || View(n) > limit || shift * (1 / d - 1 / View(n)) > 1) cliff = z;
            }
    }
    Output[at] = cliff;
}
[numthreads(8, 8, 1)]
void down(uint3 id : SV_DispatchThreadID) {
    uint w, h, sw, sh, levels;
    Output.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;
    Input.GetDimensions(0, sw, sh, levels);
    uint x1 = id.x + 1 == w ? sw - 1 : 2 * id.x + 1, y1 = id.y + 1 == h ? sh - 1 : 2 * id.y + 1;
    float m = 1;
    for (uint y = 2 * id.y; y <= y1; ++y)
        for (uint x = 2 * id.x; x <= x1; ++x) m = min(m, Input.Load(int3(x, y, 0)));
    Output[id.xy] = m;
}
[numthreads(8, 8, 1)]
void expose(uint3 id : SV_DispatchThreadID) {
    uint tw, th, levels, mw, mh;
    Input.GetDimensions(0, tw, th, levels);
    Output.GetDimensions(mw, mh);
    if (id.x >= mw || id.y >= mh) return;
    int w = (int)tw, h = (int)th;
    int2 lo = int2(id.xy) * 2, hi = int2(id.x + 1 == mw ? w - 1 : lo.x + 1, id.y + 1 == mh ? h - 1 : lo.y + 1);
    float reach = 0;
    for (uint c = 0; c < 4; ++c) {
        float2 at = float2((c & 1) ? hi.x : lo.x, (c & 2) ? hi.y : lo.y) + 0.5;
        float2 tangent = float2(Frustum.x + at.x * (Frustum.y - Frustum.x) / w, Frustum.z - at.y * (Frustum.z - Frustum.w) / h);
        float a = ((length(tangent) + 3 / Reach.x) * Reach.z + Reach.y) / (Reach.z - Reach.y);
        reach = max(reach, Reach.x * Reach.y * sqrt(1 + a * a));
    }
    float exposed = 0;
    for (uint level = 1; level < levels && exposed == 0; ++level) {
        uint lwu, lhu, unused;
        Input.GetDimensions(level, lwu, lhu, unused);
        int lw = (int)lwu, lh = (int)lhu, size = 1 << level;
        float annulus = level == 1 ? 0 : (float)size;
        if (annulus > 2 && reach < Reach.z * (annulus - 2)) break;
        int2 at = min(lo >> level, int2(lw - 1, lh - 1));
        for (int by = max(at.y - 2, 0); by <= min(at.y + 2, lh - 1); ++by)
            for (int bx = max(at.x - 2, 0); bx <= min(at.x + 2, lw - 1); ++bx) {
                float m = Input.Load(int3(bx, by, level));
                if (!(m < 1)) continue;
                int2 b0 = int2(bx, by) * size, b1 = int2(bx == lw - 1 ? w - 1 : b0.x + size - 1, by == lh - 1 ? h - 1 : b0.y + size - 1);
                float2 gap = (float2)max(max(b0 - hi, lo - b1), 0);
                if (View(m) * (max(length(gap), annulus) - 2) < reach) exposed = 1;
            }
    }
    Output[id.xy] = exposed;
}
float apply(float4 position : SV_Position) : SV_Depth {
    uint mw, mh;
    Input.GetDimensions(mw, mh);
    uint2 at = min(uint2(position.xy) / 2, uint2(mw - 1, mh - 1));
    if (Input.Load(int3(at, 0)) < 0.5) discard;
    return 1;
}
)";
    // kErodeShader's constant buffer: Sizes = target width, height and mip levels; Model = depth model a, b (NDC depth
    // a + b / w); Frustum = view tangents left, right, top, bottom; Reach = target texels per unit of tangent f, the shift S,
    // the nearest box depth z0, kCliffRatio.
    struct alignas(16) ErodeParams { uint32_t sizes[4]; float model[4]; float frustum[4]; float reach[4]; };
    static_assert(sizeof(ErodeParams)==64);
    inline constexpr float kCliffRatio=1.0625f;
    // Levels of a full mip chain down to 1x1.
    inline uint32_t Levels(uint32_t width,uint32_t height) {
        uint32_t levels=1;
        for(uint32_t side=std::max(width,height);side>1;side>>=1) ++levels;
        return levels;
    }
    // The shift a result is eroded for and then trusted with: box_occlusion_max_shift, at most half the nearest depth a box
    // reaches (the bound on a needs z0 >= 2S); 0, no motion at all, for anything but a positive number.
    inline float MotionShift(float shift,float nearest) { return shift>0.f && nearest>0.f ? std::min(shift,0.5f*nearest) : 0.f; }
    // "box_occlusion_motion_erode": the shift a result is eroded for, from how far the eye moved in the last frame: enough for
    // kShiftFrames frames of that motion (a result is used up to 4 frames after it was drawn, and read back a frame or two
    // later), at least kMinBoxShift, at most the ceiling (box_occlusion_max_shift). Erosion exists only for motion and is
    // costly: every texel within f S k / d of a depth step goes far (the Fallout 4 runtime: 13 to 65 texels at S = 16 for
    // steps at 1500 to 300 units, with silhouettes about 22 texels apart on its first factory view). A result is used only
    // while the eye stays within the shift it was eroded for (BoxPrepare), so a smaller one can only lose culling when the
    // eye speeds up, never hide more than the erosion allows. The floor covers a camera that sways slightly at rest.
    inline constexpr float kMinBoxShift=1.f, kShiftFrames=6.f;
    inline float ShiftForMotion(float movedLastFrame,float ceiling) {
        if(!(ceiling>0.f)) return 0.f;
        const float wanted=movedLastFrame>0.f ? std::max(kMinBoxShift,movedLastFrame*kShiftFrames) : kMinBoxShift;
        return std::min(wanted,ceiling);
    }
    inline ErodeParams MakeErodeParams(uint32_t width,uint32_t height,float a,float b,float left,float right,float top,float bottom,float shift,float nearest) {
        const float f=std::max(float(width)/(right-left),float(height)/(top-bottom));
        return ErodeParams{{width,height,Levels(width,height),0},{a,b,0.f,0.f},{left,right,top,bottom},{f,MotionShift(shift,nearest),nearest,kCliffRatio}};
    }
    // The depth target's side for a rendered side and the downsample factor (rounded up).
    inline uint32_t TargetSide(uint32_t side,uint32_t factor) { return factor ? std::max(1u,(side+factor-1)/factor) : side; }
    // A texel of the depth target in world units per unit of view distance, for a view frustum spanning spanX x spanY at
    // unit distance (tangents). A box thinner than two texels on screen can fall between texel centres and draw no
    // fragment at all, which reads as hidden: every half extent is made at least distance x TexelSpan, so the box holds a
    // sphere two texels across and always rasterizes.
    inline float TexelSpan(float spanX,float spanY,uint32_t width,uint32_t height) {
        return width && height ? std::max(spanX/float(width),spanY/float(height)) : 0.f;
    }
}

#ifndef PRECOMBINES_OCCLUSION_REDUCE_ONLY
namespace Occlusion {
    struct Settings {
        bool enabled=false;     // config "hiz_occlusion"
        bool fadeNodes=true;    // "hiz_fade_nodes": skip whole fade-node subtrees (references)
        uint32_t fadeRule=1;    // "hiz_fade_rule": which fade nodes may be skipped whole (Occlusion.cpp FadeSafe)
        bool geometry=true;     // "hiz_geometry": test each appended geometry (merged chunks, parts)
        // "hiz_grid_width"; the height is half. 128: the main view's culling jobs start about 160 us after the pyramid
        // build, and a 256x128 build took 245-310 us, so about 670 of 700 Ustengrav objects went untested (regress167);
        // a 128x64 build is published at 90-130 us and culled as much (regress171: brz -29% draws, w1 -11%).
        uint32_t gridWidth=128;
        float nearExempt=64.f;  // "hiz_near_exempt": never cull within this distance of the eye
        // "hiz_max_distance": an object whose bound centre is farther from the eye is never tested (0: no limit). Beyond it
        // stand distant clouds and object LOD, whose rare one-frame false culls on Solitude walks (audit265-281, up to 294
        // pixels) were most of the larger ones the audit found, for few draws saved.
        float maxDistance=32768.f;
        bool excludeMoving=true;  // "hiz_exclude_moving": actors and doors never occlude
        uint32_t waitMicros=0;    // "hiz_wait_us": how long culling tests wait for this frame's pyramid (0: never wait)
        bool splitBuild=false;    // "hiz_split_build": build the pyramid on two threads (slower under load: uncapped119)
        // The two gates' startup values; the in-game menu changes them in play (SetMinFrameMs, SetMinYield).
        float minFrameMs=5.f;    // "hiz_min_frame_ms": work only while the smoothed frame time is at least this (0: always)
        float minYield=0.01f;     // "hiz_min_yield": below this share of tested objects hidden, test only in probe bursts (0: always test)
        uint32_t probeInterval=32, probeBurst=4;  // "hiz_probe_interval", "hiz_probe_burst": frames per probe cycle, active frames in it
        // "hiz_visible_retest": an object found visible is tested again after 1 to this many frames (HiZ::VisibleCache), or
        // exactly every this many frames at its own phase with "hiz_verdict_cache"; 0 or 1 tests every object every frame.
        uint32_t visibleRetest=8;
        // "hiz_verdict_cache" (default on): HiZ::VerdictCache in place of HiZ::VisibleCache, two slots per object, and objects
        // that are never candidates (always-draw, no bound, an actor's root) remembered as well. It only ever skips tests of
        // objects that are then drawn. "hiz_hidden_retest" (0, off): a hidden verdict is reused for this many frames while the
        // view stands still (HiZ::ViewShiftPixels at most half a pixel); an occluder that goes away meanwhile leaves what it
        // covered missing for up to that many frames, so it stays off until a lab run accepts that.
        bool verdictCache=true;
        uint32_t hiddenRetest=0;
        // "hiz_still_capture_every" (1, every frame): while the camera stands still (as for hiz_hidden_retest), the depth is
        // captured only every this many frames (at most 16), and the pyramid in use is kept instead of rebuilt from the same
        // grid for up to 16 frames. A camera that moves, a changed projection or a moving reference at the eye captures at once.
        uint32_t stillCaptureEvery=1;
        // "hiz_idle_unhook" (off): the culling hooks (OnVisible, AppendVirtual) leave the game's tables while nothing needs
        // them (Hi-Z idle or paused, no previs, chunk boxes, box test, sun-shadow test or developer logs) and come back
        // before the frame that needs them, ahead of the yield gate's bursts.
        bool idleUnhook=false;
        // "hiz_diagnostics" (developer log): time the culling hooks every 8th frame and name the actors behind widened
        // near exemptions. It costs about 0.01-0.02 ms per frame while Hi-Z is on, so timing runs leave it off.
        bool diagnostics=false;
        // "hiz_audit" (developer, lab): every "hiz_audit_every"-th frame, check every sphere a culler hid against that frame's
        // own depth (Occlusion::Audit) and log the false culls. It draws on the GPU on those frames: timing runs leave it off.
        bool audit=false;
        uint32_t auditEvery=8;
        bool frameLog=false;      // "frame_log": keep every main-view frame's interval for TakeFrameTimes
        // "hiz_ab" (developer): while Hi-Z is on, every block of abFrames frames runs one of four states, in a shuffled
        // order per round of four blocks: off (no capture, nothing culled), as in 1.0, as before (the original occlusion
        // test, no visible-object table, shared statistics counters), and eligibility first (as in 1.0 with the
        // eligibility checks before the visible-object table, as in runtime 5dd7002c). The frame-time and yield gates are
        // ignored. The first abSkip frames of a block are not counted (a stale grid, a cold table, the previous
        // state's last frames still in flight). "hiz_ab_frames", "hiz_ab_skip".
        bool ab=false;
        uint32_t abFrames=60, abSkip=8;
        // "hiz_dump_seconds" (developer, the grid-size study; 0: off): every that many seconds one frame is kept for
        // offline replay (tools/hiz_grid_study.cpp): its main-view culling records every Hi-Z candidate and culls nothing,
        // and its whole depth copy is read back; both go into SkyrimPrecombines_hiz_NNN.bin in the log directory, at most
        // "hiz_dump_max" files.
        float dumpSeconds=0.f;
        uint32_t dumpMax=40;
        // "box_occlusion" (developer, off by default; SE and AE): the GPU box test (Occlusion::Boxes). A geometry whose
        // box was hidden in the newest result is left out of the main view while the eye has moved at most
        // "box_occlusion_max_shift" units since that frame (at most half the larger of the near plane and the near exemption:
        // Boxes::MotionShift) and the result is at most 4 frames old. Results are a frame or two old: turning the view never
        // uncovers anything (occlusion from one eye position does not depend on where it looks; boxes near the screen edge are
        // not tested), moving does, near an occluder's edge. So the depth target is eroded for that shift first
        // (Boxes::kErodeShader): what an eye that far away could see past an edge counts as visible, up to S f k / d texels
        // from an edge at view depth d (f about 500 texels per unit of tangent at 1080p and downsample 2, k 1 to 2.4), and the
        // smaller the shift, the more of the nearer occluders still hide something (16: user, 20 Oct, ground missing through
        // stair and bridge gaps while walking with 32 and no erosion; Precombines.cpp reads the same default). SPS allows 64
        // units, Bottled Shaders a motion margin. The depth target is the rendered area divided by "box_occlusion_downsample"
        // (1-8).
        bool boxes=false;
        float boxMaxShift=16.f;
        uint32_t boxDownsample=2;
        // "box_occlusion_motion_erode" (off): erode for six frames of the last frame's eye motion, 1 unit at least and
        // box_occlusion_max_shift at most (Boxes::ShiftForMotion), instead of always for box_occlusion_max_shift.
        bool boxMotionErode=false;
        // "hiz_chunk_boxes" (default on since 1.0.2): merged chunks are culled by their box (SetChunkBoxes) instead of the
        // sphere around them, which reaches far past pieces spread over a chunk cell: in the main view a box outside a
        // frustum plane is not drawn (the engine's own planes and sign, BSCullingProcess::TestBaseVisibility3 0xD51990),
        // and Hi-Z tests the box (HiZ::Pyramid::OccludedBox).
        bool chunkBoxes=true;
        // "hiz_shadow_casters" (bHiZSunShadows, on by default since 1.0.4; SE and AE): in the sun's shadow passes, a caster is
        // left out when the main view's pyramid shows that no point its shadow can reach is seen: off screen, behind the eye or
        // behind what covers it (Occlusion.cpp ShadowUnseen). It needs this frame's pyramid: while Hi-Z sits out a frame (the
        // gates, no grid) every caster is drawn. Other lights' shadow maps are kept from frame to frame and never culled.
        bool shadowCasters=false;
        // "hiz_shadow_frustum" (off until a lab run): before the pyramid test, a caster is also left out when its bound swept
        // down along the sun as far as its shadow can run cannot touch the main view's frustum widened by 256 units and cut at
        // fShadowDistance + 256 (the Fallout 4 runtime's sun test). It needs no pyramid, so it also works while Hi-Z sits out
        // a frame or is paused; the sun-shadow setting is still required.
        bool shadowFrustum=false;
        // "hiz_shadow_margin": a shadow volume counts as covered only this many view units behind what covers it, so
        // volumetric lighting, which samples a little behind the surfaces it ends at, keeps every shadow it can show.
        float shadowMargin=128.f;
        // "hiz_pass_census" (developer, off by default): count the geometry each culling pass queues for drawing, by pass:
        // the main view, the sun's shadow maps, other lights' shadow maps and everything else (reflections, cubemaps,
        // precipitation). Logged with the statistics; a few nanoseconds per queued geometry.
        bool passCensus=false;
    };
    struct Stats {
        bool enabled=false, calibrated=false;
        // Why Hi-Z is paused while it is switched on: another plugin's occlusion culling (CheckOtherCullers) or the world map.
        bool yielded=false, mapOpen=false;
        uint64_t captures=0, builds=0;
        // Last completed frame.
        uint32_t fadeTested=0, fadeCulled=0, geometryTested=0, geometryCulled=0;
        uint32_t prepareMicros=0, gridAge=0, landed=0;
        uint32_t previsCulled=0;  // geometries previs kept out of the main view in the last frame
        uint32_t referencePrevisCulled=0;  // references (fade nodes, trees) reference previs skipped in the last frame
        uint32_t buildMicros=0;   // pyramid reprojection and mips on the helper thread
        uint64_t lateBuilds=0, skippedFrames=0;  // pyramids finished after their frame; frames the helper was still busy
        uint64_t skippedCaptures=0;  // frames whose depth could not be captured (unusable depth copy or resolution state)
        uint32_t depthWidth=0, depthHeight=0;  // rendered area of the latest capture (dynamic resolution)
        uint32_t movingExcluded=0;  // moving references whose screen bounds the latest capture excluded
        uint64_t movingSkipped=0;   // captures dropped because more moving references were visible than the list holds
        uint64_t eyeExempted=0;     // captures whose near exemption was widened for a moving reference at the eye
        uint64_t eyeAtEye=0, eyeRect=0;  // of those: a reference at the eye; bounds reaching the camera plane
        uint64_t boundsReplaced=0;  // actor root bounds larger than 1.5x the actor's box plus 64 units, replaced by that box
        uint32_t untested=0;        // last frame: main-camera tests made while the frame's pyramid was still being built
        uint32_t skipped=0;         // last frame: recently visible objects not tested again (hiz_visible_retest)
        uint32_t fadeKept=0;        // last frame: fade nodes not skipped whole so their fade stays the engine's (hiz_fade_rule)
        uint64_t waits=0, waitTimeouts=0;  // culling tests that waited for the frame's pyramid; of those, waits that timed out
        uint64_t fastFrames=0;  // frames skipped because the frame rate was above the hiz_min_frame_ms threshold
        uint64_t yieldSkipped=0;  // frames skipped between probe bursts because Hi-Z hid too little (hiz_min_yield)
        float frameMs=0.f;      // smoothed frame time seen by Hi-Z
        // The box test ("box_occlusion"). Last frame: boxes registered; geometries it hid; main-view geometries without a
        // box (no vertex data or another geometry type); boxes not registered because they reach the screen edge or the
        // near plane. The hidden boxes in the result in use, and since the start: box passes drawn, results read back,
        // frames without a usable result because the eye moved too far or the result was too old.
        bool boxes=false;
        uint32_t boxRegistered=0, boxCulled=0, boxNoModel=0, boxEdge=0, boxTableHidden=0;
        uint64_t boxPasses=0, boxReadbacks=0, boxShifted=0, boxStale=0;
        // Of the geometries without a box last frame: another geometry type or no renderer data; vertices still on their
        // way (a GPU copy queued or in flight); vertices that do not fit the model bound. Since the start: boxes made from
        // GPU copies of vertex buffers, copies refused, boxes from the engine's CPU copy, requests dropped, requests
        // waiting now, and geometries without a box by BSGeometry::Type.
        uint32_t boxType=0, boxWaiting=0, boxInvalid=0, boxQueued=0;
        uint64_t boxMeshReads=0, boxMeshInvalid=0, boxCpuBoxes=0, boxMeshDropped=0;
        std::array<uint64_t,16> boxTypes{};
        // "hiz_chunk_boxes", last frame: chunk geometries tested by their box, of those outside the main view's frustum,
        // and those Hi-Z hid by their box.
        uint32_t chunkBoxTested=0, chunkBoxFrustumCulled=0, chunkBoxCulled=0;
        // "hiz_shadow_casters", last frame: shadow-pass candidates tested (references and geometries), those left out of the
        // sun's shadow maps and of the other shadow-casting lights' maps, and the shadow-map cameras known.
        uint32_t shadowTested=0, shadowSunCulled=0, shadowLightCulled=0, shadowCameras=0;
        // "hiz_shadow_frustum", last frame and since the start: of shadowSunCulled, the casters the frustum test alone left out.
        uint32_t shadowFrustumCulled=0;
        uint64_t totalShadowFrustumCulled=0;
        // "hiz_idle_unhook": whether the culling hooks are out of the game's tables now, and how often they went out and back
        // in since the start. "hiz_still_capture_every": captures skipped and pyramids kept while the camera stood still.
        bool hooksOut=false;
        uint64_t unhooks=0, rehooks=0, stillCapturesSkipped=0, stillPyramidsKept=0;
        uint32_t hiddenReused=0;  // "hiz_hidden_retest", last frame: hidden verdicts read from the table instead of tested
        // "hiz_pass_census", last frame: geometries queued for drawing by pass, after this plugin's culling (a plugin that hooked
        // the same culler before this one has already decided; one hooked after it may still leave some out).
        bool census=false;
        uint32_t queuedMain=0, queuedSun=0, queuedLight=0, queuedOther=0;
        // Since the start (window averages: difference two reads): queued geometry by pass (main, sun, other lights, other),
        // shadow-pass tests and culls, and the frames counted; and whether shadow-caster culling is on now.
        std::array<uint64_t,4> totalQueued{};
        uint64_t totalShadowTested=0, totalShadowSunCulled=0, totalShadowLightCulled=0, countedFrames=0;
        // "hiz_pass_census", since the start: sun-shadow geometry of chunks previs keeps out of the main view, and of those the
        // ones sun-shadow culling leaves out (previs-based shadow culling could add at most the difference).
        uint64_t totalSunPrevis=0, totalSunPrevisHiz=0;
        bool shadowCasters=false;
        // Since the start, this plugin's own CPU time for timing windows (difference two reads): TSC ticks and calls of the
        // culling-hook work (Hi-Z test, moving-reference notes, previs lookups) and of the sun-shadow tests, both timed only
        // in the sampled frames (one in 8 while Hi-Z runs, "hiz_diagnostics"), the frames sampled; Prepare (main thread) and
        // Capture (render thread) every frame ("hiz_diagnostics"); the helper's pyramid builds in microseconds and their
        // count. One timing pair's own ticks (subtract per call) and the TSC rate (0 before Install).
        uint64_t costSampledFrames=0, costHookTicks=0, costHookCalls=0, costShadowTicks=0, costShadowCalls=0;
        uint64_t costPrepareTicks=0, costCaptureTicks=0, costBuildMicros=0, costBuilds=0, costTscOverhead=0;
        double costTicksPerMicro=0.0;
        // Since the start ("hiz_diagnostics"): the GPU time of Hi-Z's own GPU work (the depth reduce and its copy to the
        // readback slot) in nanoseconds, and the frames it was measured in (timestamp queries; a frame whose queries
        // were not back yet is left out).
        uint64_t costGpuNanos=0, costGpuSpans=0;
    };
    // At plugin load: installs the hooks (inert until enabled). SE and AE. Hooks another plugin installed first
    // are chained: their entry is called in place of the engine's, and the log names the module that owns each one.
    // main.cpp does not call it on SE and AE when nothing that needs the hooks can run this session (HooksUnneeded: Hi-Z,
    // previs, the box test, developer mode and the lab logs all off); a new setting that needs them must be added there.
    void Install();
    // True when the main draw hooks and the main view's culler (BSGeometryListCullingProcess::AppendVirtual) are
    // installed: previs can then hide chunks from the main camera only.
    bool Installed();
    // Chunk roots that previs hides from the main camera only: their geometry is never appended to the main
    // view, while reflections, shadow maps and cubemaps still draw it. The snapshot keeps every root alive.
    void SetPrevisHidden(std::vector<RE::NiPointer<RE::NiAVObject>> roots);
    // A merged chunk's box in world space: its mesh root (the parent of its one geometry), centre and three orthogonal
    // half-axis vectors. SetChunkBoxes publishes the active chunks' boxes for "hiz_chunk_boxes" (the same snapshot rules
    // as SetPrevisHidden; the snapshot keeps every root alive).
    struct ChunkBox {
        RE::NiPointer<RE::NiAVObject> root;
        float center[3]{}, axes[3][3]{};
    };
    void SetChunkBoxes(std::vector<ChunkBox> boxes);
    // Reference previs (all references, as in Fallout 4): form IDs of references hidden from the main camera, valid
    // while the camera stays within one view cell (edge `size`) of `cell`, the view cell they were computed for.
    // Each frame the camera's own view cell is checked; anywhere else nothing is hidden until the next update.
    void SetReferencePrevisHidden(std::vector<uint32_t> forms,const std::array<int64_t,3>& cell,float size);
    void Configure(const Settings& settings);
    // When a game is loaded or started (other plugins' menus change their settings in play): Hi-Z occlusion pauses while
    // Bottled Shaders' HiZ Occlusion Culling culls or SPS's "Hide occluded objects" is on, and returns to the configured
    // state when neither does. Reported in the log only.
    void CheckOtherCullers();
    // Hi-Z pauses while the world map (MapMenu) is open and resumes when it closes; WatchMenus (kDataLoaded) registers
    // the menu event sink that calls SetMapOpen. Any thread.
    void SetMapOpen(bool open);
    void WatchMenus();
    // Hi-Z on or off from the in-game menu and the Hi-Z shortcut key (through Settings). While another plugin's occlusion
    // culling is on, Hi-Z stays paused and resumes with this value. Any thread.
    void SetEnabled(bool on);
    // The gates "hiz_min_frame_ms" (0-100) and "hiz_min_yield" (0-1), live: read from the next frame. Non-finite values are
    // ignored. Any thread.
    void SetMinFrameMs(float ms);
    void SetMinYield(float share);
    // SetEnabled with the opposite of the value set last; returns whether Hi-Z runs now. Settings does not see this change:
    // the shortcut key and the menu go through Settings::SetBool("bHiZ").
    bool Toggle();
    // Developer: switch the per-geometry test on or off (reference roots are always tested); returns the new state.
    bool ToggleGeometry();
    // Developer: switch the GPU box test ("box_occlusion") on or off; returns the new state.
    bool ToggleBoxes();
    // Sun-shadow culling ("hiz_shadow_casters", bHiZSunShadows) on or off from the in-game menu, live. Any thread.
    void SetShadowCasters(bool on);
    // Developer ("hiz_shadow_toggle_key"): switch sun-shadow culling on or off for this session; returns the new state.
    // Settings does not see this change.
    bool ToggleShadowCasters();
    // Developer ("hiz_probe_key", needs "hiz_diagnostics"): the next frame with a pyramid logs every geometry whose screen
    // rectangle covers the screen centre, with what Hi-Z decided and why. False without diagnostics.
    bool Probe();
    Stats Read();
    // Diagnostics since the previous call (developer log only; each call resets them). Per sampled frame (one in 8):
    // microseconds in the Hi-Z test, in the moving-reference notes and in the previs lookups of the culling hooks, and
    // Hi-Z tests per frame. Of the sampled frames that started a pyramid build and tested: those whose first test came
    // before the pyramid was published, and the mean time from the build start to publication and to the first test.
    struct Cost {
        uint64_t sampledFrames=0, raceFrames=0, raceLost=0;
        double hizMicros=0.0, movingMicros=0.0, previsMicros=0.0, hizCallsPerFrame=0.0, publishMicros=0.0, firstTestMicros=0.0;
        // hizMicros in stages: camera (every call), waiting for the pyramid and the visible-object table (main-camera
        // calls), eligibility and the occlusion test (calls past the table); main-camera calls and calls past the table
        // per sampled frame (candidatesPerFrame, testsPerFrame).
        double stageMicros[4]{}, candidatesPerFrame=0.0, testsPerFrame=0.0;
        float eyeWidest=0.f;  // widest near exemption since the previous call (units)
    };
    Cost ReadCost();
    // "hiz_diagnostics": since the previous call, the render thread's CPU time in Capture (the reduction's dispatch and
    // readback copy) and in Prepare (readback and job hand-off), the helper's pyramid builds, and the reduction's GPU
    // time (timestamp queries; frames whose queries have not come back are left out). Means per call, in microseconds.
    struct CaptureCost {
        uint64_t captures=0, prepares=0, builds=0, gpuSpans=0;
        double captureMicros=0.0, prepareMicros=0.0, buildMicros=0.0, gpuMicros=0.0;
    };
    CaptureCost TakeCaptureCost();
    // "frame_log": the main-view frame intervals (ms) since the previous call, moved into `out` (which is cleared first).
    void TakeFrameTimes(std::vector<float>& out);
    enum class AbState : uint8_t { Off=0, New=1, Old=2, EligibleFirst=3 };
    // One finished block of "hiz_ab": its round, state, counted frames and their times, Hi-Z tests and objects hidden
    // over those frames, and the camera position at its end.
    struct AbBlock {
        uint64_t round=0;
        AbState state=AbState::New;
        uint32_t frames=0;
        double sumMs=0.0, maxMs=0.0;
        uint64_t tested=0, culled=0;
        std::array<float,3> eye{};
    };
    // The blocks finished since the previous call, moved into `out` (cleared first).
    void TakeAbBlocks(std::vector<AbBlock>& out);
}
#endif
