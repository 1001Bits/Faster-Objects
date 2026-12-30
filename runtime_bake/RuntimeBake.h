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

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

// Runtime bake. The first time a cell is attached, its eligible static references are collected from the loaded game
// (the load order's winning records, any plugin), their meshes are read through the resource system (so mesh replacers
// are what gets merged), and the baker (precombine::Bake, linked in) bakes the chunks on a below-normal-priority worker
// thread; "runtime_bake_tool" names an external PrecombineMesh.exe instead (development). Interiors are
// baked nearest-first: room groups ordered by distance from the player are packed into parts, and each part is
// published on its own (Data/SKSE/Plugins/Precombines/RuntimeBake/parts), naming forms by plugin and local ID. A
// SkyrimPrecombines.dll with the hand-off export (SkyrimPrecombines_RuntimeBakePart) activates each part during play;
// without it, only Skyrim.esm records are baked and the parts are merged into Data/SKSE/Plugins/Precombines/<cell>.json
// for the next data load. On unless SkyrimPrecombines.ini sets bRuntimeBake=0, or bEnabled=0 outside developer mode (whose
// key can switch precombines on in play).
namespace RuntimeBake {
    struct Settings {
        bool enabled=false;                 // "runtime_bake", default true in Load (which also needs "enabled" or "developer_mode")
        std::filesystem::path tool;         // "runtime_bake_tool": an external baker; empty (default): in-process
        float chunkSize=4096.f;             // "runtime_bake_chunk_size"
        int lightBudget=6;                  // "runtime_bake_light_budget"; -1 = none
        uint32_t timeoutSeconds=600;        // "runtime_bake_timeout"
        uint32_t firstPartReferences=150;   // "runtime_bake_first_part": references in the first (nearest) part
        uint32_t partReferences=400;        // "runtime_bake_part_size": references in each later part; 0 = one part
        bool prebakeDoors=false;            // "runtime_prebake_doors"
        bool alternateTextures=true;        // "runtime_bake_alternate_textures": statics with alternate textures (MODS) merge
        float doorDistance=768.f;           // "runtime_prebake_door_distance": doors this close to the player count
        // "runtime_bake_detect_llf" (default true): with Community Shaders' Light Limit Fix active, the 7-light limit
        // the budget works around does not apply, so cells are baked without a light budget (fewer chunks).
        bool detectLightLimitFix=true;
        // "runtime_bake_shader_types" (a JSON array; default [0,1,3,11]): the lighting shader types the baker may merge. 0 is
        // the plain lighting shader, 1 environment map (Dwemer metal, complex-material patches such as PGLite's), 3 parallax
        // and 11 multilayer parallax (True PBR coat); each merges only shapes with identical serialized materials. [0] is
        // 1.0.0's set: a tester's PGLite meshes in Understone Keep left 4,284 shapes original (regress246, draws -1..-12%;
        // regress248 with all four: -32..-77%).
        std::vector<uint32_t> shaderTypes{0,1,3,11};
        // "runtime_bake_vertex_cache" (lab only, off): each chunk's triangles reordered for the GPU's post-transform vertex cache
        // (Forsyth). Offline on vanilla dungeon/architecture meshes it means 19-26% fewer vertex shader runs (17 Nov).
        bool vertexCache=false;
        // "runtime_bake_nonstatics": furniture, containers and lights with a model merge their drawn shapes as statics do,
        // while each reference keeps its own 3D (activation, collision, the light, effects). Only shapes the baker accepts
        // merge (no controllers, no effect shaders, no animated nodes), and the plugin validates each like a static's.
        bool nonStatics=false;
        // "runtime_bake_effect_shaders": additive effect shapes (light shafts, dust and glow cards) merge too, only with the
        // same effect material and blend state; additive blending makes their draw order irrelevant.
        bool effectShaders=false;
        // Previs for interiors, rendered after a cell's chunks (generator/VisibilityEstimate.cpp on the GPU).
        bool previs=false;                  // "runtime_previs"
        std::filesystem::path previsTool;   // "runtime_previs_tool"; default Data/SKSE/Plugins/Precombines/VisibilityEstimate.exe
        std::string previsGpu="hardware";   // "runtime_previs_gpu": "hardware", "warp", or "" for the CPU rasterizer
        // "runtime_previs_face_size": cube-map face resolution; 0 the method's own (cells 256, try 512; render 128).
        int previsFaceSize=0;
        double previsGpuDuty=0.5;           // "runtime_previs_gpu_duty": share of time the bake keeps the GPU busy
        uint32_t previsTimeoutSeconds=14400; // "runtime_previs_timeout": a background job on a busy GPU can take an hour
        // "runtime_previs_method": "cells" (Fallout 4's design, tables of schema 2: view cells where a camera can stand, the
        // corners, top, bottom, centre and standing samples of each, eroded depth cubes, a chunk hidden only when every sample
        // hides every box of it, then a ray check), "render" (schema 1: cube maps at nine points per view cell, looked up with
        // the 26 neighbours) or "portals" (schema 1: a voxel cell-and-portal graph answers each point; Ustengrav02: 240 s
        // against 1,204 s for the paced GPU render).
        std::string previsMethod="cells";
        int previsThreads=4;                // "runtime_previs_threads": portal-method and cells-method CPU threads (idle priority)
        int previsGuard=32;                 // "runtime_previs_guard": cells: pixels past each cube face edge
        double previsNearDistance=512.0;    // "runtime_previs_near_distance": cells: chunks this close to a view cell stay drawn
        // "runtime_previs_shadow_lights": cells: keep the chunks inside every shadow light that reaches the view cell or a chunk
        // it shows. Only needed where previs hides chunks from every pass (without the main-camera culling hooks); the tables
        // record it, and the precombine plugin uses a table without it only through those hooks.
        bool previsShadowLights=false;
        // "runtime_previs_exterior": exteriors too (with "runtime_previs"): each camera cell's view cells against the
        // chunks within two cells, with their references and terrain as occluders (see ExteriorPrevisWorker).
        bool previsExterior=false;
        // "runtime_bake_any_core" (default true): the bake's threads and the previs tool's process keep their low priority
        // but leave Windows power throttling, so on a hybrid processor they may run on any idle core instead of waiting for
        // an efficiency core the game keeps busy (BakeSystem::AnyCoreThread).
        bool anyCore=true;
        // "bake_min_free_disk_mb" (default 4096; 0 = no check): no new cell is baked while the cache drive has less free
        // space; those cells wait and bake once space is free again. Nothing is ever deleted for it.
        uint32_t minFreeDiskMB=4096;
        // "cache_compress" (default false): each finished chunk mesh is stored LZX-compressed (Windows' file compression, as
        // "compact /exe:lzx"), on an NTFS cache drive only, before any reader knows the file.
        bool compress=false;
        // "runtime_bake_cpu_duty" (shipped INI: fBakeCpuDuty, default 1.0): share of one CPU core the background baker and
        // chunk preloader use during live play (0.05..1.0). Below 1.0 they also run at THREAD_PRIORITY_IDLE and sleep
        // between mesh reads, model analyses and chunk builds to keep short-term FPS smooth in uncached areas.
        float cpuDuty=1.0f;
        // "runtime_bake_menu_boost" (default true): while the game is paused in a menu or loading screen, temporarily lift
        // the CPU duty cap to 1.0 so uncached cells catch up without affecting gameplay FPS.
        bool menuBoost=true;
    };

    // A form as plugin file plus local form ID: stable across load orders, resolved by the precombine plugin.
    struct FormKey {
        std::string plugin;
        uint32_t local=0;
    };

    // One eligible reference, copied out of the game on a task thread; the worker never touches game objects.
    struct Reference {
        uint32_t ref=0, base=0;             // runtime form IDs (this load order)
        FormKey refKey, baseKey;
        std::string model;                  // lowercase, '/' separators, relative to meshes/
        std::array<float,3> position{}, rotation{};
        float scale=1.f;
        std::string roomGroup;              // interiors: the loaded root's parent chain, hashed; plus the enable parent
        FormKey enableParent;               // empty plugin: none
        bool enableOpposite=false;
        // The base's alternate textures (MODS) as the scene's "alternate_textures" JSON array, dumped; empty: none. The
        // baker merges the swapped shapes with the swapped textures (PrecombineMeshCore applyTextureSwaps).
        std::string alternateTextures;
        // Shape path ("name/name", as the baker's "path") -> the static lights the engine gave that shape at gather time,
        // by name (LightGroups; spheres in Job::lightSpheres): the baker keeps a shape out of a chunk whose other members
        // hold a light that reaches it but is not its own. Shapes without such lights are not listed.
        std::map<std::string,std::vector<std::string>> lightGroups;
        // Record flag 0x200 on the reference or its base: hidden from the local map. The baker keeps such references in
        // chunks of their own and sets the chunk shader's Hide_On_Local_Map flag.
        bool hiddenOnLocalMap=false;
        // Empty for a static; "furniture", "container" or "light" for a non-static ("runtime_bake_nonstatics").
        std::string kind;
    };

    struct Job {
        uint32_t cell=0;
        FormKey cellKey;
        std::string editorID;
        bool interior=true;
        uint32_t worldspace=0;              // exteriors
        FormKey worldspaceKey;
        std::string worldspaceEditorID;
        std::array<int32_t,2> grid{};
        std::vector<Reference> references;
        // x, y, z, radius (base + XRDS): one per placed light reference, in value order. Interiors: the cell's lights;
        // exteriors: those of the cell and of its attached neighbours that can reach its chunks (Exterior::LightReachesCell).
        std::vector<std::array<double,4>> lights;
        // The lights the cache key covers: interiors all of them, exteriors the cell's own, so the neighbours that happened
        // to be loaded when the cell was gathered do not change its key.
        std::vector<std::array<double,4>> keyLights;
        // The spheres of the lights named in the references' lightGroups: a placed light's record sphere (x, y, z, base +
        // XRDS), else its live position and radius.
        std::map<std::string,std::array<double,4>> lightSpheres;
        uint32_t skippedWithout3D=0;
        uint32_t skippedRuntimeMaterial=0;  // live material differs from the NIF (runtime snow): left original
        std::array<float,3> origin{};       // nearest-first: the player at gather time, or a door's arrival point
        double distance=0;                  // queue order: exteriors by distance from the player at gather time
        bool prebake=false;                 // a load door's destination, gathered before the player enters
        // Exterior previs: a cell with nothing to merge (under two eligible references) or with a shipped manifest is
        // still handed to the exterior previs thread for its terrain, navmesh and occluders, so its neighbours' camera
        // cells can be rendered (regress156: such cells kept the cell around Whiterun's marker from ever being rendered).
        bool previsOnly=false;
        std::vector<std::array<float,9>> navTriangles;  // previs: the cell's live navmesh triangles (world xyz x 3)
        std::vector<float> terrain;         // exterior previs: 33 x 33 heights from the cell's south-west corner (empty: none)
        // Exterior previs: static references that occlude but are not merged (visible when distant, a material or
        // alternate textures, links): see Occluder.
        std::vector<Reference> occluders;
    };

    // Pure helpers, testable without the game.
    std::string NormalizeModel(std::string model);
    std::string HashHex(const void* data,size_t size,uint64_t seed=14695981039346656037ull);
    // A cell's bake inputs, hashed: the baker's output version, the settings, the references, the meshes and, with a light
    // budget, the lights; independent of the order the game lists references and lights in. `parts`, when given, gets a
    // hash of each kind of input for the log, so a cell baked again in every session shows which input changed; `input`
    // the hashed text itself.
    std::string CacheKey(const Job& job,const std::vector<std::pair<std::string,std::string>>& meshHashes,const Settings& settings,
                         std::string* parts=nullptr,std::string* input=nullptr);
    // Indices into job.references, one list per part, each in the references' original order. Interiors: whole room
    // groups ordered by their nearest reference's distance from job.origin, packed into a first part of at least
    // `first` references and later parts of at least `later` (0: one part). Exteriors: one part. Because the baker
    // bins by material, grid and room group, a part produces exactly the chunks the whole-cell bake makes for its
    // groups (nearest_first.py checks this byte for byte for Ustengrav02).
    std::vector<std::vector<size_t>> PlanParts(const Job& job,size_t first,size_t later);
    // File-name key of a cell: its form ID (8 hex) for a Skyrim.esm cell, otherwise FNV-1a of "<plugin>|<local>" (16 hex).
    std::string CellKey(const FormKey& cell);

    // The Light Limit Fix that is active this session ("Community Shaders Light Limit Fix" or "LightLimitFix.dll"), empty
    // when none; valid from kDataLoaded. It shades point lights from clustered lists instead of each geometry's own.
    std::string ActiveLightLimitFix();

    void Configure(const Settings& settings);
    // SKSE kDataLoaded: starts the poller and worker when enabled. A cache folder that cannot be created leaves the bake
    // off for the session, logged; nothing is thrown for it.
    void Start();
    // SKSE kDataLoaded: reads the runtime-bake settings from SkyrimPrecombines.ini, then Configure and Start
    // (BakePlugin.cpp).
    void Load();
    // SKSE kPreLoadGame / kNewGame: clears per-session settle/skip state so cells can be re-evaluated in the new load.
    void OnLoad();
    // Live CPU duty-cycle throttle (0.05..1.0; 1.0 = full speed). Safe from any thread.
    void SetCpuDuty(float duty);
    float CpuDuty();
    // Updated by the main thread: while paused in menus/loading screens and menuBoost is enabled, duty lifts to 1.0.
    void SetMenuPaused(bool paused);
    // Cooperative pacer called by background bake/preload workers after each work unit (outside any lock).
    void PaceWork(std::chrono::steady_clock::time_point& stepStart,double& sleepDebtUs);
}
