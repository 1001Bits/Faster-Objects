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

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace Precombines {
    // At plugin load: decals (blood splatters) form on objects whose originals are hidden by merging.
    void InstallDecalHook();
    // At plugin load: this plugin's scene changes run on the main thread before each frame's jobs start (SKSE tasks without it).
    void InstallFrameHook();
    void Start();
    void BeforeLoad();
    void AfterLoad();
    // Runs `work` on the main thread at the frame safe point when hooked, else as an SKSE task.
    void ScheduleAtSafePoint(std::function<void()> work);
    // Precombines on or off in play (the in-game menu, the precombines shortcut key; any thread): queued for the frame's safe
    // point (an SKSE task without it), run under the manager's lock; off restores every original object at once, and on in a
    // session that started with them off also reads the runtime bake's cached cells. Never waits for the manager's lock on
    // the caller's thread.
    void SetEnabled(bool on);
    // True after precombines switched themselves off for an error this session, until they are switched on again (the
    // menu's status line). Any thread.
    bool Failed();

    // The cell the player stands in, as precombines see it, for the in-game menu's status section (SmfMenu). Made by
    // RequestCellStatus's work at the frame's safe point (an SKSE task without it) under the manager's lock, then published
    // as a copy; nothing in it points into the game.
    struct CellStatus {
        std::uint64_t serial=0;        // moves on with every status made; 0: none made yet
        bool started=false;            // precombines read their data at data load (false: unsupported game version)
        bool loading=false;            // between a save's load and its first frame
        bool enabled=false;            // precombines on now
        bool failed=false;             // switched themselves off after an error
        bool runtimeBake=false;        // merged cells are taken from the runtime bake this session
        bool previs=false;             // previs on now
        bool inCell=false;             // the player stands in a cell; nothing below is set otherwise
        std::uint32_t cell=0;
        bool interior=false;
        std::string name;              // the cell's, its location's and (exteriors) its worldspace's names, as the game shows them
        std::int32_t x=0, y=0;         // exteriors: the cell's grid coordinates
        bool excluded=false;           // listed in excluded_cells: never merged
        bool attached=false;           // its merged meshes may be placed now
        bool inCache=false;            // the runtime bake's cache index names it
        bool cacheUnread=false;        // in the cache, its parts not read yet
        bool reading=false;            // the cache reader is busy with a requested cell
        std::uint32_t chunks=0;        // merged meshes defined for the cell this session
        std::uint32_t active=0;        // of those, in use now
        std::uint32_t hiddenShapes=0;  // original shapes they stand in for
        std::uint32_t settled=0;       // left original for the rest of the session (a check that cannot change)
        std::uint32_t retrying=0;      // refused for now and tried again later
        std::uint32_t areaActive=0;    // merged meshes in use in every loaded cell
        bool previsTable=false;        // the cell has a previs table
        std::uint32_t previsHidden=0;  // merged meshes previs keeps out of view now (every loaded cell)
        // Why merged meshes were refused since the last load (every loaded cell, most frequent first, at most 4): the checks'
        // own short reasons, as the developer log names them.
        std::vector<std::pair<std::string,std::uint64_t>> reasons;
        std::string cacheFolder;       // UTF-8; empty while the runtime bake is off this session
        bool cacheInData=false;        // the cache folder could not be used, so the cache is under the game's Data folder
    };
    // Asks for a new status of the player's cell: queued for the frame's safe point (an SKSE task without it) once, however
    // often it is asked before it runs. Any thread; takes only the queue's lock.
    void RequestCellStatus();
    // Copies the latest status into `out` when it is newer than out.serial; false when it is not (or none was made). Any
    // thread; takes only the status's own lock, for the copy.
    bool ReadCellStatus(CellStatus& out);
}

// Read-only counters for diagnostics (exported as SkyrimPrecombines_GetStats).
// Times are cumulative wall time spent inside the periodic task (at the frame's safe point, or an SKSE task without it).
struct PrecombinesStats {
    std::uint32_t size;            // caller sets sizeof(PrecombinesStats)
    std::uint32_t version;         // 8 (3: culledRoots in the former reserved slot, previsHidden; 4: Hi-Z occlusion; 5: shadow casters; 6: cost; 7: sun previs census; 8: GPU cost)
    std::uint64_t ticks;
    std::uint64_t tickNanoseconds;
    std::uint64_t tickMaxNanoseconds;  // since the previous read with resetMax
    std::uint64_t attaches;
    std::uint64_t dissolves;
    std::uint32_t activeChunks;
    std::uint32_t hiddenSources;
    std::uint32_t lastTickThread;
    std::uint32_t culledRoots;     // reference roots culled because every shape is merged
    std::uint32_t previsHidden;    // active chunks currently culled by precomputed visibility
    std::uint32_t reserved;
    // Version 4. A caller built against version 3 passes the smaller size and gets version 3.
    std::uint32_t hizEnabled;
    std::uint32_t hizGridAge;      // frames between the depth capture and the camera it was reprojected to
    std::uint64_t hizCaptures;     // depth grids captured when the latest pyramid was built
    std::uint64_t hizBuilds;       // pyramids built (frames culled with Hi-Z)
    std::uint32_t hizFadeTested;   // last complete frame, main camera only
    std::uint32_t hizFadeCulled;
    std::uint32_t hizGeometryTested;
    std::uint32_t hizGeometryCulled;
    std::uint32_t hizPrepareMicros;
    std::uint32_t hizLanded;       // captured texels that landed in the current view
    std::uint32_t previsMainCulled;  // geometries previs kept out of the main view (main-camera previs only)
    std::uint32_t previsReferencesCulled;  // references reference previs kept out of the main view in the last frame
    // Version 5: shadow-caster culling and the pass census ("hiz_shadow_casters", "hiz_pass_census"), counted since the start
    // (difference two reads for a window's per-frame averages).
    std::uint32_t shadowCasters;   // shadow-caster culling on now
    std::uint32_t reserved5;
    std::uint64_t countedFrames;   // frames the totals below were counted over
    std::uint64_t queuedMain;      // geometry queued for drawing after this plugin's culling: the main view,
    std::uint64_t queuedSun;       // the sun's shadow maps,
    std::uint64_t queuedLight;     // other lights' shadow maps
    std::uint64_t queuedOther;     // and every other pass (census only; 0 without it)
    std::uint64_t shadowTested;    // shadow-pass candidates tested
    std::uint64_t shadowSunCulled;    // left out of the sun's shadow maps
    std::uint64_t shadowLightCulled;  // left out of other lights' shadow maps
    // Version 6: this plugin's own CPU time since the start (Occlusion::Stats cost*; difference two reads for a window).
    std::uint64_t costSampledFrames;  // frames whose culling hooks were timed ("hiz_diagnostics": one in 8 while Hi-Z runs)
    std::uint64_t costHookTicks;      // TSC ticks in those frames: Hi-Z tests, moving-reference notes, previs lookups
    std::uint64_t costHookCalls;
    std::uint64_t costShadowTicks;    // TSC ticks in those frames: sun-shadow tests
    std::uint64_t costShadowCalls;
    std::uint64_t costPrepareTicks;   // every frame ("hiz_diagnostics"): Prepare on the main thread
    std::uint64_t costCaptureTicks;   // and Capture on the render thread
    std::uint64_t costBuildMicros;    // the helper's pyramid builds
    std::uint64_t costBuilds;
    std::uint64_t costTscOverhead;    // TSC ticks of one timing pair (subtract per call)
    double costTicksPerMicro;         // TSC rate (0 before Hi-Z's install)
    // Version 7, "hiz_pass_census", since the start: sun-shadow geometry of chunks previs keeps out of the main view, and of
    // those the ones sun-shadow culling leaves out (previs-based shadow culling could add at most the difference).
    std::uint64_t sunPrevis;
    std::uint64_t sunPrevisHiz;
    // Version 8, "hiz_diagnostics", since the start: the GPU time of Hi-Z's own GPU work (depth reduce and readback copy) in
    // nanoseconds and the frames it was measured in.
    std::uint64_t costGpuNanos;
    std::uint64_t costGpuSpans;
};
inline constexpr std::uint32_t kPrecombinesStatsV3Size=static_cast<std::uint32_t>(offsetof(PrecombinesStats,hizEnabled));
inline constexpr std::uint32_t kPrecombinesStatsV4Size=static_cast<std::uint32_t>(offsetof(PrecombinesStats,shadowCasters));
inline constexpr std::uint32_t kPrecombinesStatsV5Size=static_cast<std::uint32_t>(offsetof(PrecombinesStats,costSampledFrames));
inline constexpr std::uint32_t kPrecombinesStatsV6Size=static_cast<std::uint32_t>(offsetof(PrecombinesStats,sunPrevis));
inline constexpr std::uint32_t kPrecombinesStatsV7Size=static_cast<std::uint32_t>(offsetof(PrecombinesStats,costGpuNanos));
