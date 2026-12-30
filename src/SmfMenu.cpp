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

#include "SmfMenu.h"
#include "Occlusion.h"
#include "Precombines.h"
#include "Settings.h"

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <format>
#include <string>
#include <string_view>

// SKSE Menu Framework (Nexus SE 120352, QTR-Modding/SKSE-Menu-Framework-3; version 2 has the same exports) draws its Mod
// Control Panel with Dear ImGui and exports the cimgui functions (igCheckbox, ...) next to its own (AddSectionItem). The
// few used here are looked up by name rather than through the framework's header, whose ImGui wrappers call whatever
// GetProcAddress returns: nothing is linked, a missing DLL or export only leaves the page out, and no pointer that was
// not found is ever called. Only export names and their C signatures are declared (cimgui, Dear ImGui 1.90).
//
// The page shows Settings: each frame it reads it, and a change goes to Settings at once (live options apply, the INI is
// written in the background). The framework calls a page once per frame, inside its ImGui frame on the game's render
// thread and only while that page is open, so the page takes nothing but the Settings lock (and reads Precombines::Failed,
// an atomic), never stateMutex, and does no file I/O. Its cell section asks for the player's cell's status a few times a
// second (Precombines::RequestCellStatus, made at the frame's safe point) and copies the latest one under the status's own
// lock; Hi-Z's counters are atomics (Occlusion::Read). The page is named after the mod ("Faster Objects"); the DLL, INI and log keep the SkyrimPrecombines name.
namespace SmfMenu {
    namespace {
        using RenderFunction=void(__stdcall*)();
        using TextV=void(*)(const char*,va_list);

        // Every flags argument is 0, because flag values differ between ImGui versions: Settings clamps what a slider's
        // Ctrl+click entry gives, and the text field is committed when it loses focus.
        struct Api {
            void(*AddSectionItem)(const char* path,RenderFunction render)=nullptr;
            bool(*Checkbox)(const char* label,bool* value)=nullptr;
            bool(*SliderFloat)(const char* label,float* value,float min,float max,const char* format,int flags)=nullptr;
            bool(*InputText)(const char* label,char* buffer,std::size_t size,int flags,void* callback,void* user)=nullptr;
            bool(*IsItemActive)()=nullptr;
            bool(*IsItemDeactivatedAfterEdit)()=nullptr;
            TextV SetItemTooltipV=nullptr;
            TextV TextWrappedV=nullptr;
            TextV TextDisabledV=nullptr;
            void(*SeparatorText)(const char* label)=nullptr;
            void(*Spacing)()=nullptr;
        };
        Api api;  // complete before the page is added (Register), read only by its callback

        template<class F> bool Resolve(REX::W32::HMODULE module,const char* name,F& out) {
            out=reinterpret_cast<F>(REX::W32::GetProcAddress(module,name));
            if(!out) logger::info("SKSE Menu Framework has no {}; no menu page",name);
            return out!=nullptr;
        }

        // ImGui's text functions take a printf format; text always goes in as its argument, so a '%' in it is shown.
        void CallV(TextV f,const char* fmt,...) { va_list a; va_start(a,fmt); f(fmt,a); va_end(a); }
        void Tooltip(const char* help) { CallV(api.SetItemTooltipV,"%s",help); }

        // A setting's row: its shipped INI name (Settings' id), label and help, and what its status line (when
        // Settings::Status has one) starts with.
        struct Row { const char* name; const char* label; const char* help; const char* status="Status"; };
        // On is live, with one limit: the runtime bake reads bEnabled once, at startup (Precombines ReadSettings,
        // BakePlugin), so in a game started with it off (bRuntimeBake=1, no developer_mode) switching it on shows the cells
        // merged before (Precombines ResumeRuntimeHandOff) and merges new ones only after a restart; off in play leaves the
        // bake running until then. Settings::Status names both.
        constexpr Row kEnabled{"bEnabled","Precombined meshes",
            "Draws each cell's static objects as a few merged meshes, for fewer draw calls. Applies at once. Off: the original objects come back at "
            "once, and merging new cells stops after a restart. If the game started with it off, cells not merged before are merged only after a "
            "restart.","Precombines status"};
        // bRuntimeBake=0 also keeps the cells merged before from being read (Precombines ReadRuntimeParts), and the release
        // ships none, so it switches off what precombines draw.
        constexpr Row kRuntimeBake{"bRuntimeBake","Runtime bake: merge and use cells (restart)",
            "Merges each cell in the background the first time you visit it, from your own load order and meshes, and uses the cells merged before. "
            "Off: no cell is merged or used, so precombined meshes have nothing to draw. Applies after you restart the game."};
        constexpr Row kBakeCpuDuty{"fBakeCpuDuty","Runtime bake CPU limit",
            "Share of one CPU core the background baker and chunk preloader use during play (1.00 = full speed; lower values such as 0.25 bake slower "
            "for smoother FPS when entering new uncached areas, while still catching up at full speed while paused in menus). Applies immediately."};
        constexpr Row kCacheFolder{"sCacheFolder","Cache folder (restart)",
            "Where merged cells are kept. Empty: %LOCALAPPDATA%\\FasterObjects, outside the game and Mod Organizer 2. Or a full path, "
            "such as C:\\Games\\SkyrimPrecombinesCache. %MO2% (your Mod Organizer 2 instance's folder), %VORTEX% (Vortex's staging "
            "folder) and other variables such as %USERPROFILE% can be part of it, for example %MO2%\\FasterObjectsCache. Applies "
            "after you restart the game."};
        // On SE and AE a game started with bHiZ=0 may run without the Hi-Z hooks (main.cpp HooksUnneeded): turning it on
        // then waits for a restart, which Settings::Status says.
        constexpr Row kHiZ{"bHiZ","Hi-Z occlusion culling",
            "Objects completely hidden behind walls, rocks and buildings are not drawn. Applies immediately, or after a restart if the game started "
            "with it off.","Hi-Z status"};
        constexpr Row kMinFrameMs{"fHiZMinFrameMs","Minimum frame time",
            "Hi-Z works only while a frame takes at least this long (5 ms is about 200 FPS), where it pays off. 0: always. Applies immediately."};
        // Sun-shadow culling needs Hi-Z's depth of this frame (Occlusion ShadowUnseen); Settings::Status says when Hi-Z is off.
        constexpr Row kSunShadows{"bHiZSunShadows","Sun shadows",
            "Objects whose sun shadow could only fall where you cannot see (behind walls, buildings or terrain) are not drawn into the sun's "
            "shadow maps. Works while Hi-Z works. Applies immediately."};
        constexpr Row kMinYield{"fHiZMinYield","Minimum share hidden",
            "Hi-Z tests every frame only while it hides at least this share of the objects it tests (0.010 = 1%); otherwise it tests a few frames now "
            "and then. 0: always. Applies immediately."};
        // VRDepthCulling::Install: Community Shaders, or bDepthBufferCulling=0 in the player's SkyrimVR.ini, leaves the game's
        // culling alone, and an fMinOccludeeBoxExtent there wins over the extent.
        constexpr Row kDepthCulling{"bDepthCulling","Game's occlusion culling (restart)",
            "Skyrim VR's own occlusion culling (bDepthBufferCulling), which the game ships switched off. With Community Shaders installed, Community "
            "Shaders manages it instead; bDepthBufferCulling=0 under [VRPerformance] in SkyrimVR.ini keeps it off. Applies after you restart the game."};
        constexpr Row kMinExtent{"fMinOccludeeExtent","Smallest tested object (restart)",
            "Each tested box is at least twice this thick (the value is a half-size; default 10), so thin objects are hidden less often. Not used when "
            "SkyrimVR.ini sets fMinOccludeeBoxExtent, or with Community Shaders. Applies after you restart the game."};

        // "<label>##<name>": the label shown and an ID unique on the page, without an allocation each frame.
        struct Id {
            char text[128];
            explicit Id(const Row& row) { *std::format_to_n(text,sizeof text-1,"{}##{}",row.label,row.name).out='\0'; }
        };

        // Under a row, what Settings::Status says about it now (a change that waits for a restart, Hi-Z hooks missing);
        // nothing when it says nothing.
        void Note(const Row& row) {
            const auto status=Settings::Status(row.name);
            if(status.empty()) return;
            CallV(api.TextDisabledV,"%s",std::format("{}: {}",row.status,status).c_str());
        }

        // Rows are drawn only for what has an effect on this game and install (Settings::Available). Precombines that switched
        // themselves off after an error show unticked, as the game has them (bEnabled stays on), so one click retries (on
        // clears the error) and none writes bEnabled=0.
        void Toggle(const Row& row) {
            if(!Settings::Available(row.name)) return;
            bool value=Settings::GetBool(row.name) && !(&row==&kEnabled && Precombines::Failed());
            if(api.Checkbox(Id(row).text,&value)) Settings::SetBool(row.name,value);
            Tooltip(row.help);
            Note(row);
        }

        // Set on every frame the slider moves, so a live gate follows the drag; the INI is written 300 ms after the last.
        void Slider(const Row& row,float min,float max,const char* format) {
            if(!Settings::Available(row.name)) return;
            float value=Settings::GetFloat(row.name);
            if(api.SliderFloat(Id(row).text,&value,min,max,format,0)) Settings::SetFloat(row.name,value);
            Tooltip(row.help);
            Note(row);
        }

        // ImGui keeps its own copy of the text while the field has focus, and the change is committed when it loses it.
        // Otherwise the field shows the stored value, loaded again whenever a setting changed (also the text Settings
        // cleaned up), after a refused change, and when the focus went without a commit (the panel closed).
        void CacheFolder(const Row& row) {
            if(!Settings::Available(row.name)) return;
            static char buffer[1025]{};  // Settings refuses more than 1024 bytes, so a stored value always fits
            static std::uint64_t loaded=~0ull;
            static bool editing=false;
            if(!editing && Settings::Generation()!=loaded) {
                loaded=Settings::Generation();  // first: a change between the two reads loads again next frame
                const auto text=Settings::GetString(row.name);
                const auto size=std::min(text.size(),sizeof buffer-1);
                std::memcpy(buffer,text.data(),size);
                buffer[size]='\0';
            }
            api.InputText(Id(row).text,buffer,sizeof buffer,0,nullptr,nullptr);
            const bool active=api.IsItemActive();
            if(api.IsItemDeactivatedAfterEdit()) { if(!Settings::SetString(row.name,buffer)) loaded=~0ull; }
            else if(editing && !active) loaded=~0ull;
            editing=active;
            Tooltip(row.help);
            Note(row);
        }

        // ---- The cell you stand in ----
        // The checks' short reasons (Precombines.cpp Attach, LightConflict) in a player's words.
        const char* ReasonText(std::string_view reason) {
            if(reason=="record changed or unavailable") return "a mod or a script changed, moved or removed one of the objects";
            if(reason=="3D not attached" || reason=="source changed during load") return "the objects were still loading";
            if(reason=="shape, transform or visibility differs") return "an object moved, was hidden or looks different from when the cell was merged";
            if(reason=="source mesh differs") return "an object's mesh changed since the cell was merged";
            if(reason=="different room parents") return "the objects belong to different rooms";
            if(reason=="chunk mesh differs" || reason=="chunk file holds other blocks" || reason=="model load failed" || reason=="model clone failed")
                return "a merged mesh file is damaged or could not be loaded";
            if(reason=="source material changed at runtime (snow or texture swap)") return "an object's look changed in play (snow or a texture swap)";
            if(reason=="more than four shadow lights across the sources" || reason=="a source would gain a light the engine kept off it")
                return "merging would change how the objects are lit";
            if(reason=="chunk placement failed" || reason=="lighting scene unavailable") return "the game was not ready to place them";
            return "other checks (see SkyrimPrecombines.log)";
        }

        std::string Merged(const Precombines::CellStatus& s) {
            if(!s.started) return "not running this session (see SkyrimPrecombines.log)";
            if(s.failed) return "off after an error (see SkyrimPrecombines.log); tick Precombined meshes to try again";
            if(!s.enabled) return "off (Precombined meshes is unticked)";
            if(s.excluded) return "not merged: this cell is excluded in SkyrimPrecombines.ini";
            if(s.chunks>0) {
                std::string out=s.active>0 ? std::format("merged: {} of its {} merged meshes are in use, in place of {} original shapes",s.active,s.chunks,s.hiddenShapes)
                                           : std::format("merged into {} merged meshes, none in use yet",s.chunks);
                const auto placed=s.active+s.settled+s.retrying;
                const auto waiting=s.chunks>placed ? s.chunks-placed : 0u;
                if(waiting) out+=std::format("; {} waiting to be placed",waiting);
                if(s.retrying) out+=std::format("; {} refused for now and tried again shortly",s.retrying);
                if(s.settled) out+=std::format("; {} keep the original objects until you load a save",s.settled);
                return out;
            }
            if(s.inCache)
                return s.reading || s.cacheUnread ? "merged before; reading it from the cache"
                                                  : "merged before, but its cached files could not be used; it is merged again in the background (see SkyrimPrecombines.log)";
            if(!s.runtimeBake)
                return Settings::GetBool("bRuntimeBake") ? "not merged: new cells are merged after you restart the game"
                                                         : "not merged: Runtime bake is unticked";
            return "not merged yet: cells are merged in the background after your first visit, and a cell with too few objects to merge stays "
                   "as it is (SkyrimPrecombines.log names which)";
        }

        // Several reasons can read alike; each is named once, most frequent first.
        std::string Refusals(const Precombines::CellStatus& s) {
            std::string out;
            std::vector<const char*> named;
            for(const auto& [reason,count]:s.reasons) {
                const char* text=ReasonText(reason);
                if(std::find(named.begin(),named.end(),text)!=named.end()) continue;
                named.push_back(text);
                if(!out.empty()) out+="; ";
                out+=text;
            }
            return out;
        }

        std::string Previs(const Precombines::CellStatus& s) {
            if(REL::Module::IsVR()) return "not available in Skyrim VR";
            if(!s.previs) return "off";
            return s.previsTable ? std::format("on: this cell has visibility data ({} merged meshes out of sight are skipped now)",s.previsHidden)
                                 : std::string("on, but this cell has no visibility data");
        }

        // Hi-Z from its own counters: what changed between two looks a few frames apart says which gate holds it.
        enum class HiZState { Unavailable, Off, Restart, NotRunning, Paused, Checking, Working, Sparse, Fast, Starting, Idle };
        struct HiZView {
            HiZState state=HiZState::Checking;
            std::string text;
        };
        HiZView HiZ(const Occlusion::Stats& now,const Occlusion::Stats* before) {
            if(!Settings::Available("bHiZ")) return {HiZState::Unavailable,"not available in this game"};
            if(!Settings::GetBool("bHiZ")) return {HiZState::Off,"off (Hi-Z occlusion culling is unticked)"};
            if(!Occlusion::Installed()) {
                const auto status=Settings::Status("bHiZ");
                if(status.find("restart")!=std::string::npos) return {HiZState::Restart,"off until you restart the game"};
                return {HiZState::NotRunning,"not running (see SkyrimPrecombines.log)"};
            }
            if(!now.enabled && now.mapOpen) return {HiZState::Paused,"paused while the world map is open"};
            if(!now.enabled)
                return {HiZState::Paused,now.yielded ? "paused: another mod's occlusion culling is on (SPS \"Hide occluded objects\" or Bottled "
                                                       "Shaders' HiZ Occlusion Culling)"
                                                     : "paused"};
            if(!before) return {HiZState::Checking,"checking..."};
            const auto builds=now.builds-before->builds, fast=now.fastFrames-before->fastFrames, sparse=now.yieldSkipped-before->yieldSkipped;
            const auto tested=now.fadeTested+now.geometryTested, culled=now.fadeCulled+now.geometryCulled;
            if(builds>0 && sparse<=builds) return {HiZState::Working,std::format("working: it hid {} of the {} objects it tested last frame",culled,tested)};
            if(sparse>0)
                return {HiZState::Sparse,std::format("tests only now and then: it hides less than {:.1f}% of what it tests here (Minimum share hidden)",
                                                     Settings::GetFloat("fHiZMinYield")*100.f)};
            if(fast>0)
                return {HiZState::Fast,std::format("waiting: frames take {:.1f} ms here, under the {:.1f} ms Minimum frame time, where it would not pay off",
                                                   now.frameMs,Settings::GetFloat("fHiZMinFrameMs"))};
            if(!now.calibrated) return {HiZState::Starting,"starting: it has not read the game's depth yet"};
            return {HiZState::Idle,"on, but idle right now (no frame was tested since the last look; the game may be paused)"};
        }

        std::string SunShadows(const Precombines::CellStatus& s,const HiZView& hiz,const Occlusion::Stats& now) {
            if(!Settings::GetBool("bHiZSunShadows")) return "off (Sun shadows is unticked)";
            if(hiz.state==HiZState::Checking) return "checking...";
            if(hiz.state!=HiZState::Working && hiz.state!=HiZState::Sparse) return "paused while Hi-Z occlusion culling is not working";
            if(s.interior || now.shadowCameras==0) return "nothing to do here (no sun shadows)";
            return std::format("working: {} objects were left out of the sun's shadows last frame",now.shadowSunCulled);
        }

        // Render thread only. Refreshed every 30 frames the page is drawn; a look more than a second after the last starts
        // the counters afresh, so the page closed for a while never compares across that time.
        struct CellView {
            Precombines::CellStatus status;
            Occlusion::Stats hiz;
            bool haveHiz=false;
            std::uint32_t age=0;
            std::chrono::steady_clock::time_point lastFrame{};
            std::vector<std::string> lines;
        };
        CellView cellView;

        void RefreshCell() {
            auto& v=cellView;
            Precombines::ReadCellStatus(v.status);
            const auto& s=v.status;
            const auto hizNow=Occlusion::Read();
            const auto hiz=HiZ(hizNow,v.haveHiz ? &v.hiz : nullptr);
            v.hiz=hizNow; v.haveHiz=true;
            v.lines.clear();
            if(s.serial==0) { v.lines.emplace_back("Reading..."); return; }
            if(s.loading) { v.lines.emplace_back("Waiting for the game to finish loading."); return; }
            if(!s.inCell) { v.lines.emplace_back("Load a save to see what Faster Objects does in the cell you stand in."); return; }
            const auto where=s.name.empty() ? std::string(s.interior ? "an unnamed interior" : "an unnamed exterior cell") : s.name;
            v.lines.push_back(s.interior ? std::format("Cell: {} (interior)",where) : std::format("Cell: {} ({}, {})",where,s.x,s.y));
            v.lines.push_back("Merged meshes: "+Merged(s));
            if(s.started && s.enabled && !s.excluded && s.chunks>0 && (s.settled || s.retrying || s.active==0))
                if(const auto why=Refusals(s);!why.empty()) v.lines.push_back("Why some were refused (loaded cells, since the last load): "+why);
            if(!s.interior && s.started && s.enabled) v.lines.push_back(std::format("Loaded area: {} merged meshes in use",s.areaActive));
            v.lines.push_back("Previs: "+Previs(s));
            v.lines.push_back("Hi-Z occlusion culling: "+hiz.text);
            if(hiz.state!=HiZState::Unavailable && Settings::Available(kSunShadows.name)) v.lines.push_back("Sun shadows: "+SunShadows(s,hiz,hizNow));
            if(!s.cacheFolder.empty())
                v.lines.push_back(s.cacheInData ? std::format("Cache folder: {} (the cache folder set could not be used; see SkyrimPrecombines.log)",s.cacheFolder)
                                                : std::format("Cache folder: {}",s.cacheFolder));
        }

        void CellSection() {
            auto& v=cellView;
            const auto now=std::chrono::steady_clock::now();
            if(now-v.lastFrame>std::chrono::seconds(1)) { v.age=0; v.haveHiz=false; }
            v.lastFrame=now;
            // The status asked for now is made at the next safe point, so it is in the next refresh; the first look also
            // asks again a few frames later, to fill the page soon after it opens.
            if(v.age%30==0 || v.age==4) Precombines::RequestCellStatus();
            if(v.age%30==0 || v.age==6) RefreshCell();
            ++v.age;
            for(const auto& line:v.lines) CallV(api.TextWrappedV,"%s",line.c_str());
        }

        // A page that fails leaves out the rest of that frame's page; it is logged once, and nothing reaches the framework.
        void Failed(const char* what) {
            static bool logged=false;  // the render thread only
            if(logged) return;
            logged=true;
            logger::warn("SKSE Menu Framework page: {}; the rest of the page is left out while this happens",what);
        }

        void __stdcall RenderSettings() {
            try {
                static const std::string intro=
                    std::format("Faster Objects {}. Changes are saved to Data\\SKSE\\Plugins\\SkyrimPrecombines.ini.",Settings::Version());
                CallV(api.TextDisabledV,"%s",intro.c_str());
                if(Settings::SaveFailed())
                    CallV(api.TextWrappedV,"%s","Not saved: SkyrimPrecombines.ini could not be written (see SkyrimPrecombines.log). The changes last until you "
                        "quit; the next change tries again.");
                api.SeparatorText("Precombines");
                Toggle(kEnabled);
                Toggle(kRuntimeBake);
                Slider(kBakeCpuDuty,0.05f,1.0f,"%.2f");
                CacheFolder(kCacheFolder);
                // Settings::Available decides: hidden where Hi-Z cannot run in this game (Skyrim VR without hiz_vr); on SE and
                // AE without the hooks at startup the rows stay, and the status line names the restart.
                if(Settings::Available(kHiZ.name)) {
                    api.SeparatorText("Occlusion culling");
                    Toggle(kHiZ);
                    Toggle(kSunShadows);
                    Slider(kMinFrameMs,0.f,20.f,"%.1f ms");
                    Slider(kMinYield,0.f,0.1f,"%.3f");
                }
                if(REL::Module::IsVR()) {
                    api.SeparatorText("Skyrim VR");
                    Toggle(kDepthCulling);
                    Slider(kMinExtent,0.f,100.f,"%.0f");
                }
                api.SeparatorText("The cell you stand in");
                CellSection();
                api.Spacing();
                if(Settings::RestartPending()) CallV(api.TextWrappedV,"%s","Restart the game to apply the changes marked (restart) or noted above.");
            } catch(const std::exception& e) { Failed(e.what()); } catch(...) { Failed("unknown error"); }
        }
    }

    void Register() {
        try {
            const auto module=REX::W32::GetModuleHandleW(L"SKSEMenuFramework.dll");
            if(!module) { logger::info("SKSE Menu Framework not loaded; no menu page"); return; }
            Api found;
            const bool complete=Resolve(module,"AddSectionItem",found.AddSectionItem) && Resolve(module,"igCheckbox",found.Checkbox) &&
                Resolve(module,"igSliderFloat",found.SliderFloat) && Resolve(module,"igInputText",found.InputText) &&
                Resolve(module,"igIsItemActive",found.IsItemActive) && Resolve(module,"igIsItemDeactivatedAfterEdit",found.IsItemDeactivatedAfterEdit) &&
                Resolve(module,"igSetItemTooltipV",found.SetItemTooltipV) &&
                Resolve(module,"igTextWrappedV",found.TextWrappedV) && Resolve(module,"igTextDisabledV",found.TextDisabledV) &&
                Resolve(module,"igSeparatorText",found.SeparatorText) && Resolve(module,"igSpacing",found.Spacing);
            if(!complete) return;
            api=found;
            // Once, at kPostLoad: the framework's menu tree has no lock, and nothing renders yet. The framework splits the
            // path at '/' (section, then page), so the names hold no other.
            api.AddSectionItem("Faster Objects/Settings",RenderSettings);
            logger::info("SKSE Menu Framework: Faster Objects page added");
        } catch(const std::exception& e) {
            logger::warn("SKSE Menu Framework page not added: {}",e.what());
        } catch(...) {
            logger::warn("SKSE Menu Framework page not added: unknown error");
        }
    }
}
