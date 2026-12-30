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

#include "RuntimeBake.h"
#include "Config.h"
#include "BakeSystem.h"
#include "ExteriorPrevis.h"
#include "PrecombineMeshCore.h"
#ifndef PRECOMBINES_BAKE_PLUGIN
#include "Precombines.h"
#endif

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cwctype>
#include <deque>
#include <format>
#include <fstream>
#include <functional>
#include <malloc.h>  // _resetstkoflw
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace RuntimeBake {
    namespace fs = std::filesystem;
    using json = nlohmann::json;
    using Clock = std::chrono::steady_clock;

    namespace {
        constexpr auto kManifestDir = "Data/SKSE/Plugins/Precombines";
        // The cache (Config::BakeDir and MeshRoot: under Data, or in the folder "sCacheFolder" names).
        fs::path WorkDir() { return Config::BakeDir(); }
        // Part manifests: a subfolder, so the precombine plugin's manifest-folder reader (not recursive) never takes
        // one for a cell manifest. Only a SkyrimPrecombines.dll with the hand-off export reads them.
        fs::path PartsDir() { return WorkDir()/"parts"; }
        fs::path RoomsDir() { return WorkDir()/"rooms"; }    // observed room groups per cell
        // A bake's scratch files (each part's scene and baker output before it is published, this session's source meshes):
        // in the temp folder, outside the game's Data, so under Mod Organizer 2 they never pass through its virtual file
        // system. A player's game crashed inside usvfs 0.5.7.2's copy hook (an atomic increment on freed memory) while a
        // chunk was copied from the work folder under Data into meshes, and every scratch file there was a create and a
        // delete in MO2's overwrite. One folder per game install; the cache folder when the temp folder is unusable.
        fs::path ScratchDir() {
            static const fs::path dir=[] {
                std::error_code ec;
                const auto temp=fs::temp_directory_path(ec);
                if(ec || temp.empty()) return WorkDir();
                const auto game=fs::absolute("Data",ec).wstring();
                return temp/"FasterObjects"/HashHex(game.data(),game.size()*sizeof(wchar_t));
            }();
            return dir;
        }
        fs::path AssetDir() { return ScratchDir()/"assets"; }   // this session's meshes, by hash
        fs::path PrevisDir() { return WorkDir()/"previs"; }  // <cell key>-<bake>.pvs.json
        fs::path MeshRoot() { return Config::MeshRoot(); }
        constexpr auto kNoMerges = "No eligible merges in this cell";  // PrecombineMesh: an interior part without chunks
        // generate.py: deleted, persistent, initially disabled, ignored, 0x2000000; bases also 0x800000.
        constexpr uint32_t kBadFlags = 0x20 | 0x400 | 0x800 | 0x1000 | 0x2000000;
        constexpr uint32_t kVisibleWhenDistant = 0x8000;  // exteriors: LOD-visible references stay original
        constexpr uint32_t kHiddenFromLocalMap = 0x200;   // statics and their references: not drawn on the local map
        constexpr int kMaxPollsWaitingFor3D = 15;
        constexpr int kMaxPollsSettling = 30;  // 2 s polls: a minute at most for a cell's reference set to stop growing
        // Shader flags runtime material edits set: kProjectedUV, kMultiIndexSnow, kSnow (Seasons of Skyrim's
        // single-pass snow sets kProjectedUV and kSnow through NiAVObject::SetProjectedUVData), plus kGlowMap
        // (1<<38) when glow-mapped shaders (type 2) are not merged so glow-mapped statics stay whole and never flicker.
        constexpr uint64_t kRuntimeMaterialFlags = (1ull<<23) | (1ull<<41) | (1ull<<60);
        constexpr uint64_t kGlowMapFlag = 1ull<<38;

        int RunTool(const fs::path& tool,const fs::path& input,const fs::path& output,const fs::path& report,DWORD priority,
                    uint32_t timeoutSeconds,std::string& error);
        std::string ReadText(const fs::path& path);
        void GatherNavmesh(RE::TESObjectCELL* cell,Job& job);
        void GatherTerrain(RE::TESObjectCELL* cell,Job& job);
        struct ExteriorCell;
        struct InteriorPrevis;
        void OfferExterior(const Job& job,const std::string& cellKey,const std::string& key,const std::string& bake,json chunks);
        using OfferPart = bool (*)(const char*);
        struct Asset { std::string hash; uint64_t bytes=0; fs::path file; bool ok=false; };
        struct Fault { DWORD code=0; const void* address=nullptr; };
        struct InteriorPrevis {
            Job job;
            std::string cellKey, bake;
            json chunks;
            std::map<std::string,std::string> assets;  // model -> extracted file (assetStore is the worker's)
        };
        struct ExteriorCell {
            std::string cellKey;
            FormKey key;
            uint32_t world=0;
            std::array<int32_t,2> grid{};
            std::vector<Reference> references, occluders;
            std::map<std::string,std::string> assets;  // model -> extracted file
            std::vector<float> terrain;
            std::vector<std::array<float,9>> navTriangles;
            std::vector<std::array<double,4>> lights;
            std::string bakeKey, bake;
            json chunks=json::array();
        };

        // Immortal shared state: detached worker/poller threads may still run during process exit, so heap-allocating
        // synchronization primitives and queues prevents static-destruction use-after-free.
        struct RuntimeState {
            Settings settings;
            std::mutex queueMutex;
            std::condition_variable queueReady;
            std::vector<Job> queue;             // the worker takes the nearest job first
            std::set<uint32_t> queuedOrDone;    // this session; guarded by queueMutex
            std::set<uint32_t> prebaked;        // door destinations gathered this session; guarded by queueMutex
            std::mutex pollMutex;               // SKSE tasks / safe-point polls; one poll at a time
            std::atomic_bool pollQueued{false};
            std::map<uint32_t,int> waitingFor3D;      // Poll only (pollMutex)
            std::map<uint32_t,std::pair<size_t,int>> settling;
            std::map<uint32_t,std::string> settlingModels;
            std::map<uint32_t,size_t> destinationSizes;  // Poll only: a door destination's eligible references last poll
            std::map<std::string,uint32_t> rejected;     // Poll only
            std::set<uint32_t> shippedCells;    // cells with a manifest in the manifest folder not merged by this plugin
            std::atomic_bool started{false};
            OfferPart offerPart = nullptr;
            OfferPart offerPrevis = nullptr;
            std::map<std::string,Asset> assetStore;  // worker thread only
            bool shadowLightsOnly = false;
            Fault bakerFault{};                      // worker thread only
            std::mutex indexMutex;
            std::mutex previsMutex;
            std::condition_variable previsReady;
            std::deque<InteriorPrevis> previsArrivals;
            std::mutex renderMutex;
            std::mutex exteriorMutex;
            std::condition_variable exteriorReady;
            std::vector<ExteriorCell> exteriorArrivals;
            std::vector<Job> waitingForSpace;        // worker thread only
            std::mutex diskMutex;
            bool diskLow = false;
            Clock::time_point diskChecked{};
            bool compressFiles = false;              // worker thread only
            std::atomic<float> cpuDuty{1.0f};
            std::atomic_bool menuBoost{true};
            std::atomic_bool menuPaused{false};
        };
        RuntimeState& S() { static auto* state = new RuntimeState; return *state; }
        bool legacyForms() { return S().offerPart==nullptr; }

        std::string Lower(std::string s) { std::transform(s.begin(),s.end(),s.begin(),[](unsigned char c){ return static_cast<char>(std::tolower(c)); }); return s; }
        // A path as UTF-8, for JSON and the log. path::string() gives the ANSI code page's bytes, which nlohmann's dump()
        // refuses (type_error 316), and throws for characters that page lacks: one accented letter in the game or cache
        // folder failed every cell (review B3). The baker and VisibilityEstimate decode these fields as UTF-8.
        std::string Utf8(const fs::path& path) { const auto text=path.u8string(); return std::string(text.begin(),text.end()); }
        // Plugin text (model paths, plugin names, editor IDs) is in its author's code page. It goes into the scene and the
        // parts as JSON, so it must be valid UTF-8 (RFC 3629, as strictly as nlohmann's dump() checks: no overlong form,
        // surrogate or code point past U+10FFFF), which ASCII is: such text passes through JSON byte for byte and still
        // matches the game's strings. Other bytes made dump() throw for the whole cell (type_error 316, review B3), and a
        // converted string would no longer match.
        bool ValidUtf8(std::string_view text) {
            for(size_t i=0;i<text.size();) {
                const auto c=static_cast<unsigned char>(text[i++]);
                if(c<0x80) continue;
                // The lead byte gives the length and the range of the first continuation byte.
                size_t more=0; unsigned char lo=0x80, hi=0xBF;
                if(c>=0xC2 && c<=0xDF) more=1;
                else if(c>=0xE0 && c<=0xEF) { more=2; if(c==0xE0) lo=0xA0; if(c==0xED) hi=0x9F; }
                else if(c>=0xF0 && c<=0xF4) { more=3; if(c==0xF0) lo=0x90; if(c==0xF4) hi=0x8F; }
                else return false;
                if(text.size()-i<more) return false;
                for(size_t k=0;k<more;++k,lo=0x80,hi=0xBF)
                    if(const auto b=static_cast<unsigned char>(text[i++]);b<lo || b>hi) return false;
            }
            return true;
        }
        // An editor ID only names a cell in the log and the scene: as it is when valid UTF-8, else its ASCII characters.
        std::string EditorID(const char* text) {
            if(!text) return {};
            if(ValidUtf8(text)) return text;
            std::string out;
            for(const char* c=text;*c;++c) if(static_cast<unsigned char>(*c)<0x80) out+=*c;
            return out;
        }

        // The plugin whose form ID range holds the form, and the form's ID there, as the precombine plugin resolves it
        // (LookupFormID). That is the plugin that defines the form, except for a record injected into a master's range: its
        // form ID carries the master's index, so in the defining plugin's own range it names another form, or in a light
        // plugin's does not fit 12 bits (a tester's log: parts rejected for "invalid light plugin form ID"). Such a form is
        // named through the plugin its index belongs to; none loaded at that index leaves it without a key.
        FormKey KeyOf(const RE::TESForm* form) {
            const auto* file=form ? form->GetFile(0) : nullptr;  // the plugin that defines the form
            if(!file) return {};                                  // created at runtime: no stable identity
            const RE::FormID id=form->GetFormID();
            const bool light=(id>>24)==0xFE;
            const bool own=file->IsLight() ? light && ((id>>12)&0xFFF)==file->GetSmallFileCompileIndex() : !light && (id>>24)==file->GetCompileIndex();
            if(own) return {std::string(file->GetFilename()),form->GetLocalFormID()};
            auto* handler=RE::TESDataHandler::GetSingleton();
            const auto* holder=!handler ? nullptr : light ? handler->LookupLoadedLightModByIndex(static_cast<std::uint16_t>((id>>12)&0xFFF)) :
                                                            handler->LookupLoadedModByIndex(static_cast<std::uint8_t>(id>>24));
            if(!holder) return {};
            return {std::string(holder->GetFilename()),light ? (id&0xFFF) : (id&0xFFFFFF)};
        }
        bool IsSkyrimEsm(const FormKey& key) { return Lower(key.plugin)=="skyrim.esm"; }
        bool WinsInSkyrimEsm(const RE::TESForm* form) {
            const auto* file=form ? form->GetFile() : nullptr;  // the winning override
            return file && Lower(std::string(file->GetFilename()))=="skyrim.esm";
        }
        // Old (Skyrim.esm-only) manifests name forms by number; parts name them by plugin and local ID, which the
        // precombine plugin resolves for the actual load order and checks field by field against the winning record.
        json FormJson(const FormKey& key) {
            if(legacyForms()) return key.local;
            return json{{"plugin",key.plugin},{"id",key.local}};
        }
        std::string KeyText(const FormKey& key) { return std::format("{}|{:06x}",Lower(key.plugin),key.local); }

        // The loaded root's parent chain up to the cell root, by name (index where unnamed): stable across sessions, and
        // equal exactly for references the engine placed under one room node. Understone Keep has nine nodes named
        // "Portal Shared Geometry" (objects in a doorway between two rooms) under one parent; named alike, their 524
        // references shared a group, and the 36 chunks mixing two of them (459 shapes) were refused at attach for
        // different room parents in every session. A node that shares its name with a sibling is named by the least
        // reference directly under it: their order changed between sessions (regress292/293), the references do not.
        std::string RoomGroup(RE::NiAVObject* root,std::unordered_map<const RE::NiNode*,std::string>& cache) {
            auto* parent=root ? root->parent : nullptr;
            if(!parent) return "p"+HashHex("",0);
            if(const auto it=cache.find(parent);it!=cache.end()) return it->second;
            std::string chain;
            for(auto* node=parent;node;node=node->parent) {
                std::string name=node->name.c_str();
                if(node->parent) {
                    const auto& children=node->parent->GetChildren();
                    if(name.empty()) {
                        for(uint32_t i=0;i<children.size();++i) if(children[i].get()==node) { name=std::format("#{}",i); break; }
                    } else if(std::any_of(children.begin(),children.end(),[&](const auto& child) { return child && child.get()!=node && child->name==node->name; })) {
                        std::string least;
                        if(auto* group=node->AsNode())
                            for(const auto& child:group->GetChildren())
                                if(auto* ref=child ? child->GetUserData() : nullptr)
                                    if(const auto key=KeyOf(ref);!key.plugin.empty() && (least.empty() || KeyText(key)<least)) least=KeyText(key);
                        name+="@"+least;
                    }
                }
                chain+=name+'/';
            }
            auto hashed="p"+HashHex(chain.data(),chain.size());
            cache.emplace(parent,hashed);
            return hashed;
        }

        // The live 3D differs from its NIF in a way the baker cannot see: Seasons of Skyrim's single-pass winter snow
        // tags the root with NiBooleanExtraData "SOS_SNOW_SHADER" and sets kProjectedUV and kSnow on its lighting
        // shaders. The baker merges NIF materials, so such a reference stays original (and the precombine plugin
        // refuses a chunk whose source shows this at attach). Also true for NIFs that carry these flags themselves.
        bool RuntimeMaterial(RE::NiAVObject* root) {
            static const RE::BSFixedString snowTag("SOS_SNOW_SHADER");
            if(root->GetExtraData(snowTag)) return true;
            const auto& types=S().settings.shaderTypes;
            const uint64_t mask=kRuntimeMaterialFlags | (std::find(types.begin(),types.end(),2u)==types.end() ? kGlowMapFlag : 0ull);
            bool changed=false;
            RE::BSVisit::TraverseScenegraphGeometries(root,[&](RE::BSGeometry* geometry) {
                auto* property=geometry->GetGeometryRuntimeData().shaderProperty.get();
                if(property && (property->flags.underlying()&mask)) { changed=true; return RE::BSVisit::BSVisitControl::kStop; }
                return RE::BSVisit::BSVisitControl::kContinue;
            });
            return changed;
        }

        bool Reject(const char* reason) { ++S().rejected[reason]; return false; }
        // The kBadFlags bit a static reference carries, named for the gather log (the first set, in this order).
        const char* BadFlag(uint32_t flags) {
            if(flags&0x20) return "deleted flag";
            if(flags&0x800) return "initially disabled";
            if(flags&0x400) return "persistent";
            if(flags&0x1000) return "ignored flag";
            return "reference flag 0x2000000";
        }
        const char* ExtraName(RE::ExtraDataType type) {
            switch(type) {
            case RE::ExtraDataType::kLinkedRef: return "linked reference";
            case RE::ExtraDataType::kLinkedRefChildren: return "linked children";
            case RE::ExtraDataType::kActivateRef: return "activate parent";
            case RE::ExtraDataType::kActivateRefChildren: return "activate children";
            case RE::ExtraDataType::kOwnership: return "ownership";
            case RE::ExtraDataType::kLock: return "lock";
            case RE::ExtraDataType::kTeleport: return "teleport";
            case RE::ExtraDataType::kLocationRefType: return "location reference type";
            case RE::ExtraDataType::kMultiBoundRef: return "multibound";
            case RE::ExtraDataType::kEmittanceSource: return "emittance";
            case RE::ExtraDataType::kPrimitive: return "primitive";
            default: return "other extra data";
            }
        }
        bool Eligible(RE::TESObjectREFR* ref,bool interior,Reference& out) {
            if(!ref) return Reject("no reference");
            // The base first, so the reasons below count visible statics only. A player's log left out 695 references of
            // one exterior cell for "reference flags" (23 Oct): almost all a mod's disabled vanilla ruins and doors or
            // markers, not statics that could have merged. Markers (XMarker, XMarkerHeading, RoomMarker: statics with the
            // base flag 0x800000) draw nothing and are mostly persistent (regress374: 54 of Understone Keep's 55
            // persistent statics).
            auto* base=ref->GetBaseObject();
            const auto type=base ? base->GetFormType() : RE::FormType::None;
            // "runtime_bake_nonstatics": furniture, containers and lights with a model merge their drawn shapes as well; each
            // keeps its own 3D (activation, collision, the light) and the plugin validates the merged shapes like a static's.
            const char* kind=type==RE::FormType::Static ? "" : !S().settings.nonStatics ? nullptr
                : type==RE::FormType::Furniture ? "furniture" : type==RE::FormType::Container ? "container" : type==RE::FormType::Light ? "light" : nullptr;
            if(!kind) return Reject("not a static");
            if(base->GetFormFlags()&0x800000) return Reject("marker");
            if(const auto flags=ref->GetFormFlags()&kBadFlags) return Reject(BadFlag(flags));
            if(ref->IsDisabled() || ref->IsDeleted() || ref->IsMarkedForDeletion()) return Reject("disabled or deleted");
            if(!interior && ref->GetFormFlags()&kVisibleWhenDistant) return Reject("visible when distant");
            if(base->GetFormFlags()&kBadFlags) return Reject("base flags");
            out.refKey=KeyOf(ref); out.baseKey=KeyOf(base);
            if(out.refKey.plugin.empty() || out.baseKey.plugin.empty()) return Reject("no plugin key");
            // Plugin names and model paths go into the scene as JSON, which must be UTF-8 (ValidUtf8, review B3).
            if(!ValidUtf8(out.refKey.plugin) || !ValidUtf8(out.baseKey.plugin)) return Reject("plugin name not UTF-8");
            if(legacyForms() && !(IsSkyrimEsm(out.refKey) && IsSkyrimEsm(out.baseKey) && WinsInSkyrimEsm(ref) && WinsInSkyrimEsm(base))) return Reject("not Skyrim.esm (legacy)");
            out.alternateTextures.clear();
            const char* model=nullptr;
            if(*kind) {
                if(type==RE::FormType::Light) {
                    if(auto* lightBase=base->As<RE::TESObjectLIGH>();!lightBase || lightBase->CanBeCarried()) return Reject("carryable light");
                }
                if(auto* destructible=base->As<RE::BGSDestructibleObjectForm>();destructible && destructible->data) return Reject("destructible");
                // A non-static's texture swaps are not handed to the baker: such a reference stays original.
                auto* textured=base->As<RE::TESModelTextureSwap>();
                if(!textured) return Reject("no model");
                if(textured->numAlternateTextures) return Reject("alternate textures (non-static)");
                model=textured->GetModel();
            } else {
            auto* stat=base->As<RE::TESObjectSTAT>();
            if(!stat) return Reject("not a static");
            if(stat->data.materialObj) return Reject("directional material");
            // Alternate textures (MODS) as generate.py exports them: NullTextureSet (it hides the shape), texture sets with
            // flags or decal data (they change more than paths) and malformed entries stay original.
            if(stat->numAlternateTextures && !S().settings.alternateTextures) return Reject("alternate textures (off)");
            if(stat->numAlternateTextures) {
                if(!stat->alternateTextures) return Reject("alternate textures malformed");
                json swaps=json::array();
                for(uint32_t i=0;i<stat->numAlternateTextures;++i) {
                    const auto& alternate=stat->alternateTextures[i];
                    auto* set=alternate.textureSet;
                    if(!set) return Reject("alternate textures malformed");
                    if(set->GetFormID()==0x28) return Reject("alternate texture null set");
                    if(set->flags.underlying() || set->decalData) return Reject("alternate texture set flags");
                    const char* name=alternate.name3D.c_str();
                    if(!name || !*name || std::strlen(name)>255 || !ValidUtf8(name)) return Reject("alternate textures malformed");
                    const auto key=KeyOf(set);
                    if(key.plugin.empty()) return Reject("no plugin key");
                    if(legacyForms() && !IsSkyrimEsm(key)) return Reject("not Skyrim.esm (legacy)");
                    json textures=json::array();
                    for(const auto& texture:set->textures) {
                        const char* path=texture.textureName.c_str();
                        if(path && (std::strlen(path)>=260 || !ValidUtf8(path))) return Reject("alternate textures malformed");
                        textures.push_back(path ? path : "");
                    }
                    swaps.push_back({{"name3d",name},{"index3d",static_cast<int32_t>(alternate.index3D)},{"texture_set",FormJson(key)},{"textures",std::move(textures)}});
                }
                out.alternateTextures=swaps.dump();
            }
            model=stat->GetModel();
            }
            if(!model || !*model) return Reject("no model");
            if(!ValidUtf8(model)) return Reject("model path not UTF-8");
            // generate.py accepts only NAME/DATA/XSCL/EDID: anything that links, owns, locks or teleports stays original. A
            // non-static may be owned or locked (a bed, a chest): neither changes what it draws.
            for(const auto extra:{RE::ExtraDataType::kLinkedRef,RE::ExtraDataType::kLinkedRefChildren,
                                  RE::ExtraDataType::kActivateRef,RE::ExtraDataType::kActivateRefChildren,RE::ExtraDataType::kOwnership,
                                  RE::ExtraDataType::kLock,RE::ExtraDataType::kTeleport,RE::ExtraDataType::kLocationRefType,
                                  RE::ExtraDataType::kEmittanceSource,RE::ExtraDataType::kPrimitive})
                if(ref->extraList.HasType(extra) && !(*kind && (extra==RE::ExtraDataType::kOwnership || extra==RE::ExtraDataType::kLock)))
                    return Reject(ExtraName(extra));
            // No multibound exclusion: in room-based interiors the engine gives nearly every reference a multibound (room)
            // reference at load (regress129: 2,320 of Ustengrav02's references), which the records do not carry. The offline
            // generator merges those references and room groups keep each chunk inside one room.
            // Enable-parented references merge only with references of the same parent and flag (their room group
            // carries both), and the precombine plugin checks the parent's state every task.
            out.enableParent={}; out.enableOpposite=false;
            if(auto* extra=ref->extraList.GetByType<RE::ExtraEnableStateParent>()) {
                const auto parent=extra->parent.get();
                if(legacyForms() || !parent) return Reject("enable parent");
                out.enableParent=KeyOf(parent.get());
                out.enableOpposite=(extra->flags&1)!=0;
                if(out.enableParent.plugin.empty()) return Reject("enable parent");
                if(!ValidUtf8(out.enableParent.plugin)) return Reject("plugin name not UTF-8");
            }
            const float scale=ref->GetScale();
            if(!std::isfinite(scale) || scale<=0.f || scale>10.f) return Reject("scale");
            const auto position=ref->GetPosition(); const auto angle=ref->GetAngle();
            if(!std::isfinite(position.x) || !std::isfinite(position.y) || !std::isfinite(position.z) ||
               !std::isfinite(angle.x) || !std::isfinite(angle.y) || !std::isfinite(angle.z)) return Reject("non-finite transform");
            out.ref=ref->GetFormID(); out.base=base->GetFormID(); out.model=NormalizeModel(model);
            out.position={position.x,position.y,position.z}; out.rotation={angle.x,angle.y,angle.z}; out.scale=scale;
            out.kind=kind;
            // Record flag 0x200 on a static or its reference: hidden from the local map (the baker gives such references
            // chunks of their own with the shader's Hide_On_Local_Map flag). Other kinds use the bit for other things.
            out.hiddenOnLocalMap=!*kind && ((ref->GetFormFlags()|base->GetFormFlags())&kHiddenFromLocalMap)!=0;
            return true;
        }
        // Exterior previs occluders beside the eligible references: any static with a model and 3D that cannot vanish.
        // Visible-when-distant references (cliffs, large buildings: rejected for merging outdoors), material and
        // alternate-texture statics and linked ones occlude like the rest. Enable-parented and persistent references
        // stay out (a script can only disable a persistent reference), so a hidden chunk never shows a gap.
        bool Occluder(RE::TESObjectREFR* ref,Reference& out) {
            constexpr uint32_t kPersistent=1u<<10;
            if(!ref || (ref->GetFormFlags()&(kBadFlags|kPersistent)) || ref->IsDisabled() || ref->IsDeleted() || ref->IsMarkedForDeletion()) return false;
            if(ref->extraList.HasType(RE::ExtraDataType::kEnableStateParent) || !ref->Get3D()) return false;
            auto* base=ref->GetBaseObject();
            auto* stat=base ? base->As<RE::TESObjectSTAT>() : nullptr;
            if(!stat || (base->GetFormFlags()&(kBadFlags|0x800000))) return false;
            const char* model=stat->GetModel();
            const float scale=ref->GetScale();
            if(!model || !*model || !ValidUtf8(model) || !std::isfinite(scale) || scale<=0.f || scale>10.f) return false;
            const auto position=ref->GetPosition(); const auto angle=ref->GetAngle();
            if(!std::isfinite(position.x) || !std::isfinite(position.y) || !std::isfinite(position.z) ||
               !std::isfinite(angle.x) || !std::isfinite(angle.y) || !std::isfinite(angle.z)) return false;
            out.refKey=KeyOf(ref); out.baseKey=KeyOf(base);
            if(out.refKey.plugin.empty() || out.baseKey.plugin.empty() || !ValidUtf8(out.refKey.plugin) || !ValidUtf8(out.baseKey.plugin)) return false;
            out.ref=ref->GetFormID(); out.base=base->GetFormID(); out.model=NormalizeModel(model);
            out.position={position.x,position.y,position.z}; out.rotation={angle.x,angle.y,angle.z}; out.scale=scale;
            return true;
        }
        void AddEnableParentGroup(Reference& r) {
            if(!r.enableParent.plugin.empty()) r.roomGroup+=std::format("{}ep:{}:{}",r.roomGroup.empty() ? "" : "|",KeyText(r.enableParent),int(r.enableOpposite));
        }
        std::string BareRoomGroup(const std::string& group) {
            if(group.starts_with("ep:")) return {};
            const auto pos=group.find("|ep:");
            return pos==std::string::npos ? group : group.substr(0,pos);
        }

        // A placed light's sphere, by reference: each light once however many cells list it. Runtime-created lights
        // (dropped torches, spawned ones) come and go, so they are left out of the budget and the cache key, as are lights
        // that can be carried: a torch lying in Alftand01 settled 0.1 units differently in each session, which changed the
        // cell's key, so it was baked again every time.
        using Lights=std::map<uint32_t,std::array<double,4>>;
        void LightOf(RE::TESObjectREFR* ref,Lights& out) {
            auto* base=ref ? ref->GetBaseObject() : nullptr;
            auto* light=base ? base->As<RE::TESObjectLIGH>() : nullptr;
            if(!light || ref->IsDeleted() || ref->IsDynamicForm() || light->CanBeCarried()) return;
            double radius=light->data.radius;
            if(auto* extra=ref->extraList.GetByType<RE::ExtraRadius>()) radius+=extra->radius;  // XRDS is a signed adjustment
            const auto p=ref->GetPosition();
            if(radius>0 && std::isfinite(radius) && std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z))
                out.emplace(ref->GetFormID(),std::array<double,4>{p.x,p.y,p.z,radius});
        }
        // The spheres in value order. TESObjectCELL::references is a BSTSet hashed by pointer, so the order the game lists
        // them in follows heap addresses and changed every session, and with it the cache key: cells with two lights or
        // more were baked again in every session (review B4).
        std::vector<std::array<double,4>> SortedLights(const Lights& lights) {
            std::vector<std::array<double,4>> out;
            out.reserve(lights.size());
            for(const auto& [form,sphere]:lights) out.push_back(sphere);
            std::sort(out.begin(),out.end());
            return out;
        }

        // A chunk is lit by the union of its sources' light lists (SkyrimPrecombines.dll AssignSourceLights), and the
        // engine's walk can leave a light off a shape it reaches (a portal-strict light that does not see the shape through
        // its portals): merged, that shape was lit by it (regress244, Understone Keep 7% brighter). The precombine plugin
        // refuses such chunks at attach, which left 83% of Understone Keep's shapes original (regress253), so the bake
        // records the lights the engine gave each shape and the baker keeps a shape out of a chunk whose members hold a
        // light that reaches it but is not its own (ShapeLights). Each shape's static lights are named by their reference
        // (a placed light of `known` within 128 units of the light's position, with its record sphere; else that position,
        // with the live radius, which the cache key leaves out since it flickers), keyed by the shape's path below the root.
        // Only lights that can light a merged shape differently count: the engine gives a light that is not portal-strict
        // to every geometry its sphere touches, so a shape lacking it lies out of its reach and gains nothing in a chunk. A
        // portal-strict light can (regress250: all three lights the brighter Understone Keep chunks gained were). Requiring
        // every static light kept Understone Keep at -31% draws (regress263; 22 of its 45 lights are portal-strict), and
        // counting flickering lights as well (their reach changes) still did: in regress267 seven of the eight lights that
        // refused most merges were Markarth fire lights that are not portal-strict, where a shape just beyond the radius
        // the engine assigned them with is lit only at flicker peaks, as the shapes that hold them already are. Dynamic
        // lights are left out (the engine walks them again as they move); with a Light Limit Fix only shadow lights, the
        // only ones it takes from a geometry's list.
        void LightGroups(RE::NiAVObject* root,const Lights& known,std::unordered_map<RE::BSLight*,std::string>& names,
                         std::map<std::string,std::vector<std::string>>& out,std::map<std::string,std::array<double,4>>& spheres) {
            const auto name=[&](RE::BSLight* light) -> const std::string& {
                auto [it,added]=names.try_emplace(light);
                if(!added || !light->portalStrict) return it->second;
                const auto& p=light->light->world.translate;
                if(!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) return it->second;
                double best=128.0*128.0;
                uint32_t form=0;
                for(const auto& [id,sphere]:known) {
                    const double dx=sphere[0]-p.x, dy=sphere[1]-p.y, dz=sphere[2]-p.z, d=dx*dx+dy*dy+dz*dz;
                    if(d<best) { best=d; form=id; }
                }
                auto* ref=form ? RE::TESForm::LookupByID<RE::TESObjectREFR>(form) : nullptr;
                const auto key=ref ? KeyOf(ref) : FormKey{};
                if(!key.plugin.empty()) {
                    auto sphere=known.at(form);
                    // A record that flickers or pulses reaches up to 1.36x its radius; the baker tests the radius as given.
                    auto* base=ref->GetBaseObject();
                    auto* lightBase=base ? base->As<RE::TESObjectLIGH>() : nullptr;
                    const bool flickers=lightBase && !lightBase->GetNoFlicker();
                    if(flickers) sphere[3]*=1.4;
                    it->second=KeyText(key);
                    spheres[it->second]=sphere;
                }
                else {
                    const float radius=light->light->GetLightRuntimeData().radius.x;
                    if(!std::isfinite(radius) || radius<=0.f) return it->second;
                    it->second=std::format("@{:.0f},{:.0f},{:.0f}",p.x,p.y,p.z);
                    spheres[it->second]={p.x,p.y,p.z,radius};
                }
                return it->second;
            };
            std::vector<std::string> path;
            const std::function<void(RE::NiAVObject*)> walk=[&](RE::NiAVObject* object) {
                // Decals (BGSDecalNode) are added to a reference in play and are not in its model, so the baker never
                // merges them. Their light lists depend on when the lights attached: one decal's changed Alftand01's
                // cache key between sessions, so the cell was baked again in every session.
                if(!object || (object!=root && netimmerse_cast<RE::BGSDecalNode*>(object))) return;
                if(object!=root) path.emplace_back(object->name.c_str());
                if(auto* geometry=object->AsGeometry()) {
                    auto* property=geometry->lightingShaderProp_cast();
                    std::vector<std::string> lights;
                    if(property && property->lightData)
                        for(auto* light:property->lightData->lights)
                            if(light && light->light && !light->dynamic && (!S().shadowLightsOnly || light->IsShadowLight()))
                                if(const auto& named=name(light);!named.empty()) lights.push_back(named);
                    std::sort(lights.begin(),lights.end());
                    lights.erase(std::unique(lights.begin(),lights.end()),lights.end());
                    if(!lights.empty()) {
                        std::string shape;
                        for(const auto& part:path) shape+=(shape.empty() ? "" : "/")+part;
                        out[shape]=std::move(lights);
                    }
                } else if(auto* node=object->AsNode()) {
                    for(const auto& child:node->GetChildren()) walk(child.get());
                }
                if(object!=root) path.pop_back();
            };
            walk(root);
        }

        // A cell this plugin may bake: a stable identity, and a Skyrim.esm cell when only old manifests are read.
        bool BakeableCell(RE::TESObjectCELL* cell,FormKey& key) {
            key=KeyOf(cell);
            return !key.plugin.empty() && ValidUtf8(key.plugin) && (!legacyForms() || (IsSkyrimEsm(key) && cell->GetFormID()<0x1000000));
        }

        std::vector<RE::TESObjectCELL*> AttachedCells() {
            std::vector<RE::TESObjectCELL*> cells;
            auto* tes=RE::TES::GetSingleton();
            if(!tes) return cells;
            if(tes->interiorCell && tes->interiorCell->IsAttached()) cells.push_back(tes->interiorCell);
            if(auto* grid=tes->gridCells)
                for(uint32_t x=0;x<grid->length;++x) for(uint32_t y=0;y<grid->length;++y)
                    if(auto* cell=grid->GetCell(x,y);cell && cell->IsAttached()) cells.push_back(cell);
            return cells;
        }
        void Enqueue(Job&& job) {
            S().queue.push_back(std::move(job));
            S().queueReady.notify_one();
        }

        // Snapshot a cell's references while holding cell->spinLock, releasing it before inspecting 3D or materials.
        std::vector<RE::NiPointer<RE::TESObjectREFR>> SnapshotReferences(RE::TESObjectCELL* cell) {
            std::vector<RE::NiPointer<RE::TESObjectREFR>> refs;
            cell->ForEachReference([&](RE::TESObjectREFR* ref) {
                if(ref) refs.emplace_back(ref);
                return RE::BSContainer::ForEachResult::kContinue;
            });
            return refs;
        }

        void PrebakeDoors(const std::vector<RE::TESObjectCELL*>& cells,const RE::NiPoint3& at) {
            std::vector<RE::NiPointer<RE::TESObjectREFR>> doors;
            std::set<RE::TESObjectREFR*> seenDoors;
            const auto addDoor=[&](RE::NiPointer<RE::TESObjectREFR> door) {
                auto* base=door ? door->GetBaseObject() : nullptr;
                if(base && base->Is(RE::FormType::Door) && seenDoors.insert(door.get()).second) doors.push_back(std::move(door));
            };
            if(auto* pick=RE::CrosshairPickData::GetSingleton()) addDoor(pick->GetActiveTarget().get());
            const float doorDistSq=S().settings.doorDistance*S().settings.doorDistance;
            for(auto* cell:cells) cell->ForEachReference([&](RE::TESObjectREFR* ref) {
                if(ref && ref->GetPosition().GetSquaredDistance(at)<=doorDistSq) addDoor(RE::NiPointer<RE::TESObjectREFR>(ref));
                return RE::BSContainer::ForEachResult::kContinue;
            });
            std::set<uint32_t> destinations;
            for(const auto& door:doors) {
                auto* teleport=door->extraList.GetByType<RE::ExtraTeleport>();
                auto* data=teleport ? teleport->teleportData : nullptr;
                const auto linked=data ? data->linkedDoor.get() : RE::NiPointer<RE::TESObjectREFR>();
                auto* cell=linked ? linked->GetParentCell() : nullptr;
                FormKey key;
                if(!cell || !cell->IsInteriorCell() || cell->IsAttached() || !BakeableCell(cell,key)) continue;
                const auto id=cell->GetFormID();
                if(!destinations.insert(id).second) continue;
                {
                    std::lock_guard lock(S().queueMutex);
                    if(S().queuedOrDone.contains(id) || S().prebaked.contains(id)) continue;
                }
                Job job; job.cell=id; job.cellKey=key; job.editorID=EditorID(cell->GetFormEditorID()); job.interior=true; job.prebake=true;
                job.origin={data->position.x,data->position.y,data->position.z};  // where this door puts the player
                Lights lights;
                const auto refs=SnapshotReferences(cell);
                for(const auto& ref:refs) {
                    LightOf(ref.get(),lights);
                    Reference r;
                    if(Eligible(ref.get(),true,r)) job.references.push_back(std::move(r));
                }
                job.lights=SortedLights(lights);
                job.keyLights=job.lights;
                auto& previous=S().destinationSizes[id];
                const bool stable=job.references.size()>=2 && previous==job.references.size();
                previous=job.references.size();
                if(!stable) continue;
                S().destinationSizes.erase(id);
                std::lock_guard lock(S().queueMutex);
                S().prebaked.insert(id);
                Enqueue(std::move(job));
            }
        }

        // Main-thread safe point (or SKSE task in standalone bake plugin): copy everything the worker needs out of the game.
        void Poll() {
            std::unique_lock busy(S().pollMutex,std::try_to_lock);
            if(!busy) return;
            auto* ui=RE::UI::GetSingleton();
            auto* player=RE::PlayerCharacter::GetSingleton();
            if(!ui || !player || ui->IsMenuOpen("Main Menu") || ui->IsMenuOpen("Loading Menu")) return;
            const auto at=player->GetPosition();
            const auto cells=AttachedCells();
            // Prune settling maps for cells that detached before finishing settling.
            std::unordered_set<uint32_t> attachedIds;
            attachedIds.reserve(cells.size());
            for(auto* cell:cells) attachedIds.insert(cell->GetFormID());
            std::erase_if(S().waitingFor3D,[&](const auto& entry) { return !attachedIds.contains(entry.first); });
            std::erase_if(S().settling,[&](const auto& entry) { return !attachedIds.contains(entry.first); });
            std::erase_if(S().settlingModels,[&](const auto& entry) { return !attachedIds.contains(entry.first); });

            if(S().settings.prebakeDoors) PrebakeDoors(cells,at);
            std::vector<RE::TESObjectCELL*> pending;
            {
                std::lock_guard lock(S().queueMutex);
                for(auto* cell:cells) if(!S().queuedOrDone.contains(cell->GetFormID())) pending.push_back(cell);
            }
            if(pending.empty()) return;
            // Exteriors: the lights of each attached exterior cell, by grid position.
            std::map<std::pair<int32_t,int32_t>,Lights> exteriorLights;
            if(std::any_of(pending.begin(),pending.end(),[](auto* cell) { return !cell->IsInteriorCell(); }))
                for(auto* cell:cells) {
                    auto* coordinates=cell->IsInteriorCell() ? nullptr : cell->GetCoordinates();
                    if(!coordinates) continue;
                    auto& lights=exteriorLights[{coordinates->cellX,coordinates->cellY}];
                    cell->ForEachReference([&](RE::TESObjectREFR* ref) { LightOf(ref,lights); return RE::BSContainer::ForEachResult::kContinue; });
                }
            for(auto* cell:pending) {
                const auto id=cell->GetFormID();
                Job job; job.cell=id; job.editorID=EditorID(cell->GetFormEditorID()); job.interior=cell->IsInteriorCell();
                if(!BakeableCell(cell,job.cellKey)) {
                    std::lock_guard lock(S().queueMutex);
                    S().queuedOrDone.insert(id);
                    continue;
                }
                job.origin={at.x,at.y,at.z};
                if(!job.interior) {
                    auto* coordinates=cell->GetCoordinates();
                    auto* world=cell->GetRuntimeData().worldSpace;
                    if(!coordinates || !world) continue;
                    job.worldspaceKey=KeyOf(world);
                    if(job.worldspaceKey.plugin.empty() || !ValidUtf8(job.worldspaceKey.plugin) || (legacyForms() && world->GetFormID()>=0x1000000)) continue;
                    job.grid={coordinates->cellX,coordinates->cellY}; job.worldspace=world->GetFormID(); job.worldspaceEditorID=EditorID(world->GetFormEditorID());
                    Lights reach,own;
                    for(int32_t dx=-1;dx<=1;++dx) for(int32_t dy=-1;dy<=1;++dy)
                        if(const auto found=exteriorLights.find({job.grid[0]+dx,job.grid[1]+dy});found!=exteriorLights.end())
                            for(const auto& [form,sphere]:found->second) if(Exterior::LightReachesCell(sphere,job.grid[0],job.grid[1])) {
                                reach.emplace(form,sphere);
                                if(dx==0 && dy==0) own.emplace(form,sphere);
                            }
                    job.lights=SortedLights(reach);
                    job.keyLights=SortedLights(own);
                    job.distance=std::hypot((job.grid[0]+0.5)*4096.0-at.x,(job.grid[1]+0.5)*4096.0-at.y);
                }
                uint32_t missing3D=0;
                S().rejected.clear();
                Lights cellLights;
                std::unordered_map<const RE::NiNode*,std::string> roomCache;
                std::vector<std::pair<size_t,RE::NiPointer<RE::NiAVObject>>> roots;
                const auto refs=SnapshotReferences(cell);
                roots.reserve(refs.size());
                for(const auto& ref:refs) {
                    if(job.interior) LightOf(ref.get(),cellLights);
                    Reference r;
                    if(!Eligible(ref.get(),job.interior,r)) {
                        Reference o;
                        if(!job.interior && S().settings.previs && S().settings.previsExterior && Occluder(ref.get(),o)) job.occluders.push_back(std::move(o));
                        continue;
                    }
                    RE::NiPointer<RE::NiAVObject> root(ref->Get3D());
                    if(!root) { ++missing3D; continue; }
                    if(RuntimeMaterial(root.get())) { ++job.skippedRuntimeMaterial; continue; }
                    if(job.interior) r.roomGroup=RoomGroup(root.get(),roomCache);
                    AddEnableParentGroup(r);
                    roots.emplace_back(job.references.size(),std::move(root));
                    job.references.push_back(std::move(r));
                }
                if(job.interior) job.keyLights=job.lights=SortedLights(cellLights);
                // Wait until the cell's reference set stops growing and its references' models stop changing (two polls
                // in a row with the same count and models, at most kMaxPollsSettling polls), then for its 3D to finish
                // loading; after that, bake what is there.
                {
                    auto& [count,stable]=S().settling[id];
                    const size_t total=job.references.size()+job.skippedRuntimeMaterial+missing3D;
                    std::vector<std::pair<uint32_t,std::string_view>> modelPairs;
                    modelPairs.reserve(job.references.size());
                    for(const auto& r:job.references) modelPairs.emplace_back(r.ref,r.model);
                    std::sort(modelPairs.begin(),modelPairs.end());
                    std::string models;
                    models.reserve(modelPairs.size()*48);
                    for(const auto& [refId,model]:modelPairs) models+=std::format("{:08x}={}\n",refId,model);
                    auto hash=HashHex(models.data(),models.size());
                    auto& previousModels=S().settlingModels[id];
                    const bool modelsChanged=previousModels!=hash;
                    previousModels=std::move(hash);
                    if(total!=count || modelsChanged) { count=total; stable=0; if(++S().waitingFor3D[id]<kMaxPollsSettling) continue; }
                    else if(++stable<2 && ++S().waitingFor3D[id]<kMaxPollsSettling) continue;
                }
                if(missing3D && ++S().waitingFor3D[id]<kMaxPollsWaitingFor3D+kMaxPollsSettling) continue;
                job.skippedWithout3D=missing3D;
                S().waitingFor3D.erase(id); S().settling.erase(id); S().settlingModels.erase(id);
                {
                    Lights known=cellLights;
                    for(const auto& [grid,lights]:exteriorLights) known.insert(lights.begin(),lights.end());
                    std::unordered_map<RE::BSLight*,std::string> lightNames;
                    for(const auto& [index,root]:roots)
                        if(root) LightGroups(root.get(),known,lightNames,job.references[index].lightGroups,job.lightSpheres);
                }
                if(S().settings.previs && (job.interior || S().settings.previsExterior)) GatherNavmesh(cell,job);
                if(S().settings.previs && S().settings.previsExterior && !job.interior) GatherTerrain(cell,job);
                std::lock_guard lock(S().queueMutex);
                S().queuedOrDone.insert(id);
                {
                    std::string reasons;
                    for(const auto& [reason,count]:S().rejected) reasons+=std::format("{}{} {}",reasons.empty() ? "" : ", ",count,reason);
                    logger::info("Runtime bake: cell {} gathered {} eligible references ({} without 3D); left out: {}",KeyText(job.cellKey),
                        job.references.size(),job.skippedWithout3D,reasons.empty() ? "none" : reasons);
                }
                if(job.references.size()<2) {
                    if(!job.interior && S().settings.previs && S().settings.previsExterior && !S().settings.previsTool.empty()) {
                        job.previsOnly=true;
                        Enqueue(std::move(job));
                    }
                    continue;
                }
                Enqueue(std::move(job));
            }
        }

        bool ReadMesh(const std::string& model,std::vector<char>& bytes) {
            RE::BSResourceNiBinaryStream stream("meshes/"+model);
            if(!stream.good() || !stream.stream) return false;
            const uint32_t size=stream.stream->totalSize;
            if(!size || size>64u*1024*1024) return false;
            bytes.resize(size);
            return stream.read(bytes.data(),size);
        }

        // Forward declarations for atomic writes used by StoreMesh.
        void WriteAtomically(const fs::path& path,const std::string& text);
        void WriteAtomicallyBytes(const fs::path& path,const char* data,size_t size);

        // The model's bytes as the game loads them, stored once per session under their hash.
        const Asset& StoreMesh(const std::string& model) {
            auto [it,inserted]=S().assetStore.try_emplace(model);
            if(!inserted) return it->second;
            std::vector<char> bytes;
            if(!ReadMesh(model,bytes)) return it->second;
            Asset asset; asset.hash=HashHex(bytes.data(),bytes.size()); asset.bytes=bytes.size();
            asset.file=fs::absolute(AssetDir()/(asset.hash+".nif"));
            std::error_code ec;
            if(fs::file_size(asset.file,ec)!=bytes.size() || ec) {
                try { WriteAtomicallyBytes(asset.file,bytes.data(),bytes.size()); }
                catch(...) {
                    S().assetStore.erase(it);
                    static const Asset failed{};
                    return failed;
                }
            }
            asset.ok=true;
            return it->second=std::move(asset);
        }

        float EffectiveDuty() {
            const auto& st=S();
            if(st.menuBoost.load(std::memory_order_relaxed) && st.menuPaused.load(std::memory_order_relaxed)) return 1.0f;
            const float d=st.cpuDuty.load(std::memory_order_relaxed);
            return std::isfinite(d) ? std::clamp(d,0.05f,1.0f) : 1.0f;
        }
        void SyncWorkerPriority(bool throttled) {
            thread_local int currentPriority = INT_MIN;
            const int desired = throttled ? THREAD_PRIORITY_IDLE : THREAD_PRIORITY_LOWEST;
            if(currentPriority!=desired) {
                SetThreadPriority(GetCurrentThread(),desired);
                currentPriority=desired;
            }
        }
        // In-process bake: precombine::Bake on the calling worker thread. C++ exceptions come back as errors; a fault (a
        // mesh the baker cannot handle) is caught by structured exception handling, so it fails that part and the cell
        // stays original instead of ending the game. BakeSeh holds no objects that need unwinding.
        int BakeGuarded(const json* scene,const fs::path* output,const std::function<void()>* yield,json* result,std::string* message) {
            try { *result=precombine::Bake(*scene,*output,yield ? *yield : std::function<void()>{}); return 0; }
            catch(const std::exception& e) { *message=e.what(); return 1; }
            catch(...) { *message="unknown error"; return 1; }
        }
        // Review E8: only the faults a malformed mesh can raise in the baker are handled; anything else (a breakpoint, a
        // fail-fast, another module's exception) goes on to the next handler as if the guard were not there.
        int BakeFilter(const EXCEPTION_POINTERS* info,Fault* fault) {
            switch(const DWORD code=info->ExceptionRecord->ExceptionCode) {
            case EXCEPTION_ACCESS_VIOLATION: case EXCEPTION_IN_PAGE_ERROR: case EXCEPTION_INT_DIVIDE_BY_ZERO:
            case EXCEPTION_ARRAY_BOUNDS_EXCEEDED: case EXCEPTION_STACK_OVERFLOW:
                fault->code=code; fault->address=info->ExceptionRecord->ExceptionAddress;
                return EXCEPTION_EXECUTE_HANDLER;
            default: return EXCEPTION_CONTINUE_SEARCH;
            }
        }
        int BakeSeh(const json* scene,const fs::path* output,const std::function<void()>* yield,json* result,std::string* message,Fault* fault) {
            __try { return BakeGuarded(scene,output,yield,result,message); }
            __except(BakeFilter(GetExceptionInformation(),fault)) {
                // The stack has unwound to this frame: put back the guard page an overflow used up, or the next overflow
                // on this thread would end the process without any handler.
                if(fault->code==EXCEPTION_STACK_OVERFLOW) _resetstkoflw();
                return -1;
            }
        }
        std::string FaultText(const Fault& fault) {
            const char* name=fault.code==EXCEPTION_ACCESS_VIOLATION ? "access violation" : fault.code==EXCEPTION_IN_PAGE_ERROR ? "in-page error" :
                fault.code==EXCEPTION_INT_DIVIDE_BY_ZERO ? "integer division by zero" : fault.code==EXCEPTION_ARRAY_BOUNDS_EXCEEDED ? "array bounds exceeded" :
                fault.code==EXCEPTION_STACK_OVERFLOW ? "stack overflow" : "exception";
            HMODULE module=nullptr;
            wchar_t file[MAX_PATH]{};
            if(fault.address && GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                                   static_cast<LPCWSTR>(fault.address),&module) && GetModuleFileNameW(module,file,MAX_PATH))
                return std::format("{} {:08X} at {}+{:X}",name,fault.code,Utf8(fs::path(file).filename()),
                                   reinterpret_cast<uintptr_t>(fault.address)-reinterpret_cast<uintptr_t>(module));
            return std::format("{} {:08X} at {}",name,fault.code,fault.address);
        }
        // The baker's reasons for leaving shapes out, added to `into`: its report's shape_skips (`parsed`: the bake succeeded),
        // or the "(shapes left out: why count, ...)" an interior part without merges ends its message with.
        // The baker's light-group report (light groups only), summed over a cell's parts: bins before and after merging,
        // merges refused, and per light how many merges it refused.
        struct LightGroupStats { size_t bins=0,merged=0,refused=0; std::map<std::string,size_t> lights; };
        void AddLightGroupsJson(const json& parsedReport,LightGroupStats& into) {
            try {
                const auto groups=parsedReport.value("light_groups",json::object());
                if(groups.empty()) return;
                into.bins+=groups.value("bins",size_t{0}); into.merged+=groups.value("after_merging",size_t{0});
                into.refused+=groups.value("refused_merges",size_t{0});
                for(const auto& item:groups.value("top_lights",json::array()))
                    if(item.is_array() && item.size()==2 && item[0].is_string() && item[1].is_number_integer()) into.lights[item[0].get<std::string>()]+=item[1].get<size_t>();
            } catch(const std::exception&) {}
        }
        void AddShapeSkipsJson(const json& parsedReport,std::map<std::string,size_t>& into) {
            try {
                const auto skips=parsedReport.value("shape_skips",json::object());
                for(const auto& [why,count]:skips.items()) if(count.is_number_integer()) into[why]+=count.get<size_t>();
            } catch(const std::exception&) {}
        }
        void AddShapeSkipsText(const std::string& report,std::map<std::string,size_t>& into) {
            try {
                constexpr std::string_view kList="(shapes left out: ";
                const auto at=report.find(kList);
                if(at==std::string::npos) return;
                std::string_view rest(report);
                rest.remove_prefix(at+kList.size());
                rest=rest.substr(0,rest.find(')'));
                while(!rest.empty()) {
                    const auto end=rest.find(", ");
                    const auto item=rest.substr(0,end);
                    if(const auto space=item.rfind(' ');space!=std::string_view::npos)
                        into[std::string(item.substr(0,space))]+=std::strtoull(std::string(item.substr(space+1)).c_str(),nullptr,10);
                    if(end==std::string_view::npos) break;
                    rest.remove_prefix(end+2);
                }
            } catch(const std::exception&) {}
        }
        // In-process baker runs directly on the in-memory scene JSON (no scene.json/report.json round-trip).
        // "runtime_bake_tool" writes scene.json and runs an external baker instead.
        int RunBaker(const json& sceneJson,const fs::path& work,const fs::path& output,const std::function<void()>& yield,json& resultOut,std::string& reportTextOut,std::string& error) {
            if(!S().settings.tool.empty()) {
                const auto scenePath=work/"scene.json";
                const auto reportPath=work/"report.json";
                {
                    std::ofstream out(scenePath,std::ios::binary|std::ios::trunc);
                    out<<sceneJson;
                    out.flush(); out.close();
                    if(!out) { error="cannot write "+Utf8(scenePath); return -1; }
                }
                const int code=RunTool(S().settings.tool,fs::absolute(scenePath),output,fs::absolute(reportPath),BELOW_NORMAL_PRIORITY_CLASS,S().settings.timeoutSeconds,error);
                reportTextOut=ReadText(reportPath);
                if(code==0) { try { resultOut=json::parse(reportTextOut); } catch(...) {} }
                return code;
            }
            std::string message;
            Fault fault;
            const int code=BakeSeh(&sceneJson,&output,&yield,&resultOut,&message,&fault);
            if(code==0) {
                reportTextOut.clear();
            } else if(code>0) {
                reportTextOut="PrecombineMesh: "+message;
                error="the baker: "+message;
            } else {
                S().bakerFault=fault;
                std::string models;
                if(const auto assets=sceneJson.find("assets");assets!=sceneJson.end() && assets->is_object())
                    for(const auto& [model,asset]:assets->items()) models+=(models.empty() ? "" : ", ")+model;
                reportTextOut="PrecombineMesh: "+FaultText(fault);
                error=std::format("the baker faulted ({}); this part stays original and nothing more is baked in-process this session. Models: {}",
                    FaultText(fault),models);
            }
            return code;
        }
        int RunTool(const fs::path& tool,const fs::path& input,const fs::path& output,const fs::path& report,DWORD priority,
                    uint32_t timeoutSeconds,std::string& error) {
            std::wstring command=L"\""+tool.wstring()+L"\" \""+input.wstring()+L"\" \""+output.wstring()+L"\"";
            SECURITY_ATTRIBUTES inherit{sizeof(inherit),nullptr,TRUE};
            HANDLE out=CreateFileW(report.wstring().c_str(),GENERIC_WRITE,FILE_SHARE_READ,&inherit,CREATE_ALWAYS,FILE_ATTRIBUTE_NORMAL,nullptr);
            if(out==INVALID_HANDLE_VALUE) { error="cannot create the report file"; return -1; }
            struct HandleGuard { HANDLE h=nullptr; ~HandleGuard() { if(h && h!=INVALID_HANDLE_VALUE) CloseHandle(h); } };
            HandleGuard outGuard{out};

            // Restrict inherited handles to `out` only so arbitrary game handles do not leak into child tools.
            SIZE_T attrSize=0;
            InitializeProcThreadAttributeList(nullptr,1,0,&attrSize);
            std::vector<std::byte> attrBuf(attrSize);
            auto* attrList=reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attrBuf.data());
            bool hasAttrList=attrSize>0 && InitializeProcThreadAttributeList(attrList,1,0,&attrSize)!=FALSE;
            struct AttrGuard { LPPROC_THREAD_ATTRIBUTE_LIST list=nullptr; ~AttrGuard() { if(list) DeleteProcThreadAttributeList(list); } } attrGuard{hasAttrList ? attrList : nullptr};
            HANDLE inheritedHandles[1]={out};
            if(hasAttrList && !UpdateProcThreadAttribute(attrList,0,PROC_THREAD_ATTRIBUTE_HANDLE_LIST,inheritedHandles,sizeof(inheritedHandles),nullptr,nullptr)) {
                DeleteProcThreadAttributeList(attrList);
                attrGuard.list=nullptr;
                hasAttrList=false;
            }

            STARTUPINFOEXW startup{};
            startup.StartupInfo.cb=hasAttrList ? sizeof(STARTUPINFOEXW) : sizeof(STARTUPINFOW);
            startup.StartupInfo.dwFlags=STARTF_USESTDHANDLES;
            startup.StartupInfo.hStdOutput=out; startup.StartupInfo.hStdError=out; startup.StartupInfo.hStdInput=nullptr;
            startup.lpAttributeList=hasAttrList ? attrList : nullptr;
            PROCESS_INFORMATION process{};
            const DWORD createFlags=CREATE_NO_WINDOW|CREATE_SUSPENDED|priority|(hasAttrList ? EXTENDED_STARTUPINFO_PRESENT : 0);
            // Started suspended, so it is placed in a kill-on-close Job and out of power throttling before its first thread runs.
            const BOOL ok=CreateProcessW(tool.wstring().c_str(),command.data(),nullptr,nullptr,TRUE,
                                         createFlags,nullptr,nullptr,&startup.StartupInfo,&process);
            CloseHandle(out); outGuard.h=nullptr;
            if(!ok) { error=std::format("cannot start {} (error {})",Utf8(tool),GetLastError()); return -1; }
            HandleGuard procGuard{process.hProcess}, threadGuard{process.hThread};

            // Kill-on-close job ensures the child cannot survive if the game exits or crashes mid-bake.
            HANDLE jobObj=CreateJobObjectW(nullptr,nullptr);
            HandleGuard jobGuard{jobObj};
            if(jobObj) {
                JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
                info.BasicLimitInformation.LimitFlags=JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                if(SetInformationJobObject(jobObj,JobObjectExtendedLimitInformation,&info,sizeof(info)))
                    AssignProcessToJobObject(jobObj,process.hProcess);
            }

            if(S().settings.anyCore) BakeSystem::AnyCoreProcess(process.hProcess);
            if(ResumeThread(process.hThread)==static_cast<DWORD>(-1)) {
                error=std::format("cannot resume {} (error {})",Utf8(tool),GetLastError());
                TerminateProcess(process.hProcess,2); WaitForSingleObject(process.hProcess,5000);
                return -1;
            }
            const DWORD waited=WaitForSingleObject(process.hProcess,timeoutSeconds*1000);
            DWORD code=1;
            if(waited==WAIT_TIMEOUT) {
                TerminateProcess(process.hProcess,2);
                WaitForSingleObject(process.hProcess,5000);
                error=Utf8(tool.filename())+" timed out";
                return -1;
            }
            if(waited!=WAIT_OBJECT_0) {
                TerminateProcess(process.hProcess,2);
                WaitForSingleObject(process.hProcess,5000);
                error=std::format("waiting for {} failed (error {})",Utf8(tool.filename()),GetLastError());
                return -1;
            }
            GetExitCodeProcess(process.hProcess,&code);
            if(code!=0) error=std::format("{} exited with code {}",Utf8(tool.filename()),code);
            return static_cast<int>(code);
        }

        std::string ReadText(const fs::path& path) {
            std::ifstream in(path,std::ios::binary|std::ios::ate);
            if(!in) return {};
            const auto end=in.tellg();
            if(end<=0) return {};
            std::string text(static_cast<size_t>(end),'\0');
            in.seekg(0,std::ios::beg);
            in.read(text.data(),static_cast<std::streamsize>(text.size()));
            text.resize(static_cast<size_t>(in.gcount()));
            return text;
        }
        void ReplaceFileWithRetry(const fs::path& temp,const fs::path& path) {
            for(int attempt=0;attempt<10;++attempt) {
                if(MoveFileExW(temp.c_str(),path.c_str(),MOVEFILE_REPLACE_EXISTING)) return;
                const DWORD err=GetLastError();
                if(err!=ERROR_SHARING_VIOLATION && err!=ERROR_ACCESS_DENIED) {
                    std::error_code ec; fs::remove(temp,ec);
                    throw std::runtime_error(std::format("cannot replace {} (error {})",Utf8(path),err));
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            const DWORD err=GetLastError();
            std::error_code ec; fs::remove(temp,ec);
            throw std::runtime_error(std::format("cannot replace {} after retries (error {})",Utf8(path),err));
        }
        // Readers see either the old or the new file, never a partial one.
        void WriteAtomicallyBytes(const fs::path& path,const char* data,size_t size) {
            auto temp=path;
            temp+=L".tmp";  // not through path::string(), which throws for characters outside the ANSI code page
            {
                std::ofstream out(temp,std::ios::binary|std::ios::trunc);
                if(size) out.write(data,static_cast<std::streamsize>(size));
                out.flush();
                out.close();
                if(!out) {
                    std::error_code ec; fs::remove(temp,ec);
                    throw std::runtime_error("cannot write "+Utf8(temp));
                }
            }
            ReplaceFileWithRetry(temp,path);
        }
        void WriteAtomically(const fs::path& path,const std::string& text) {
            WriteAtomicallyBytes(path,text.data(),text.size());
        }
        // Written, not copied: usvfs's copy hook is where the player's game crashed (ScratchDir).
        void WriteBytes(const fs::path& path,const std::string& bytes) {
            std::ofstream out(path,std::ios::binary|std::ios::trunc);
            out.write(bytes.data(),static_cast<std::streamsize>(bytes.size()));
            out.flush();
            out.close();
            if(!out) throw std::runtime_error("cannot write "+Utf8(path));
        }

        // index.json: the worker and the interior previs thread each rewrite only their cell's entry, from a fresh read,
        // under indexMutex (a reader holding the file open would also make the replacing rename fail).
        json ReadIndexUnlocked() {
            std::ifstream in(WorkDir()/"index.json");
            if(!in) return json::object();
            try { return json::parse(in); } catch(...) { return json::object(); }
        }
        json ReadIndex() { std::lock_guard lock(S().indexMutex); return ReadIndexUnlocked(); }
        void WriteIndexEntry(const std::string& cellKey,const json& entry) {
            std::lock_guard lock(S().indexMutex);
            auto index=ReadIndexUnlocked();
            index[cellKey]=entry;
            WriteAtomically(WorkDir()/"index.json",index.dump(1));
        }

        // Room groups observed when the player was in the cell ("<plugin>|<local>" -> group), for a later door pre-bake.
        // Schema 3: same-named sibling nodes told apart (RoomGroup); an older file is not used.
        std::map<std::string,std::string> ReadRooms(const std::string& cellKey) {
            std::map<std::string,std::string> rooms;
            try {
                std::ifstream in(RoomsDir()/(cellKey+".json"));
                if(!in) return rooms;
                const auto stored=json::parse(in);
                if(stored.value("schema",0)!=3) return rooms;
                for(const auto& [ref,group]:stored.at("references").items()) rooms.emplace(ref,group.get<std::string>());
            } catch(...) { rooms.clear(); }
            return rooms;
        }
        void WriteRooms(const std::string& cellKey,const Job& job) {
            json references=json::object();
            for(const auto& r:job.references) references[KeyText(r.refKey)]=BareRoomGroup(r.roomGroup);
            WriteAtomically(RoomsDir()/(cellKey+".json"),json{{"schema",3},{"cell",KeyText(job.cellKey)},{"references",references}}.dump());
        }

        // The previous bake's files: the merged manifest first (the loader reads manifests, and a manifest never names
        // a missing mesh), then each part manifest, then its meshes.
        void RemoveOutput(const std::string& cellKey,const json& previous) {
            if(!previous.is_object()) return;
            std::error_code ec;
            if(previous.value("merged",false)) fs::remove(fs::path(kManifestDir)/(cellKey+".json"),ec);
            if(const auto it=previous.find("previs");it!=previous.end() && it->is_string()) fs::remove(PrevisDir()/it->get<std::string>(),ec);
            // Exterior previs tables of the old bake ("<cell key>-<bake>-from-<camera cell>.pvs.json").
            if(const auto it=previous.find("bake");it!=previous.end() && it->is_string() && !it->get<std::string>().empty()) {
                const auto prefix=std::format("{}-{}-from-",cellKey,it->get<std::string>());
                std::vector<fs::path> stale;
                ec.clear();
                for(const auto& file:fs::directory_iterator(PrevisDir(),ec)) if(Utf8(file.path().filename()).starts_with(prefix)) stale.push_back(file.path());
                for(const auto& path:stale) fs::remove(path,ec);
            }
            if(const auto partsIt=previous.find("parts");partsIt!=previous.end() && partsIt->is_array())
            for(const auto& name:*partsIt) {
                if(!name.is_string()) continue;
                const auto path=PartsDir()/name.get<std::string>();
                std::vector<std::string> meshes;
                try {
                    const auto part=json::parse(ReadText(path));
                    for(const auto& chunk:part.at("chunks")) if(chunk.contains("mesh") && chunk.at("mesh").is_string()) meshes.push_back(chunk.at("mesh").get<std::string>());
                } catch(...) {}
                fs::remove(path,ec);
                for(const auto& mesh:meshes) fs::remove(MeshRoot()/mesh,ec);
            }
        }

        // Meshes of replaced bakes that RemoveOutput left behind up to 1.0.1 (see above): in each cell folder under
        // precombined/skyrim/rb only the bake its index entry names keeps its meshes, and a folder no entry names keeps
        // none. Only files named as the bake names them ("<bake>_<part>_<chunk>.nif", bake 16 hex digits) are removed,
        // and nothing at all without a readable index. The worker runs it before its first bake, so no bake is underway.
        // The cache 1.0.2 and older kept under Data (RuntimeBake and meshes/precombined/skyrim/rb), unused once the cache is
        // elsewhere (Config::DefaultCacheFolder, or sCacheFolder). Removed when the files are the game folder's own; under
        // Mod Organizer 2 (usvfs loaded) they sit in its overwrite folder and are left there, named once in the log, as
        // removing hundreds of files through usvfs is what this release keeps the bake away from.
        void RemoveOldDataCache() {
            const fs::path bake="Data/SKSE/Plugins/Precombines/RuntimeBake", meshes="Data/meshes/precombined/skyrim/rb";
            std::error_code ec;
            if(Config::CacheFolder().empty() || !fs::exists(bake/"index.json",ec) || ec) return;
            // A cache folder named under Data (sCacheFolder=Data, or Data/SKSE/Plugins/Precombines) holds the cache in use there.
            const auto key=[](const fs::path& path,bool& ok) -> std::wstring {
                std::error_code kec;
                const auto abs=fs::absolute(path,kec);
                if(kec) { ok=false; return {}; }
                auto text=fs::weakly_canonical(abs,kec).generic_wstring();
                if(kec || text.empty()) { ok=false; return {}; }
                for(auto& c:text) c=static_cast<wchar_t>(std::towlower(c));
                if(!text.ends_with(L'/')) text+=L'/';
                return text;
            };
            for(const auto& old:{bake,meshes})
                for(const auto& now:{Config::BakeDir(),Config::MeshRoot()}) {
                    bool okA=true, okB=true;
                    const auto a=key(old,okA), b=key(now,okB);
                    if(!okA || !okB || a.starts_with(b) || b.starts_with(a)) return;
                }
            std::uintmax_t bytes=0; size_t files=0;
            for(const auto& root:{bake,meshes}) {
                ec.clear();
                for(auto it=fs::recursive_directory_iterator(root,ec);!ec && it!=fs::recursive_directory_iterator();it.increment(ec)) {
                    std::error_code fec;
                    if(it->is_regular_file(fec) && !fec) {
                        ++files;
                        const auto size=it->file_size(fec);
                        if(!fec && size!=static_cast<std::uintmax_t>(-1)) bytes+=size;
                    }
                }
            }
            if(GetModuleHandleW(L"usvfs_x64.dll")) {
                logger::info("Runtime bake: the cache of older versions under Data ({} files, {} MB) is no longer used; with Mod Organizer 2 "
                    "it is in the overwrite folder (SKSE/Plugins/Precombines/RuntimeBake and meshes/precombined/skyrim/rb) and can be deleted",
                    files,bytes>>20);
                return;
            }
            ec.clear(); fs::remove_all(bake,ec);
            ec.clear(); fs::remove_all(meshes,ec);
            logger::info("Runtime bake: removed the cache of older versions under Data ({} files, {} MB)",files,bytes>>20);
        }

        void RemoveOrphanMeshes() {
            std::error_code ec;
            const auto root=MeshRoot()/"precombined"/"skyrim"/"rb";
            if(!fs::is_directory(root,ec)) return;
            const auto index=ReadIndex();
            if(!index.is_object() || index.empty()) return;
            const auto bakeName=[](const std::string& name) {
                if(name.size()<21 || !name.ends_with(".nif") || name[16]!='_') return false;
                for(size_t i=0;i<16;++i) if(!std::isxdigit(static_cast<unsigned char>(name[i]))) return false;
                return true;
            };
            uint64_t files=0,bytes=0,folders=0;
            for(const auto& folder:fs::directory_iterator(root,ec)) {
                if(!folder.is_directory(ec)) continue;
                const auto entry=index.find(Utf8(folder.path().filename()));
                std::string keep;
                if(entry!=index.end()) {
                    if(!entry->is_object() || entry->value("bake","").empty()) continue;  // unknown form: leave it
                    keep=entry->value("bake","")+"_";
                }
                std::vector<fs::path> stale;
                for(const auto& file:fs::directory_iterator(folder.path(),ec)) {
                    const auto name=Utf8(file.path().filename());
                    if(file.is_regular_file(ec) && bakeName(name) && (keep.empty() || !name.starts_with(keep))) stale.push_back(file.path());
                }
                for(const auto& path:stale) {
                    const auto size=fs::file_size(path,ec);
                    if(fs::remove(path,ec)) { ++files; if(size!=static_cast<std::uintmax_t>(-1)) bytes+=size; }
                }
                if(keep.empty() && fs::is_empty(folder.path(),ec) && fs::remove(folder.path(),ec)) ++folders;
            }
            if(files) logger::info("Runtime bake: removed {} meshes ({:.1f} MB) of replaced bakes left from earlier versions{}",files,bytes/1048576.0,
                                   folders ? std::format(", and {} empty cell folders",folders) : std::string());
        }

        // The cell field of a manifest, read from its start (the baker writes keys in sorted order, so "cell" comes
        // before "chunks"); the whole file is parsed only when that fails.
        json ManifestCell(const fs::path& path) {
            std::ifstream in(path,std::ios::binary);
            std::string head(65536,'\0');
            in.read(head.data(),static_cast<std::streamsize>(head.size()));
            head.resize(static_cast<size_t>(in.gcount()));
            if(const auto at=head.find("\"cell\"");at!=std::string::npos) {
                auto begin=head.find(':',at);
                if(begin!=std::string::npos) {
                    begin=head.find_first_not_of(" \t\r\n",begin+1);
                    const auto end=begin==std::string::npos ? begin : head[begin]=='{' ? head.find('}',begin)+1 : head.find_first_of(",}\r\n",begin);
                    if(end!=std::string::npos && end>begin) { try { return json::parse(head.substr(begin,end-begin)); } catch(...) {} }
                }
            }
            return json::parse(ReadText(path)).at("cell");
        }
        uint32_t ResolveForm(const json& value) {
            if(value.is_number_integer()) return value.get<uint32_t>();
            auto* handler=RE::TESDataHandler::GetSingleton();
            const auto plugin=value.at("plugin").get<std::string>();
            return handler ? handler->LookupFormID(value.at("id").get<RE::FormID>(),plugin) : 0;
        }
        // Cells whose manifest the release package (or another tool) ships: never baked or mixed with parts.
        void FindShippedCells() {
            const auto index=ReadIndex();
            std::set<std::string> merged;
            for(const auto& [key,entry]:index.items()) if(entry.is_object() && entry.value("merged",false)) merged.insert(key+".json");
            std::error_code ec;
            for(const auto& entry:fs::directory_iterator(kManifestDir,ec)) {
                const auto name=Lower(Utf8(entry.path().filename()));
                if(!entry.is_regular_file(ec) || !name.ends_with(".json") || merged.contains(name)) continue;
                try { if(const auto cell=ResolveForm(ManifestCell(entry.path()))) S().shippedCells.insert(cell); }
                catch(const std::exception& e) { logger::warn("Runtime bake: cannot read the cell of {}: {}",Utf8(entry.path()),e.what()); }
            }
        }

        // Community Shaders' Light Limit Fix shades point lights through clustered lists instead of each geometry's
        // first seven, so the light budget only adds chunks. Active when CommunityShaders.dll is loaded, its feature
        // file Data/Shaders/Features/LightLimitFix.ini exists (CS loads a feature only then), and "Disable at Boot"
        // in CommunityShaders/SettingsUser.json (else SettingsDefault.json) does not list "LightLimitFix"; or when
        // the standalone LightLimitFix.dll that preceded Community Shaders is loaded.
        std::string LightLimitFix() {
            if(GetModuleHandleW(L"LightLimitFix.dll")) return "LightLimitFix.dll";
            std::error_code ec;
            if(!GetModuleHandleW(L"CommunityShaders.dll") || !fs::exists("Data/Shaders/Features/LightLimitFix.ini",ec)) return {};
            for(const auto* file:{"Data/SKSE/Plugins/CommunityShaders/SettingsUser.json","Data/SKSE/Plugins/CommunityShaders/SettingsDefault.json"}) {
                try {
                    std::ifstream in(file);
                    if(!in) continue;
                    const auto settingsFile=json::parse(in,nullptr,true,true);
                    const auto boot=settingsFile.find("Disable at Boot");
                    if(boot==settingsFile.end() || !boot->is_object() || !boot->contains("LightLimitFix")) continue;
                    if(boot->at("LightLimitFix").get<bool>()) return {};
                    break;
                } catch(...) {}
            }
            return "Community Shaders Light Limit Fix";
        }

        json SceneHeader(const Job& job,const std::string& key) {
            // The baker names its output by "cell" (a number) and checks worldspace IDs below 0x1000000, so the scene
            // carries this load order's cell ID and the worldspace's local ID; each part then names both by plugin.
            json header={{"plugin","Skyrim.esm"},{"cell",job.cell},{"editor_id",job.editorID},{"chunk_size",S().settings.chunkSize},
                         {"source","runtime_bake"},{"cache_key",key},{"master_sha256","runtime"},{"record_skips",json::object()}};
            if(S().settings.shaderTypes!=std::vector<uint32_t>{0}) header["shader_types"]=S().settings.shaderTypes;
            if(S().settings.vertexCache) header["vertex_cache"]=true;
            if(S().settings.effectShaders) header["effect_shaders"]=true;
            if(job.interior) { header["schema"]=1; header["interior"]=true; }
            else {
                header["schema"]=2; header["interior"]=false;
                header["worldspace"]={{"form_id",job.worldspaceKey.local},{"editor_id",job.worldspaceEditorID}};
                header["grid"]={job.grid[0],job.grid[1]};
            }
            return header;
        }
        // The forms of a published manifest, by plugin and local ID (or by number for old readers).
        void NameForms(json& manifest,const Job& job) {
            manifest["cell"]=FormJson(job.cellKey);
            if(!job.interior) manifest["worldspace"]["form_id"]=FormJson(job.worldspaceKey);
        }

        // ---- Previs (setting "runtime_previs"; interiors) ----
        // The live navmeshes give the view cells (grid boxes the camera can occupy), as tools/previs_viewcells.py does
        // from the plugin records: every 256-unit box a triangle sample touches, from the floor up to eye height. After the
        // cell's last part, VisibilityEstimate renders cube maps from nine points in each view cell, on the GPU at idle
        // priority, and keeps the chunks a point sees (depth_probe), every chunk within 1,024 units, and every chunk inside
        // a light that reaches the cell or a visible chunk. Occluders are the cell's eligible references only, so the table
        // can only keep more than a full bake would.
        static constexpr double kViewCellSize=256.0, kEye=192.0, kNavSample=64.0;
        void GatherNavmesh(RE::TESObjectCELL* cell,Job& job) {
            auto* navs=cell->GetRuntimeData().navMeshes;
            if(!navs) return;
            for(const auto& nav:navs->navMeshes) {
                if(!nav) continue;
                const auto& vertices=nav->vertices;
                for(const auto& triangle:nav->triangles) {
                    std::array<float,9> t{};
                    bool valid=true;
                    for(int k=0;k<3 && valid;++k) {
                        const auto v=triangle.vertices[k];
                        valid=v<vertices.size();
                        if(valid) {
                            const auto& p=vertices[v].location;
                            valid=std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
                            if(valid) { t[3*k]=p.x; t[3*k+1]=p.y; t[3*k+2]=p.z; }
                        }
                    }
                    if(valid) job.navTriangles.push_back(t);
                }
            }
        }
        static std::vector<std::array<int64_t,3>> ViewCells(const std::vector<std::array<float,9>>& triangles,double size=kViewCellSize) {
            std::set<std::array<int64_t,3>> cells;
            const auto distance=[](const double* a,const double* b) { return std::sqrt((a[0]-b[0])*(a[0]-b[0])+(a[1]-b[1])*(a[1]-b[1])+(a[2]-b[2])*(a[2]-b[2])); };
            for(const auto& t:triangles) {
                const double a[3]={t[0],t[1],t[2]}, b[3]={t[3],t[4],t[5]}, c[3]={t[6],t[7],t[8]};
                const double edge=std::max({distance(a,b),distance(b,c),distance(c,a)});
                if(!std::isfinite(edge) || edge>65536.0) continue;
                const int steps=std::max(1,static_cast<int>(std::ceil(edge/kNavSample)));
                for(int i=0;i<=steps;++i) for(int j=0;j<=steps-i;++j) {
                    const double u=double(i)/steps, w=double(j)/steps;
                    double p[3];
                    for(int k=0;k<3;++k) p[k]=a[k]+u*(b[k]-a[k])+w*(c[k]-a[k]);
                    const auto ix=static_cast<int64_t>(std::floor(p[0]/size)), iy=static_cast<int64_t>(std::floor(p[1]/size));
                    const auto top=static_cast<int64_t>(std::floor((p[2]+kEye)/size));
                    for(auto iz=static_cast<int64_t>(std::floor(p[2]/size));iz<=top;++iz) cells.insert({ix,iy,iz});
                }
            }
            return {cells.begin(),cells.end()};
        }
        // Per view cell, plausible camera positions as fractions of the cell: navmesh samples every `step` units at camera
        // heights 64, 120.5 and 184, at most one per `box`-unit box and `limit` per cell (tools/previs_sampling_check.py
        // camera_points, as tools/previs_exterior.py bakes). A 512-unit exterior view cell's fixed corner points stand up
        // to 435 units above the ground and see over every roof and hill (regress157: nothing hidden at Whiterun's marker).
        static std::map<std::array<int64_t,3>,std::vector<std::array<double,3>>> CameraPoints(const std::vector<std::array<float,9>>& triangles,
                                                                                               double size,double step=32.0,double box=128.0,size_t limit=8) {
            std::map<std::array<int64_t,3>,std::map<std::array<int64_t,3>,std::array<double,3>>> found;
            const auto distance=[](const double* a,const double* b) { return std::sqrt((a[0]-b[0])*(a[0]-b[0])+(a[1]-b[1])*(a[1]-b[1])+(a[2]-b[2])*(a[2]-b[2])); };
            for(const auto& t:triangles) {
                const double a[3]={t[0],t[1],t[2]}, b[3]={t[3],t[4],t[5]}, c[3]={t[6],t[7],t[8]};
                const double edge=std::max({distance(a,b),distance(b,c),distance(c,a)});
                if(!std::isfinite(edge) || edge>65536.0) continue;
                const int steps=std::max(1,static_cast<int>(std::ceil(edge/step)));
                for(int i=0;i<=steps;++i) for(int j=0;j<=steps-i;++j) {
                    const double u=double(i)/steps, w=double(j)/steps;
                    double p[3];
                    for(int k=0;k<3;++k) p[k]=a[k]+u*(b[k]-a[k])+w*(c[k]-a[k]);
                    for(const double h:{64.0,120.5,184.0}) {
                        const double z=p[2]+h;
                        const std::array<int64_t,3> key{static_cast<int64_t>(std::floor(p[0]/size)),static_cast<int64_t>(std::floor(p[1]/size)),
                                                        static_cast<int64_t>(std::floor(z/size))};
                        auto& bucket=found[key];
                        const std::array<int64_t,3> slot{static_cast<int64_t>(std::floor(p[0]/box)),static_cast<int64_t>(std::floor(p[1]/box)),
                                                         static_cast<int64_t>(std::floor(z/box))};
                        if(bucket.size()<limit && !bucket.contains(slot))
                            bucket.emplace(slot,std::array<double,3>{p[0]/size-double(key[0]),p[1]/size-double(key[1]),z/size-double(key[2])});
                    }
                }
            }
            std::map<std::array<int64_t,3>,std::vector<std::array<double,3>>> out;
            for(const auto& [key,bucket]:found) for(const auto& [slot,point]:bucket) out[key].push_back(point);
            return out;
        }
        // ---- Interior previs (setting "runtime_previs"), on a thread of its own ----
        // A render takes minutes (Ustengrav02: 10 on an idle GPU) and far longer while the game keeps the GPU busy
        // (regress161, the user's mods uncapped at 300 fps: over 46 minutes), so it does not run on the worker: the next
        // cell's chunks bake meanwhile (regress161: Ustengrav01's waited behind the render the whole time).
        // ---- Previs tables, schema 2 (runtime_previs_method "cells", the default; generator/PrevisTable.h) ----
        bool DiskLow();
        int PrevisFace() { return S().settings.previsFaceSize>0 ? S().settings.previsFaceSize : (S().settings.previsMethod=="cells" ? 256 : 128); }
        const std::string& PrevisMethod() { return S().settings.previsMethod; }
        std::string InteriorPrevisSignature() {
            const auto& cfg=S().settings;
            const auto text=std::format("{}|{}|{}|{:.2f}|{}|{}",cfg.previsMethod,PrevisFace(),cfg.previsGuard,
                                        cfg.previsNearDistance,int(cfg.previsShadowLights),cfg.previsGpu);
            return HashHex(text.data(),text.size());
        }
        json CellsSettings(json walk) {
            const auto& cfg=S().settings;
            json pv={{"view_cell_z",256.0},{"walk",std::move(walk)},{"face_size",PrevisFace()},{"guard",cfg.previsGuard},
                     {"near_distance",cfg.previsNearDistance}};
            if(!cfg.previsGpu.empty()) { pv["gpu"]=cfg.previsGpu; pv["gpu_duty"]=cfg.previsGpuDuty; }
            return pv;
        }
        static json WalkJson(const std::vector<std::array<float,9>>& triangles) {
            json walk=json::array();
            for(const auto& t:triangles) walk.push_back(t);
            return walk;
        }
        // A reference that can vanish in play (an enable parent turns it off) is drawn in the bake's scene but never trusted
        // to hide anything: the table cannot follow its state.
        static json PrevisInstance(const Reference& r) {
            json item={{"ref",r.ref},{"base_type","STAT"},{"model",r.model},{"position",r.position},{"rotation",r.rotation},{"scale",r.scale}};
            if(!r.enableParent.plugin.empty()) item["occluder"]=false;
            return item;
        }
        // The occluder references a table relies on, by plugin: {"<plugin>": [local ID, x, y, z, ...]} at a tenth of a unit.
        static json OccluderJson(const json& used,const std::vector<const Reference*>& instanceRefs) {
            json out=json::object();
            for(const auto& index:used) {
                const auto i=index.get<size_t>();
                if(i>=instanceRefs.size() || !instanceRefs[i]) continue;
                const auto& r=*instanceRefs[i];
                auto& list=out[r.refKey.plugin];
                if(list.is_null()) list=json::array();
                list.push_back(r.refKey.local);
                for(const float v:r.position) list.push_back(std::round(double(v)*10.0)/10.0);
            }
            return out;
        }
        // One table file's set fields from a "previs" output table.
        static void PutSets(json& table,const json& part) {
            for(const char* key:{"bits","slot_sets","sets","keyframes","flips"}) table[key]=part.at(key);
        }
        void BakeCellsPrevis(const InteriorPrevis& task) {
            const auto& job=task.job;
            const auto& cellKey=task.cellKey;
            const auto& chunks=task.chunks;
            const auto begin=Clock::now();
            if(job.navTriangles.empty()) { logger::info("Runtime previs: cell {} has no navmesh; no table",cellKey); return; }
            json assets=json::object(), instances=json::array();
            std::vector<const Reference*> instanceRefs;
            std::map<std::string,uint32_t> runtimeRef;
            for(const auto& r:job.references) {
                const auto found=task.assets.find(r.model);
                if(found==task.assets.end()) continue;
                assets[r.model]=found->second;
                instances.push_back(PrevisInstance(r));
                instanceRefs.push_back(&r);
                runtimeRef.emplace(FormJson(r.refKey).dump(),r.ref);
            }
            json grouped=json::array(), objects=json::array();
            for(const auto& chunk:chunks) {
                json sources=json::array();
                for(const auto& source:chunk.at("sources")) {
                    const auto found=runtimeRef.find(source.at("ref").dump());
                    if(found==runtimeRef.end()) throw std::runtime_error("a chunk source is not among the cell's references");
                    sources.push_back({{"ref",found->second},{"path",source.at("path")}});
                }
                grouped.push_back({{"file",Utf8(fs::absolute(MeshRoot()/chunk.at("mesh").get<std::string>()))},{"origin",chunk.at("origin")},{"sources",std::move(sources)}});
                objects.push_back(chunk.at("mesh"));
            }
            auto pv=CellsSettings(WalkJson(job.navTriangles));
            pv["view_cell_xy"]=256.0;
            if(S().settings.previsShadowLights) {
                json lights=json::array();
                for(const auto& l:job.lights) if(l[3]+128.0>0) lights.push_back({l[0],l[1],l[2],l[3]+128.0});  // + the attach-node pad
                pv["shadow_lights"]=std::move(lights);
            }
            json request={{"schema",1},{"threads",S().settings.previsThreads},{"near",15.0},{"depth_epsilon",1e-4},{"assets",std::move(assets)},
                          {"instances",std::move(instances)},{"groupings",json::array({json{{"name","runtime"},{"chunks",std::move(grouped)}}})},
                          {"views",json::array()},{"frames",json::array()},{"previs",std::move(pv)}};
            const auto work=ScratchDir()/"work"/(cellKey+"-previs");
            std::error_code ec;
            fs::remove_all(work,ec); fs::create_directories(work);
            {
                std::ofstream out(work/"request.json",std::ios::binary|std::ios::trunc);
                out<<request; out.flush(); out.close();
                if(!out) throw std::runtime_error("cannot write previs request.json");
            }
            std::string error;
            const int code=RunTool(S().settings.previsTool,fs::absolute(work/"request.json"),fs::absolute(work/"output.json"),fs::absolute(work/"report.txt"),
                                   IDLE_PRIORITY_CLASS,S().settings.previsTimeoutSeconds,error);
            if(code!=0) throw std::runtime_error(error.empty() ? "VisibilityEstimate failed" : error);
            const auto output=json::parse(ReadText(work/"output.json"));
            const auto& grouping=output.at("groupings").at(0);
            const auto& result=output.at("previs");
            // A chunk's boxes come from its matched sources: an unmatched or duplicated source would leave geometry out.
            if(grouping.value("unmatched_sources",0)!=0 || grouping.value("duplicate_members",0)!=0 || grouping.value("count_mismatches",0)!=0 ||
               result.at("tables").size()!=1 || result.at("tables").at(0).at("bits").get<size_t>()!=chunks.size())
                throw std::runtime_error(std::format("grouping problems (unmatched {}, duplicates {}, count mismatches {})",
                    grouping.value("unmatched_sources",0),grouping.value("duplicate_members",0),grouping.value("count_mismatches",0)));
            const auto& part=result.at("tables").at(0);
            const auto name=std::format("{}-{}.pvs.json",cellKey,task.bake);
            const auto seconds=std::chrono::duration<double>(Clock::now()-begin).count();
            json table={{"schema",2},{"kind","runtime_pvs"},{"cell",FormJson(job.cellKey)},{"cell_key",cellKey},{"bake",task.bake},
                        {"objects",std::move(objects)},{"grid",result.at("grid")},{"slots",result.at("slots")},{"boxes",result.at("boxes")},
                        {"occluders",OccluderJson(part.at("occluders"),instanceRefs)},{"shadow_lights",result.at("shadow_lights")},
                        {"settings",result.at("settings")},{"stats",result.at("stats")},{"seconds",seconds}};
            PutSets(table,part);
            fs::create_directories(PrevisDir());
            WriteAtomically(PrevisDir()/name,table.dump());
            {
                std::lock_guard lock(S().indexMutex);
                auto index=ReadIndexUnlocked();
                if(index.contains(cellKey) && index[cellKey].value("bake","")==task.bake) {
                    index[cellKey]["previs"]=name;
                    index[cellKey]["previs_method"]=PrevisMethod();
                    index[cellKey]["previs_signature"]=InteriorPrevisSignature();
                    WriteAtomically(WorkDir()/"index.json",index.dump(1));
                }
            }
            fs::remove_all(work,ec);
            const bool accepted=S().offerPrevis && S().offerPrevis(name.c_str());
            const auto& stats=result.at("stats");
            logger::info("Runtime previs: cell {} ({}): {} view cells, {} chunks, {:.1f} hidden per view cell ({} put back by the ray check), {} samples rendered, in {:.1f} s ({}){}",
                cellKey,job.editorID,stats.value("view_cells",0),chunks.size(),stats.value("mean_hidden_chunks",0.0),stats.value("check_restored",0),
                stats.value("samples_rendered",0),seconds,S().settings.previsGpu.empty() ? "CPU" : "GPU "+S().settings.previsGpu,accepted ? ", handed to the precombine plugin" : "");
        }
        void BakePrevis(const InteriorPrevis& task) {
            if(S().settings.previsMethod=="cells") { BakeCellsPrevis(task); return; }
            const auto& job=task.job;
            const auto& cellKey=task.cellKey;
            const auto& chunks=task.chunks;
            const auto begin=Clock::now();
            const auto cells=ViewCells(job.navTriangles);
            if(cells.empty()) { logger::info("Runtime previs: cell {} has no navmesh view cells; no table",cellKey); return; }
            json assets=json::object(), instances=json::array();
            std::map<std::string,uint32_t> runtimeRef;  // a part's {id, plugin} source reference -> this load order's form ID
            for(const auto& r:job.references) {
                const auto found=task.assets.find(r.model);
                if(found==task.assets.end()) continue;
                assets[r.model]=found->second;
                instances.push_back({{"ref",r.ref},{"base_type","STAT"},{"model",r.model},{"position",r.position},{"rotation",r.rotation},{"scale",r.scale}});
                runtimeRef.emplace(FormJson(r.refKey).dump(),r.ref);
            }
            json grouped=json::array(), objects=json::array();
            for(const auto& chunk:chunks) {
                json sources=json::array();
                for(const auto& source:chunk.at("sources")) {
                    const auto found=runtimeRef.find(source.at("ref").dump());
                    if(found==runtimeRef.end()) throw std::runtime_error("a chunk source is not among the cell's references");
                    sources.push_back({{"ref",found->second},{"path",source.at("path")}});
                }
                grouped.push_back({{"file",Utf8(fs::absolute(MeshRoot()/chunk.at("mesh").get<std::string>()))},
                                   {"origin",chunk.at("origin")},{"sources",std::move(sources)}});
                objects.push_back(chunk.at("mesh"));
            }
            json lights=json::array();
            for(const auto& l:job.lights) if(l[3]+128.0>0) lights.push_back({l[0],l[1],l[2],l[3]+128.0});  // + the attach-node pad
            json points=json::array({json::array({0.5,0.5,0.5})});
            for(const double x:{0.15,0.85}) for(const double y:{0.15,0.85}) for(const double z:{0.15,0.85}) points.push_back({x,y,z});
            json viewCells=json::array();
            for(const auto& c:cells) viewCells.push_back({c[0],c[1],c[2]});
            json request={{"schema",1},{"threads",2},{"near",15.0},{"depth_epsilon",1e-4},{"assets",std::move(assets)},
                          {"instances",std::move(instances)},{"groupings",json::array({json{{"name","runtime"},{"chunks",std::move(grouped)}}})},
                          {"views",json::array()},{"frames",json::array()},
                          {"pvs",{{"view_cell_size",kViewCellSize},{"view_cells",std::move(viewCells)},{"points",std::move(points)},
                                  {"face_size",PrevisFace()},{"margin",1024.0},{"rule_mask",36},{"shadow_lights",std::move(lights)}}}};
            if(!S().settings.previsGpu.empty()) { request["pvs"]["gpu"]=S().settings.previsGpu; request["pvs"]["gpu_duty"]=S().settings.previsGpuDuty; }
            if(S().settings.previsMethod=="portals") { request["pvs"]["method"]="portals"; request["threads"]=S().settings.previsThreads; }
            const auto work=ScratchDir()/"work"/(cellKey+"-previs");
            std::error_code ec;
            fs::remove_all(work,ec); fs::create_directories(work);
            {
                std::ofstream out(work/"request.json",std::ios::binary|std::ios::trunc);
                out<<request; out.flush(); out.close();
                if(!out) throw std::runtime_error("cannot write previs request.json");
            }
            std::string error;
            const int code=RunTool(S().settings.previsTool,fs::absolute(work/"request.json"),fs::absolute(work/"output.json"),fs::absolute(work/"report.txt"),
                                   IDLE_PRIORITY_CLASS,S().settings.previsTimeoutSeconds,error);
            if(code!=0) throw std::runtime_error(error.empty() ? "VisibilityEstimate failed" : error);
            const auto output=json::parse(ReadText(work/"output.json"));
            const auto& grouping=output.at("groupings").at(0);
            // A chunk's visibility is the union of its matched sources: an unmatched or duplicated source would under-report.
            if(grouping.value("unmatched_sources",0)!=0 || grouping.value("duplicate_members",0)!=0 || grouping.value("count_mismatches",0)!=0 ||
               output.at("pvs").at("chunks").get<size_t>()!=chunks.size())
                throw std::runtime_error(std::format("grouping problems (unmatched {}, duplicates {}, count mismatches {})",
                    grouping.value("unmatched_sources",0),grouping.value("duplicate_members",0),grouping.value("count_mismatches",0)));
            const auto name=std::format("{}-{}.pvs.json",cellKey,task.bake);
            const auto seconds=std::chrono::duration<double>(Clock::now()-begin).count();
            json table={{"schema",1},{"kind","runtime_pvs"},{"cell",FormJson(job.cellKey)},{"cell_key",cellKey},{"bake",task.bake},
                        {"view_cell_size",kViewCellSize},{"objects",std::move(objects)},{"view_cells",output.at("pvs").at("view_cells")},
                        {"stats",output.at("pvs").at("stats")},{"seconds",seconds}};
            fs::create_directories(PrevisDir());
            WriteAtomically(PrevisDir()/name,table.dump());
            {
                std::lock_guard lock(S().indexMutex);
                auto index=ReadIndexUnlocked();
                if(index.contains(cellKey) && index[cellKey].value("bake","")==task.bake) {
                    index[cellKey]["previs"]=name;
                    index[cellKey]["previs_method"]=PrevisMethod();
                    index[cellKey]["previs_signature"]=InteriorPrevisSignature();
                    WriteAtomically(WorkDir()/"index.json",index.dump(1));
                }
            }
            fs::remove_all(work,ec);
            const bool accepted=S().offerPrevis && S().offerPrevis(name.c_str());
            logger::info("Runtime previs: cell {} ({}): {} view cells, {} chunks in {:.1f} s ({}){}",cellKey,job.editorID,cells.size(),chunks.size(),
                seconds,(S().settings.previsMethod=="portals" ? std::string("portals, points rendered on ") : std::string())+
                    (S().settings.previsGpu.empty() ? "CPU" : "GPU "+S().settings.previsGpu),accepted ? ", handed to the precombine plugin" : "");
        }
        // Worker thread: a baked interior, copied with the files of its meshes.
        void OfferInteriorPrevis(const Job& job,const std::string& cellKey,const std::string& bake,json chunks) {
            InteriorPrevis task{job,cellKey,bake,std::move(chunks),{}};
            for(const auto& r:job.references)
                if(const auto found=S().assetStore.find(r.model);found!=S().assetStore.end() && found->second.ok) task.assets[r.model]=Utf8(found->second.file);
            { std::lock_guard lock(S().previsMutex); S().previsArrivals.push_back(std::move(task)); }
            S().previsReady.notify_one();
        }
        void InteriorPrevisWorker() {
            SetThreadPriority(GetCurrentThread(),THREAD_PRIORITY_IDLE);
            if(S().settings.anyCore) BakeSystem::AnyCoreThread();
            while(true) {
                InteriorPrevis task;
                {
                    std::unique_lock lock(S().previsMutex);
                    S().previsReady.wait(lock,[]{ return !S().previsArrivals.empty(); });
                    task=std::move(S().previsArrivals.front());
                    S().previsArrivals.pop_front();
                }
                if(DiskLow()) {
                    logger::info("Runtime previs: cell {} skipped while cache drive is low on space",task.cellKey);
                    continue;
                }
                try { std::lock_guard render(S().renderMutex); BakePrevis(task); }
                catch(const std::exception& e) { logger::error("Runtime previs: cell {} has no table: {}",task.cellKey,e.what()); }
            }
        }

        // ---- Exterior previs (settings "runtime_previs" and "runtime_previs_exterior") ----
        void GatherTerrain(RE::TESObjectCELL* cell,Job& job) {
            auto* land=cell->GetRuntimeData().cellLand;
            if(!land || !land->loadedData) return;
            // TESObjectLAND::GetNiPointHeight adds the float at LoadedLandData+0x49C0 (the land's base height).
            const float base=*reinterpret_cast<const float*>(reinterpret_cast<const std::byte*>(land->loadedData)+0x49C0);
            if(!std::isfinite(base)) return;
            auto stitched=Exterior::StitchTerrain(land->loadedData->heights,base);
            for(const float h:stitched) if(!std::isfinite(h)) return;
            job.terrain=std::move(stitched);
            // The first cells' corners and centre, compared offline with tools/terrain.py's heights from the records.
            static std::atomic<int> logged{0};
            if(logged.fetch_add(1)<4) {
                const auto& t=job.terrain;
                logger::info("Runtime exterior previs: terrain of cell {},{}: base {:.1f}; south-west {:.1f}, south-east {:.1f}, north-west {:.1f}, north-east {:.1f}, centre {:.1f}",
                    job.grid[0],job.grid[1],base,t[0],t[32],t[32*33],t[33*33-1],t[16*33+16]);
            }
        }
        constexpr double kExteriorViewCell=512.0;
        constexpr auto kExteriorPartialWait=std::chrono::seconds(120);
        // Worker thread: a finished exterior cell, copied with the files of its meshes (assetStore is the worker's).
        void OfferExterior(const Job& job,const std::string& cellKey,const std::string& key,const std::string& bake,json chunks) {
            ExteriorCell cell;
            cell.cellKey=cellKey; cell.key=job.cellKey; cell.world=job.worldspace; cell.grid=job.grid;
            cell.references=job.references; cell.terrain=job.terrain; cell.navTriangles=job.navTriangles; cell.lights=job.lights;
            cell.bakeKey=key; cell.bake=bake; cell.chunks=std::move(chunks);
            cell.occluders=job.occluders;
            for(const auto* list:{&job.references,&job.occluders})
                for(const auto& r:*list)
                    if(const auto& asset=StoreMesh(r.model);asset.ok) cell.assets[r.model]=Utf8(asset.file);
            { std::lock_guard lock(S().exteriorMutex); S().exteriorArrivals.push_back(std::move(cell)); }
            S().exteriorReady.notify_one();
        }
        using ExteriorGrid=std::map<std::tuple<uint32_t,int32_t,int32_t>,ExteriorCell>;
        // Schema 2 outdoors: camera cell `a`'s square in 512-unit view cells over its terrain and navmesh, against the chunks
        // of the region; one table per chunk cell (<chunk cell>-<bake>-from-<camera cell>.pvs.json, as schema 1 names them),
        // each holding the camera cell's view cells, that cell's chunk bits, the region cells whose occluders and terrain the
        // render used (with their bakes), and the occluder references between the camera cell and those chunks.
        void BakeCellsExterior(const std::vector<const ExteriorCell*>& region,const ExteriorCell& a,const std::vector<std::array<double,4>>& shadowLights,
                               const std::string& signature,const json& before,json& signatures,Clock::time_point begin) {
            json assets=json::object(), instances=json::array(), terrain=json::array(), regionJson=json::array();
            std::vector<const Reference*> instanceRefs;
            std::map<std::string,uint32_t> runtimeRef;  // a part's {id, plugin} source reference -> this load order's form ID
            for(const auto* r:region) {
                for(const auto* list:{&r->references,&r->occluders})
                    for(const auto& ref:*list) {
                        const auto file=r->assets.find(ref.model);
                        if(file==r->assets.end()) continue;
                        assets[ref.model]=file->second;
                        instances.push_back(PrevisInstance(ref));
                        instanceRefs.push_back(&ref);
                        if(list==&r->references) runtimeRef.emplace(FormJson(ref.refKey).dump(),ref.ref);
                    }
                const bool hasTerrain=r->terrain.size()==size_t(Exterior::kSide)*Exterior::kSide;
                if(hasTerrain) {
                    json heights=json::array();
                    for(const float h:r->terrain) heights.push_back(h-8.f);
                    terrain.push_back({{"land",0},{"origin",{r->grid[0]*Exterior::kCell,r->grid[1]*Exterior::kCell}},{"step",Exterior::kStep},
                                       {"side",Exterior::kSide},{"heights",std::move(heights)}});
                }
                regionJson.push_back({{"cell",FormJson(r->key)},{"cell_key",r->cellKey},{"bake",r->bake},{"terrain",hasTerrain}});
            }
            struct Target { const ExteriorCell* cell; size_t start=0, count=0; json objects=json::array(); };
            std::vector<Target> targets;
            json grouped=json::array(), splits=json::array();
            for(const auto* r:region) {
                Target t{r,grouped.size()};
                for(const auto& chunk:r->chunks) {
                    json sources=json::array();
                    bool known=true;
                    for(const auto& source:chunk.at("sources")) {
                        const auto found=runtimeRef.find(source.at("ref").dump());
                        if(found==runtimeRef.end()) { known=false; break; }
                        sources.push_back({{"ref",found->second},{"path",source.at("path")}});
                    }
                    if(!known) continue;  // left out of the table: never hidden
                    grouped.push_back({{"file",Utf8(fs::absolute(MeshRoot()/chunk.at("mesh").get<std::string>()))},
                                       {"origin",chunk.at("origin")},{"sources",std::move(sources)}});
                    t.objects.push_back(chunk.at("mesh"));
                }
                t.count=grouped.size()-t.start;
                if(t.count) { splits.push_back({t.start,t.count}); targets.push_back(std::move(t)); }
            }
            if(targets.empty()) return;
            auto pv=CellsSettings(WalkJson(a.navTriangles));
            pv["view_cell_xy"]=kExteriorViewCell;
            pv["area"]={a.grid[0]*Exterior::kCell,a.grid[1]*Exterior::kCell,(a.grid[0]+1)*Exterior::kCell,(a.grid[1]+1)*Exterior::kCell};
            pv["splits"]=std::move(splits);
            if(S().settings.previsShadowLights) {
                json lights=json::array();
                for(const auto& l:shadowLights) if(l[3]+128.0>0) lights.push_back({l[0],l[1],l[2],l[3]+128.0});  // + the attach-node pad
                pv["shadow_lights"]=std::move(lights);
            }
            json request={{"schema",1},{"threads",S().settings.previsThreads},{"near",15.0},{"depth_epsilon",1e-4},{"assets",std::move(assets)},
                          {"instances",std::move(instances)},{"terrain",std::move(terrain)},
                          {"groupings",json::array({json{{"name","runtime-exterior"},{"chunks",std::move(grouped)}}})},
                          {"views",json::array()},{"frames",json::array()},{"previs",std::move(pv)}};
            const auto work=ScratchDir()/"work"/(a.cellKey+"-exterior-previs");
            std::error_code ec;
            fs::remove_all(work,ec); fs::create_directories(work);
            {
                std::ofstream out(work/"request.json",std::ios::binary|std::ios::trunc);
                out<<request; out.flush(); out.close();
                if(!out) throw std::runtime_error("cannot write exterior previs request.json");
            }
            std::string error;
            const int code=RunTool(S().settings.previsTool,fs::absolute(work/"request.json"),fs::absolute(work/"output.json"),fs::absolute(work/"report.txt"),
                                   IDLE_PRIORITY_CLASS,S().settings.previsTimeoutSeconds,error);
            if(code!=0) throw std::runtime_error(error.empty() ? "VisibilityEstimate failed" : error);
            const auto output=json::parse(ReadText(work/"output.json"));
            const auto& grouping=output.at("groupings").at(0);
            const auto& result=output.at("previs");
            const auto& tables=result.at("tables");
            bool sizes=tables.size()==targets.size();
            for(size_t i=0;sizes && i<targets.size();++i) sizes=tables[i].at("bits").get<size_t>()==targets[i].count && tables[i].at("start").get<size_t>()==targets[i].start;
            if(grouping.value("unmatched_sources",0)!=0 || grouping.value("duplicate_members",0)!=0 || grouping.value("count_mismatches",0)!=0 || !sizes)
                throw std::runtime_error(std::format("grouping problems (unmatched {}, duplicates {}, count mismatches {})",
                    grouping.value("unmatched_sources",0),grouping.value("duplicate_members",0),grouping.value("count_mismatches",0)));
            const auto seconds=std::chrono::duration<double>(Clock::now()-begin).count();
            json names=json::array();
            fs::create_directories(PrevisDir());
            const auto& boxes=result.at("boxes");
            for(size_t i=0;i<targets.size();++i) {
                const auto& t=targets[i];
                const auto& part=tables[i];
                json slice=json::array();
                for(size_t k=t.start;k<t.start+t.count;++k) slice.push_back(boxes.at(k));
                const auto name=std::format("{}-{}-from-{}.pvs.json",t.cell->cellKey,t.cell->bake,a.cellKey);
                json table={{"schema",2},{"kind","runtime_pvs_exterior"},{"cell",FormJson(t.cell->key)},{"cell_key",t.cell->cellKey},
                            {"bake",t.cell->bake},{"from_cell_key",a.cellKey},{"from_cell",FormJson(a.key)},{"from_grid",{a.grid[0],a.grid[1]}},
                            {"objects",t.objects},{"grid",result.at("grid")},{"slots",result.at("slots")},{"boxes",std::move(slice)},
                            {"occluders",OccluderJson(part.at("occluders"),instanceRefs)},{"region",regionJson},
                            {"shadow_lights",result.at("shadow_lights")},{"settings",result.at("settings")},{"stats",result.at("stats")},{"seconds",seconds}};
                PutSets(table,part);
                WriteAtomically(PrevisDir()/name,table.dump());
                names.push_back(name);
            }
            for(const auto& old:before.value("tables",json::array()))
                if(std::find(names.begin(),names.end(),old)==names.end()) fs::remove(PrevisDir()/old.get<std::string>(),ec);
            signatures[a.cellKey]={{"signature",signature},{"tables",names},{"region",region.size()},{"seconds",seconds}};
            WriteAtomically(WorkDir()/"exterior-previs.json",signatures.dump(1));
            fs::remove_all(work,ec);
            size_t offered=0;
            if(S().offerPrevis) for(const auto& name:names) offered+=S().offerPrevis(name.get<std::string>().c_str());
            const auto& stats=result.at("stats");
            logger::info("Runtime exterior previs: camera cell {},{} ({}): {} view cells, {:.1f} of {} region chunks hidden per view cell ({} put back by the ray check), {} samples rendered, in {:.1f} s; {} tables, {} handed to the precombine plugin",
                a.grid[0],a.grid[1],a.cellKey,stats.value("view_cells",0),stats.value("mean_hidden_chunks",0.0),stats.value("chunks",0),stats.value("check_restored",0),
                stats.value("samples_rendered",0),seconds,names.size(),offered);
        }
        static std::string HashOccluderList(const std::vector<Reference>& list,const std::map<std::string,std::string>& assets) {
            std::vector<std::string> rows;
            rows.reserve(list.size());
            for(const auto& r:list) {
                const auto it=assets.find(r.model);
                const std::string_view asset=it!=assets.end() ? std::string_view(it->second) : std::string_view();
                rows.push_back(std::format("{}|{}|{}|{:.2f},{:.2f},{:.2f}|{:.5f},{:.5f},{:.5f}|{:.4f}",
                    KeyText(r.refKey),r.model,asset,r.position[0],r.position[1],r.position[2],
                    r.rotation[0],r.rotation[1],r.rotation[2],r.scale));
            }
            std::sort(rows.begin(),rows.end());
            std::string flat;
            for(const auto& row:rows) { flat+=row; flat+='\n'; }
            return HashHex(flat.data(),flat.size());
        }
        // Renders camera cell `a`'s view cells against the chunks of the cells within two of it, unless the same inputs
        // were rendered before (exterior-previs.json), and hands the tables to the precombine plugin.
        void BakeExteriorPrevis(const ExteriorGrid& cells,const ExteriorCell& a,json& signatures) {
            const auto begin=Clock::now();
            std::vector<const ExteriorCell*> region;
            for(int dy=-2;dy<=2;++dy) for(int dx=-2;dx<=2;++dx)
                if(const auto found=cells.find({a.world,a.grid[0]+dx,a.grid[1]+dy});found!=cells.end()) region.push_back(&found->second);
            // Shadow lights: every light that reaches a region cell. Each cell keeps only the lights that reach it (review
            // B4), so the camera cell's own list would miss lights of a visible chunk two cells away. Hashed into the
            // signature, since the bake key carries no lights without a light budget.
            std::vector<std::array<double,4>> shadowLights;
            for(const auto* r:region) shadowLights.insert(shadowLights.end(),r->lights.begin(),r->lights.end());
            Exterior::MergeLights(shadowLights);
            const auto navHash=HashHex(a.navTriangles.data(),a.navTriangles.size()*sizeof(a.navTriangles[0]));
            std::string text=std::format("camera-points-v2|{}|{}|{}|{}|{}|",a.cellKey,navHash,PrevisFace(),S().settings.previsGpu,
                HashHex(shadowLights.data(),shadowLights.size()*sizeof(shadowLights[0])));
            // The cells method's own settings: a table of another method or setting is rendered again.
            if(S().settings.previsMethod=="cells")
                text+=std::format("cells|{}|{}|{}|",S().settings.previsGuard,S().settings.previsNearDistance,int(S().settings.previsShadowLights));
            for(const auto* r:region) {
                const auto terrainHash=HashHex(r->terrain.data(),r->terrain.size()*sizeof(float));
                const auto occHash=HashOccluderList(r->occluders,r->assets);
                const auto refHash=r->bake.empty() ? HashOccluderList(r->references,r->assets) : std::string();
                text+=std::format("{}:{}:{}:{}:{}:{};",r->cellKey,r->bakeKey,r->bake,terrainHash,occHash,refHash);
            }
            const auto signature=HashHex(text.data(),text.size());
            const auto before=signatures.value(a.cellKey,json::object());
            if(before.value("signature","")==signature) {
                bool all=true;
                std::error_code ec;
                for(const auto& name:before.value("tables",json::array())) all&=name.is_string() && fs::exists(PrevisDir()/name.get<std::string>(),ec);
                if(all) {
                    if(S().offerPrevis) for(const auto& name:before.value("tables",json::array())) S().offerPrevis(name.get<std::string>().c_str());
                    return;
                }
            }
            if(S().settings.previsMethod=="cells") { BakeCellsExterior(region,a,shadowLights,signature,before,signatures,begin); return; }
            const auto viewCells=ViewCells(a.navTriangles,kExteriorViewCell);
            if(viewCells.empty()) return;
            json assets=json::object(), instances=json::array(), terrain=json::array();
            std::map<std::string,uint32_t> runtimeRef;  // a part's {id, plugin} source reference -> this load order's form ID
            for(const auto* r:region) {
                for(const auto& ref:r->references) {
                    const auto file=r->assets.find(ref.model);
                    if(file==r->assets.end()) continue;
                    assets[ref.model]=file->second;
                    instances.push_back({{"ref",ref.ref},{"base_type","STAT"},{"model",ref.model},{"position",ref.position},{"rotation",ref.rotation},
                                         {"scale",ref.scale}});
                    runtimeRef.emplace(FormJson(ref.refKey).dump(),ref.ref);
                }
                for(const auto& ref:r->occluders) {
                    const auto file=r->assets.find(ref.model);
                    if(file==r->assets.end()) continue;
                    assets[ref.model]=file->second;
                    instances.push_back({{"ref",ref.ref},{"base_type","STAT"},{"model",ref.model},{"position",ref.position},{"rotation",ref.rotation},
                                         {"scale",ref.scale}});
                }
                if(r->terrain.size()==size_t(Exterior::kSide)*Exterior::kSide) {
                    json heights=json::array();
                    for(const float h:r->terrain) heights.push_back(h-8.f);
                    terrain.push_back({{"land",0},{"origin",{r->grid[0]*Exterior::kCell,r->grid[1]*Exterior::kCell}},{"step",Exterior::kStep},
                                       {"side",Exterior::kSide},{"heights",std::move(heights)}});
                }
            }
            // Targets: each region cell's chunks, consecutive in one grouping. A chunk with a source not among the region's
            // references is left out of the table, so it is never hidden.
            struct Target { const ExteriorCell* cell; size_t start=0, count=0; json objects=json::array(); };
            std::vector<Target> targets;
            json grouped=json::array();
            for(const auto* r:region) {
                Target t{r,grouped.size()};
                for(const auto& chunk:r->chunks) {
                    json sources=json::array();
                    bool known=true;
                    for(const auto& source:chunk.at("sources")) {
                        const auto found=runtimeRef.find(source.at("ref").dump());
                        if(found==runtimeRef.end()) { known=false; break; }
                        sources.push_back({{"ref",found->second},{"path",source.at("path")}});
                    }
                    if(!known) continue;
                    grouped.push_back({{"file",Utf8(fs::absolute(MeshRoot()/chunk.at("mesh").get<std::string>()))},
                                       {"origin",chunk.at("origin")},{"sources",std::move(sources)}});
                    t.objects.push_back(chunk.at("mesh"));
                }
                t.count=grouped.size()-t.start;
                if(t.count) targets.push_back(std::move(t));
            }
            if(targets.empty()) return;
            const size_t total=grouped.size();
            json lights=json::array();
            for(const auto& l:shadowLights) if(l[3]+128.0>0) lights.push_back({l[0],l[1],l[2],l[3]+128.0});  // + the attach-node pad
            json points=json::array({json::array({0.5,0.5,0.5})});
            for(const double x:{0.15,0.85}) for(const double y:{0.15,0.85}) for(const double z:{0.15,0.85}) points.push_back({x,y,z});
            // Each view cell's own camera points where the navmesh gives some; the fixed points otherwise.
            const auto own=CameraPoints(a.navTriangles,kExteriorViewCell);
            json cellsJson=json::array();
            size_t ownCells=0;
            for(const auto& c:viewCells) {
                const auto found=own.find(c);
                if(found==own.end()) { cellsJson.push_back({c[0],c[1],c[2]}); continue; }
                json points=json::array();
                for(const auto& q:found->second) points.push_back({q[0],q[1],q[2]});
                cellsJson.push_back({c[0],c[1],c[2],std::move(points)});
                ++ownCells;
            }
            json request={{"schema",1},{"threads",2},{"near",15.0},{"depth_epsilon",1e-4},{"assets",std::move(assets)},
                          {"instances",std::move(instances)},{"terrain",std::move(terrain)},
                          {"groupings",json::array({json{{"name","runtime-exterior"},{"chunks",std::move(grouped)}}})},
                          {"views",json::array()},{"frames",json::array()},
                          {"pvs",{{"view_cell_size",kExteriorViewCell},{"view_cells",std::move(cellsJson)},{"points",std::move(points)},
                                  {"face_size",PrevisFace()},{"margin",1024.0},{"rule_mask",36},{"shadow_lights",std::move(lights)}}}};
            if(!S().settings.previsGpu.empty()) { request["pvs"]["gpu"]=S().settings.previsGpu; request["pvs"]["gpu_duty"]=S().settings.previsGpuDuty; }
            const auto work=ScratchDir()/"work"/(a.cellKey+"-exterior-previs");
            std::error_code ec;
            fs::remove_all(work,ec); fs::create_directories(work);
            {
                std::ofstream out(work/"request.json",std::ios::binary|std::ios::trunc);
                out<<request; out.flush(); out.close();
                if(!out) throw std::runtime_error("cannot write exterior previs request.json");
            }
            std::string error;
            const int code=RunTool(S().settings.previsTool,fs::absolute(work/"request.json"),fs::absolute(work/"output.json"),fs::absolute(work/"report.txt"),
                                   IDLE_PRIORITY_CLASS,S().settings.previsTimeoutSeconds,error);
            if(code!=0) throw std::runtime_error(error.empty() ? "VisibilityEstimate failed" : error);
            const auto output=json::parse(ReadText(work/"output.json"));
            const auto& grouping=output.at("groupings").at(0);
            if(grouping.value("unmatched_sources",0)!=0 || grouping.value("duplicate_members",0)!=0 || grouping.value("count_mismatches",0)!=0 ||
               output.at("pvs").at("chunks").get<size_t>()!=total)
                throw std::runtime_error(std::format("grouping problems (unmatched {}, duplicates {}, count mismatches {})",
                    grouping.value("unmatched_sources",0),grouping.value("duplicate_members",0),grouping.value("count_mismatches",0)));
            const auto seconds=std::chrono::duration<double>(Clock::now()-begin).count();
            json names=json::array();
            fs::create_directories(PrevisDir());
            for(const auto& t:targets) {
                json split=json::array();
                for(const auto& v:output.at("pvs").at("view_cells"))
                    split.push_back({v.at(0),v.at(1),v.at(2),Exterior::SliceBits(v.at(3).get<std::string>(),t.start,t.count)});
                const auto name=std::format("{}-{}-from-{}.pvs.json",t.cell->cellKey,t.cell->bake,a.cellKey);
                json table={{"schema",1},{"kind","runtime_pvs_exterior"},{"cell",FormJson(t.cell->key)},{"cell_key",t.cell->cellKey},
                            {"bake",t.cell->bake},{"from_cell_key",a.cellKey},{"from_grid",{a.grid[0],a.grid[1]}},{"view_cell_size",kExteriorViewCell},
                            {"objects",t.objects},{"view_cells",std::move(split)},{"stats",output.at("pvs").at("stats")},{"seconds",seconds}};
                WriteAtomically(PrevisDir()/name,table.dump());
                names.push_back(name);
            }
            for(const auto& old:before.value("tables",json::array()))
                if(std::find(names.begin(),names.end(),old)==names.end()) fs::remove(PrevisDir()/old.get<std::string>(),ec);
            signatures[a.cellKey]={{"signature",signature},{"tables",names},{"region",region.size()},{"seconds",seconds}};
            WriteAtomically(WorkDir()/"exterior-previs.json",signatures.dump(1));
            fs::remove_all(work,ec);
            size_t offered=0;
            if(S().offerPrevis) for(const auto& name:names) offered+=S().offerPrevis(name.get<std::string>().c_str());
            logger::info("Runtime exterior previs: camera cell {},{} ({}): {} view cells ({} with navmesh camera points) against {} chunks of {} of {} region cells, {} terrain cells, in {:.1f} s; {} tables, {} handed to the precombine plugin",
                a.grid[0],a.grid[1],a.cellKey,viewCells.size(),ownCells,total,targets.size(),region.size(),output.at("terrain").at("cells").get<size_t>(),
                seconds,names.size(),offered);
        }
        // A camera cell is rendered once the cells within two of it have arrived (their chunks, references and terrain), or
        // with what is there once its eight neighbours have been there for kExteriorPartialWait (cells beyond the loaded
        // grid may never arrive), and again when that region is complete.
        void ExteriorPrevisWorker() {
            SetThreadPriority(GetCurrentThread(),THREAD_PRIORITY_IDLE);
            if(S().settings.anyCore) BakeSystem::AnyCoreThread();
            ExteriorGrid cells;
            json signatures=json::object();
            try {
                const auto path=WorkDir()/"exterior-previs.json";
                if(fs::exists(path)) signatures=json::parse(ReadText(path));
            } catch(...) { signatures=json::object(); }
            using Key=std::tuple<uint32_t,int32_t,int32_t>;
            std::set<Key> pending, complete;
            std::map<Key,Clock::time_point> neighboursSince;
            while(true) {
                std::vector<ExteriorCell> arrivals;
                {
                    std::unique_lock lock(S().exteriorMutex);
                    S().exteriorReady.wait_for(lock,std::chrono::seconds(10),[]{ return !S().exteriorArrivals.empty(); });
                    arrivals.swap(S().exteriorArrivals);
                }
                for(auto& cell:arrivals) {
                    // A cell rebaked since it last arrived (its old bake's tables are gone): every camera cell within two
                    // of it is rendered again, including complete ones.
                    const auto known=cells.find(Key{cell.world,cell.grid[0],cell.grid[1]});
                    const bool rebaked=known!=cells.end() && known->second.bake!=cell.bake;
                    for(int dy=-2;dy<=2;++dy) for(int dx=-2;dx<=2;++dx) {
                        const Key around{cell.world,cell.grid[0]+dx,cell.grid[1]+dy};
                        pending.insert(around);
                        if(rebaked) complete.erase(around);
                    }
                    cells.insert_or_assign(Key{cell.world,cell.grid[0],cell.grid[1]},std::move(cell));
                }
                const auto now=Clock::now();
                for(auto it=pending.begin();it!=pending.end();) {
                    const auto [world,x,y]=*it;
                    const auto own=cells.find(*it);
                    const auto present=[&](int reach) {
                        for(int dy=-reach;dy<=reach;++dy) for(int dx=-reach;dx<=reach;++dx) if(!cells.contains({world,x+dx,y+dy})) return false;
                        return true;
                    };
                    if(own==cells.end() || complete.contains(*it) || !present(1)) { ++it; continue; }
                    const bool full=present(2);
                    if(!full) {
                        const auto since=neighboursSince.try_emplace(*it,now).first->second;
                        if(now-since<kExteriorPartialWait) { ++it; continue; }
                    }
                    if(DiskLow()) { ++it; continue; }
                    // The cells method stands cameras on terrain too, so a camera cell without navmesh still gets view cells.
                    const bool standable=!own->second.navTriangles.empty() || (S().settings.previsMethod=="cells" && !own->second.terrain.empty());
                    try { if(standable) { std::lock_guard render(S().renderMutex); BakeExteriorPrevis(cells,own->second,signatures); } }
                    catch(const std::exception& e) { logger::error("Runtime exterior previs: camera cell {},{}: {}",x,y,e.what()); }
                    if(full) {
                        complete.insert(*it);
                        neighboursSince.erase(*it);
                        // Evict any cell in the 5x5 neighbourhood whose every surrounding 5x5 camera cell is complete.
                        for(int cy=-2;cy<=2;++cy) for(int cx=-2;cx<=2;++cx) {
                            const Key candidate{world,x+cx,y+cy};
                            if(!cells.contains(candidate)) continue;
                            bool unneeded=true;
                            for(int ny=-2;unneeded && ny<=2;++ny) for(int nx=-2;unneeded && nx<=2;++nx)
                                unneeded=complete.contains({world,x+cx+nx,y+cy+ny});
                            if(unneeded) cells.erase(candidate);
                        }
                    }
                    it=pending.erase(it);  // a partial bake comes back to pending when another region cell arrives
                }
            }
        }

        // The chunks of a complete earlier bake, read from its parts, or why they cannot all be used (empty: all there).
        // A part file must be there and of that bake, and every chunk mesh there at its recorded size: a cache cleaned
        // in part (meshes deleted, index kept) or cut short by a power loss after the index was marked complete otherwise
        // left the cell original in every later session (review E6). A file of the right size with wrong bytes is left
        // to the precombine plugin's hash check.
        std::string StoredChunks(const json& previous,json& chunks) {
            try {
                const auto bake=previous.at("bake").get<std::string>();
                for(const auto& entry:previous.value("parts",json::array())) {
                    const auto name=entry.get<std::string>();
                    const auto text=ReadText(PartsDir()/name);
                    if(text.empty()) return "part "+name+" is missing";
                    auto part=json::parse(text);
                    if(part.at("runtime_part").at("bake")!=bake) return "part "+name+" is of another bake";
                    for(auto& chunk:part.at("chunks")) {
                        const auto mesh=chunk.at("mesh").get<std::string>();
                        std::error_code ec;
                        const auto size=fs::file_size(MeshRoot()/mesh,ec);
                        if(ec) return "chunk mesh "+mesh+" is missing";
                        if(size!=chunk.at("mesh_bytes").get<uint64_t>()) return "chunk mesh "+mesh+" has another size";
                        chunks.push_back(std::move(chunk));
                    }
                }
                if(const auto listed=previous.value("chunks",chunks.size());listed!=chunks.size()) return std::format("its parts hold {} of its {} chunks",chunks.size(),listed);
                return {};
            } catch(const std::exception& e) { return e.what(); }
        }

        // The cache folder as the player named it (sCacheFolder, or the default), or the Data folder that holds the cache.
        fs::path CacheFolderShown() {
            std::error_code ec;
            return Config::CacheFolder().empty() ? fs::absolute("Data",ec) : Config::CacheFolder();
        }

        // Space freed above the floor before baking resumes, so one bake's writes do not stop and resume it in turn.
        constexpr uint64_t kResumeMarginBytes = 509ull<<20;
        // True while either the cache drive or scratch drive is under the floor. Asked at most every two seconds.
        bool DiskLow() {
            const uint32_t floorMB=S().settings.minFreeDiskMB;
            if(!floorMB) return false;
            std::lock_guard lock(S().diskMutex);
            const auto now=Clock::now();
            if(S().diskChecked!=Clock::time_point{} && now-S().diskChecked<std::chrono::seconds(2)) return S().diskLow;
            S().diskChecked=now;
            auto free=BakeSystem::FreeBytes(MeshRoot());
            if(const auto scratchFree=BakeSystem::FreeBytes(ScratchDir()))
                free=free ? std::min(*free,*scratchFree) : scratchFree;
            if(!free) return S().diskLow;
            const uint64_t limit=static_cast<uint64_t>(floorMB)<<20;
            if(!S().diskLow && *free<limit) {
                S().diskLow=true;
                logger::warn("Runtime bake: stopped baking new cells because the drive of the cache/scratch folder {} has only {} MB free "
                             "(bake_min_free_disk_mb={}). Cells baked earlier stay in use and nothing is deleted; baking resumes by "
                             "itself once more space is free.",Utf8(CacheFolderShown()),*free>>20,floorMB);
            } else if(S().diskLow && *free>=limit+kResumeMarginBytes) {
                S().diskLow=false;
                logger::info("Runtime bake: the drive of the cache folder {} has {} MB free again; baking resumes",
                             Utf8(CacheFolderShown()),*free>>20);
            }
            return S().diskLow;
        }

        struct Compressed { size_t files=0, compressed=0; uint64_t bytes=0, onDisk=0; };

        // waitForSpace (given while the cache drive is under its floor): a cell that needs a new bake leaves its earlier
        // bake untouched and sets it, so the worker keeps the cell for later; a cell whose bake is current is handled as usual.
        void Bake(Job& job,bool* waitForSpace=nullptr) {
            const auto& cfg=S().settings;
            const auto begin=Clock::now();
            const auto ms=[](auto a,auto b){ return std::chrono::duration_cast<std::chrono::milliseconds>(b-a).count(); };
            const auto cellKey=CellKey(job.cellKey);
            const auto manifestPath=fs::path(kManifestDir)/(cellKey+".json");
            const json previous=ReadIndex().value(cellKey,json::object());
            const bool exteriorPrevis=!job.interior && cfg.previs && cfg.previsExterior && !cfg.previsTool.empty();
            if(job.previsOnly) {
                if(exteriorPrevis) OfferExterior(job,cellKey,"","",json::array());
                return;
            }
            // A manifest the release package ships is never replaced or mixed with parts.
            if(S().shippedCells.contains(job.cell)) {
                logger::info("Runtime bake: cell {} has a shipped manifest; skipped",cellKey);
                if(exteriorPrevis) OfferExterior(job,cellKey,"","",json::array());
                return;
            }
            // Meshes through the resource system: loose files and archives in the user's load order.
            auto paceStart=Clock::now();
            double paceDebtUs=0.0;
            const auto pace=[&] { PaceWork(paceStart,paceDebtUs); };
            std::set<std::string> models;
            for(const auto& r:job.references) models.insert(r.model);
            size_t read=0;
            std::vector<std::pair<std::string,std::string>> hashes;
            for(const auto& model:models) {
                const bool fresh=!S().assetStore.contains(model);
                read+=fresh;
                if(const auto& asset=StoreMesh(model);asset.ok) hashes.emplace_back(model,asset.hash);
                if(fresh) pace();
            }
            const auto readDone=Clock::now();
            const std::string mode=legacyForms() ? "merged" : "parts";
            if(job.prebake) {
                // Never evict an intact cached bake during a door pre-bake (which has no live 3D light groups or rooms).
                std::error_code pec;
                if(previous.value("complete",false) && previous.value("mode","")==mode && (mode=="parts" || fs::exists(manifestPath,pec))) {
                    json stored=json::array();
                    if(StoredChunks(previous,stored).empty()) {
                        logger::info("Runtime bake: door destination {} ({}) already has an intact cache ({} meshes read ahead)",
                            cellKey,job.editorID,read);
                        return;
                    }
                }
                const auto rooms=ReadRooms(cellKey);
                if(rooms.empty()) {
                    logger::info("Runtime bake: door destination {} ({}) gathered before entry: {} references, {} meshes read ahead; room groups are unknown until the player enters",
                        cellKey,job.editorID,job.references.size(),read);
                    return;
                }
                // Groups observed in an earlier session; always re-apply live enable parent group.
                for(auto& r:job.references) {
                    const auto found=rooms.find(KeyText(r.refKey));
                    if(found!=rooms.end()) r.roomGroup=BareRoomGroup(found->second);
                    else r.roomGroup="unobserved:"+KeyText(r.refKey);
                    AddEnableParentGroup(r);
                }
            } else if(job.interior && !waitForSpace) {
                std::error_code ec; fs::create_directories(RoomsDir(),ec);
                WriteRooms(cellKey,job);
            }
            std::string keyParts,keyInput;
            const auto key=CacheKey(job,hashes,cfg,&keyParts,&keyInput);
            logger::info("Runtime bake: cell {} key {}: {}",cellKey,key.substr(0,8),keyParts);
            // "runtime_bake_key_dump" (testing, default off): each key's input in RuntimeBake/keys/<cell>-<key>.txt.
            if(Config::Flag("runtime_bake_key_dump",false) && !waitForSpace) {
                std::error_code ec; fs::create_directories(WorkDir()/"keys",ec);
                WriteAtomically(WorkDir()/"keys"/(cellKey+"-"+key.substr(0,8)+".txt"),keyInput);
            }
            // The same input faulted the in-process baker in an earlier session (review E8): it would fault again. A
            // changed reference, mesh or setting changes the key, and the cell is tried again.
            if(cfg.tool.empty() && previous.value("faulted","")==key) {
                logger::info("Runtime bake: cell {} ({}) faulted the baker in an earlier session with the same references and meshes; its unbaked part stays original",
                    cellKey,job.editorID);
                if(exteriorPrevis) OfferExterior(job,cellKey,"","",json::array());
                return;
            }
            std::error_code ec;
            if(previous.value("key","")==key && previous.value("complete",false) && previous.value("mode","")==mode && (mode=="parts" || fs::exists(manifestPath,ec))) {
                json stored=json::array();
                const auto damaged=StoredChunks(previous,stored);
                if(damaged.empty()) {
                    logger::info("Runtime bake: cell {} unchanged since its last bake",cellKey);
                    const auto previsName=previous.contains("previs") && previous.at("previs").is_string() ? previous.at("previs").get<std::string>() : std::string();
                    const bool previsFileOk=!previsName.empty() && fs::exists(PrevisDir()/previsName,ec);
                    const bool previsSigOk=previous.contains("previs_signature")
                        ? previous.value("previs_signature","")==InteriorPrevisSignature()
                        : previous.value("previs_method","render")==PrevisMethod();
                    const bool previsCurrent=previsFileOk && previsSigOk;
                    try {
                        if(mode=="parts" && cfg.previs && job.interior && !cfg.previsTool.empty() && !previsCurrent && !stored.empty())
                            OfferInteriorPrevis(job,cellKey,previous.at("bake").get<std::string>(),std::move(stored));
                    } catch(const std::exception& e) { logger::error("Runtime previs: cell {} has no table: {}",cellKey,e.what()); }
                    try {
                        if(mode=="parts" && cfg.previs && cfg.previsExterior && !job.interior && !cfg.previsTool.empty())
                            OfferExterior(job,cellKey,key,previous.at("bake").get<std::string>(),std::move(stored));
                    } catch(const std::exception& e) { logger::error("Runtime exterior previs: cell {} left out: {}",cellKey,e.what()); }
                    return;
                }
                logger::warn("Runtime bake: cell {} was baked before, but {}; baking it again",cellKey,damaged);
            }
            // Review E8: after a fault the heap may be inconsistent, so nothing more is baked in-process this session.
            if(cfg.tool.empty() && S().bakerFault.code) {
                static bool logged=false;  // worker thread only
                if(!std::exchange(logged,true))
                    logger::warn("Runtime bake: no more cells are baked this session after the baker's fault; cells baked earlier stay in use");
                return;
            }
            if(waitForSpace) {
                *waitForSpace=true;
                logger::info("Runtime bake: cell {} ({}) waits for free space on the cache drive",cellKey,job.editorID);
                return;
            }
            RemoveOutput(cellKey,previous);
            // A new name for every bake, so no path the precombine plugin may already have loaded is ever reused.
            const auto stamp=std::format("{}|{}|{}",key,cellKey,std::chrono::system_clock::now().time_since_epoch().count());
            const auto bake=HashHex(stamp.data(),stamp.size());
            json entry={{"key",key},{"bake",bake},{"baker",precombine::kOutputVersion},{"mode",mode},{"parts",json::array()},{"complete",false},
                       {"cell",KeyText(job.cellKey)},{"references",job.references.size()},{"skipped_without_3d",job.skippedWithout3D},
                       {"skipped_runtime_material",job.skippedRuntimeMaterial},{"light_budget",cfg.lightBudget},
                       {"prebake",job.prebake},{"tool",cfg.tool.empty() ? std::string("in-process") : Utf8(cfg.tool)}};
            WriteIndexEntry(cellKey,entry);
            const auto parts=PlanParts(job,cfg.firstPartReferences,cfg.partReferences);
            const auto work=ScratchDir()/"work"/cellKey;
            const auto producedName=std::format("{:08x}.json",job.cell);
            json mergedChunks=json::array(), previsChunks=json::array(), exteriorChunks=json::array();
            size_t chunks=0;
            long long firstPart=-1;
            std::map<std::string,size_t> shapeSkips;  // why the baker left shapes out, summed over the parts
            LightGroupStats lightGroups;
            Compressed compressed;
            for(size_t k=0;k<parts.size();++k) {
                const auto partBegin=Clock::now();
                fs::remove_all(work,ec); fs::create_directories(work);
                json references=json::array(), assets=json::object();
                for(const auto i:parts[k]) {
                    const auto& r=job.references[i];
                    const auto& asset=S().assetStore[r.model];
                    if(!asset.ok) continue;
                    json item={{"ref",FormJson(r.refKey)},{"base",FormJson(r.baseKey)},{"model",r.model},{"position",r.position},{"rotation",r.rotation},{"scale",r.scale}};
                    if(!r.roomGroup.empty()) item["room_group"]=r.roomGroup;
                    if(!r.lightGroups.empty()) item["light_groups"]=r.lightGroups;
                    if(!r.enableParent.plugin.empty()) item["enable_parent"]={{"ref",FormJson(r.enableParent)},{"opposite",r.enableOpposite}};
                    if(!r.alternateTextures.empty()) item["alternate_textures"]=json::parse(r.alternateTextures);
                    if(r.hiddenOnLocalMap) item["hidden_on_local_map"]=true;
                    if(!r.kind.empty()) item["kind"]=r.kind;  // copied into the manifest source: the plugin checks that kind of base
                    references.push_back(std::move(item));
                    assets[r.model]={{"file",Utf8(asset.file)},{"bytes",asset.bytes},{"hash",asset.hash}};
                }
                auto scene=SceneHeader(job,key);
                scene["references"]=std::move(references); scene["assets"]=std::move(assets);
                if(cfg.lightBudget>=0) { scene["light_budget"]=cfg.lightBudget; scene["lights"]=job.lights; }
                if(!job.lightSpheres.empty()) scene["group_lights"]=job.lightSpheres;
                std::string error, reportText;
                json bakerResult;
                paceStart=Clock::now();
                const int code=RunBaker(scene,work,fs::absolute(work/"out"),pace,bakerResult,reportText,error);
                if(code==0) {
                    AddShapeSkipsJson(bakerResult,shapeSkips);
                    AddLightGroupsJson(bakerResult,lightGroups);
                } else if(code>0) {
                    AddShapeSkipsText(reportText,shapeSkips);
                }
                const auto produced=work/"out/SKSE/Plugins/Precombines"/producedName;
                json manifest;
                if(code==0 && fs::exists(produced)) manifest=json::parse(ReadText(produced));
                else if(code==0 || (code>0 && reportText.find(kNoMerges)!=std::string::npos)) {
                    manifest=SceneHeader(job,key); manifest["chunks"]=json::array();  // no merges among this part's groups
                } else {
                    if(code<0 && cfg.tool.empty() && S().bakerFault.code && S().bakerFault.code!=EXCEPTION_IN_PAGE_ERROR) {
                        entry["faulted"]=key; entry["fault"]=std::format("{:08X}",S().bakerFault.code);
                        try { WriteIndexEntry(cellKey,entry); }
                        catch(const std::exception& e) { logger::error("Runtime bake: cell {}: the fault is not recorded: {}",cellKey,e.what()); }
                    }
                    throw std::runtime_error(std::format("part {} of {}: {}",k,parts.size(),error));
                }
                NameForms(manifest,job);
                size_t n=0;
                for(auto& chunk:manifest["chunks"]) {
                    const auto mesh=std::format("precombined/skyrim/rb/{}/{}_{}_{}.nif",cellKey,bake,k,n++);
                    const auto target=MeshRoot()/mesh;
                    fs::create_directories(target.parent_path());
                    const auto source=work/"out/meshes"/chunk.at("mesh").get<std::string>();
                    const auto bytes=ReadText(source);
                    if(bytes.empty()) throw std::runtime_error("the baker wrote no "+Utf8(source));
                    WriteBytes(target,bytes);
                    // Complete and not yet named in any manifest, so no reader has it open. A refusal leaves it uncompressed.
                    if(S().compressFiles) {
                        ++compressed.files; compressed.bytes+=bytes.size();
                        if(const auto disk=BakeSystem::StoreCompressed(target);disk && *disk<bytes.size()) { ++compressed.compressed; compressed.onDisk+=*disk; }
                        else compressed.onDisk+=bytes.size();
                    }
                    chunk["mesh"]=mesh;
                    if(mode=="merged") mergedChunks.push_back(chunk);
                    else if(cfg.previs && job.interior) previsChunks.push_back(chunk);
                    else if(cfg.previs && cfg.previsExterior && !job.interior) exteriorChunks.push_back(chunk);
                    pace();
                }
                chunks+=n;
                manifest["runtime_part"]={{"cell_key",cellKey},{"bake",bake},{"key",key},{"index",k},{"parts",parts.size()},{"baker",precombine::kOutputVersion}};
                const auto name=std::format("{}-{}-{}.json",cellKey,bake,k);
                WriteAtomically(PartsDir()/name,manifest.dump(1));
                entry["parts"].push_back(name);
                WriteIndexEntry(cellKey,entry);
                const bool accepted=S().offerPart && S().offerPart(name.c_str());
                if(firstPart<0) firstPart=ms(begin,Clock::now());
                logger::info("Runtime bake: cell {} part {}/{}: {} references, {} chunks in {} ms{}",cellKey,k+1,parts.size(),parts[k].size(),n,
                    ms(partBegin,Clock::now()),accepted ? ", handed to the precombine plugin" : "");
            }
            if(mode=="merged" && chunks) {
                // Without the hand-off: one manifest for the next data load, as a release SkyrimPrecombines.dll reads it.
                auto merged=SceneHeader(job,key);
                NameForms(merged,job);
                merged["chunks"]=std::move(mergedChunks);
                WriteAtomically(manifestPath,merged.dump(1));
                entry["merged"]=true;
            }
            entry["complete"]=true; entry["chunks"]=chunks;
            WriteIndexEntry(cellKey,entry);
            fs::remove_all(work,ec);
            if(!previsChunks.empty() && !cfg.previsTool.empty()) OfferInteriorPrevis(job,cellKey,bake,std::move(previsChunks));
            if(mode=="parts" && cfg.previs && cfg.previsExterior && !job.interior && !cfg.previsTool.empty())
                OfferExterior(job,cellKey,key,bake,std::move(exteriorChunks));
            logger::info("Runtime bake: cell {} ({}) baked {} chunks from {} references in {} parts: first part after {} ms, all after {} ms (meshes {} ms, {} read; {} references left original for runtime material); {}",
                cellKey,job.editorID,chunks,job.references.size(),parts.size(),firstPart,ms(begin,Clock::now()),ms(begin,readDone),read,job.skippedRuntimeMaterial,
                mode=="parts" ? "parts activate during play" : "used from the next data load");
            if(compressed.files)
                logger::info("Runtime bake: cell {} chunk meshes stored compressed: {} of {} files, {:.1f} MB on disk for {:.1f} MB",cellKey,
                    compressed.compressed,compressed.files,compressed.onDisk/1048576.0,compressed.bytes/1048576.0);
            // Shapes of eligible references the baker could not merge (another shader type, vertex layout or NIF block, or
            // no partner in its chunk): the reason a cell with many references bakes few chunks.
            if(!shapeSkips.empty()) {
                std::string reasons;
                for(const auto& [why,count]:shapeSkips) reasons+=std::format("{}{} {}",reasons.empty() ? "" : ", ",why,count);
                logger::info("Runtime bake: cell {} ({}) shapes the baker left out: {}",cellKey,job.editorID,reasons);
            }
            if(lightGroups.bins) {
                std::vector<std::pair<size_t,std::string>> top;
                for(const auto& [light,count]:lightGroups.lights) top.emplace_back(count,light);
                std::sort(top.rbegin(),top.rend());
                std::string most;
                for(size_t k=0;k<top.size() && k<8;++k) most+=std::format("{}{} {}",most.empty() ? "" : ", ",top[k].second.empty() ? "(ungrouped)" : top[k].second,top[k].first);
                logger::info("Runtime bake: cell {} ({}) light groups: {} bins, {} after merging, {} merges refused; most by {}",cellKey,job.editorID,
                    lightGroups.bins,lightGroups.merged,lightGroups.refused,most.empty() ? "none" : most);
            }
        }

        void Worker() {
            const auto& cfg=S().settings;
            // Priority 6 (THREAD_PRIORITY_LOWEST) at full duty, or THREAD_PRIORITY_IDLE when throttled (PaceWork updates it live).
            if(cfg.tool.empty()) SyncWorkerPriority(EffectiveDuty()<0.999f);
            if(cfg.anyCore) {
                if(BakeSystem::AnyCoreThread()) logger::info("Runtime bake: bake threads keep their low priority and may run on any idle core");
                else logger::info("Runtime bake: this Windows has no power-throttling control; bake threads are scheduled as Windows chooses");
            }
            // The cache drive, named once when it is a poor place for the cache. Here rather than at data load: a network
            // drive can take a while to answer.
            const auto cacheFolder=CacheFolderShown();
            const auto drive=BakeSystem::QueryDrive(MeshRoot());
            if(const auto warning=BakeSystem::DriveWarning(drive,cacheFolder);!warning.empty()) logger::warn("Runtime bake: {}",warning);
            if(cfg.compress) {
                S().compressFiles=!drive.network && BakeSystem::IsNtfs(drive);
                if(S().compressFiles) logger::info("Runtime bake: new chunk meshes are stored compressed (cache_compress)");
                else logger::info("Runtime bake: cache_compress is on, but the cache folder {} is not on a local NTFS drive; files are stored uncompressed",
                                  Utf8(cacheFolder));
            }
            try { FindShippedCells(); }
            catch(const std::exception& e) { logger::error("Runtime bake: cannot list shipped manifests: {}",e.what()); }
            try { RemoveOrphanMeshes(); }
            catch(const std::exception& e) { logger::error("Runtime bake: cannot remove meshes of replaced bakes: {}",e.what()); }
            try { RemoveOldDataCache(); }
            catch(const std::exception& e) { logger::error("Runtime bake: cannot remove the cache of older versions: {}",e.what()); }
            while(true) {
                // Cells that waited for space go back to the queue once the drive has it again.
                if(!S().waitingForSpace.empty() && !DiskLow()) {
                    std::lock_guard lock(S().queueMutex);
                    for(auto& waiting:S().waitingForSpace) S().queue.push_back(std::move(waiting));
                    S().waitingForSpace.clear();
                }
                Job job;
                {
                    std::unique_lock lock(S().queueMutex);
                    const auto ready=[]{ return !S().queue.empty(); };
                    if(S().waitingForSpace.empty()) S().queueReady.wait(lock,ready);
                    else if(!S().queueReady.wait_for(lock,std::chrono::seconds(15),ready)) continue;  // look at the drive again
                    // The cell the player is in (distance 0) and the nearest exterior cells first; door destinations last.
                    const auto next=std::min_element(S().queue.begin(),S().queue.end(),[](const Job& a,const Job& b) {
                        return std::tie(a.prebake,a.distance)<std::tie(b.prebake,b.distance);
                    });
                    job=std::move(*next); S().queue.erase(next);
                }
                const bool low=DiskLow();
                bool waitForSpace=false;
                try { Bake(job,low ? &waitForSpace : nullptr); }
                catch(const std::exception& e) { logger::error("Runtime bake: cell {:08x}: {}",job.cell,e.what()); }
                catch(...) { logger::error("Runtime bake: cell {:08x}: unknown error",job.cell); }
                if(waitForSpace) S().waitingForSpace.push_back(std::move(job));
            }
        }
    }

    std::string NormalizeModel(std::string model) {
        std::replace(model.begin(),model.end(),'\\','/');
        model=Lower(std::move(model));
        if(model.starts_with("meshes/")) model.erase(0,7);
        return model;
    }

    std::string HashHex(const void* data,size_t size,uint64_t seed) {
        uint64_t h=seed;
        const auto* bytes=static_cast<const unsigned char*>(data);
        for(size_t i=0;i<size;++i) h=(h^bytes[i])*1099511628211ull;
        return std::format("{:016x}",h);
    }

    std::string CellKey(const FormKey& cell) {
        if(IsSkyrimEsm(cell)) return std::format("{:08x}",cell.local);
        const auto text=KeyText(cell);
        return HashHex(text.data(),text.size());
    }

    std::string CacheKey(const Job& job,const std::vector<std::pair<std::string,std::string>>& meshHashes,const Settings& s,
                         std::string* parts,std::string* input) {
        std::vector<std::string> rows,placed,groups;
        for(const auto& r:job.references) {
            rows.push_back(std::format("{}|{}|{}|{:.2f},{:.2f},{:.2f}|{:.5f},{:.5f},{:.5f}|{:.4f}|{}",KeyText(r.refKey),KeyText(r.baseKey),r.model,
                r.position[0],r.position[1],r.position[2],r.rotation[0],r.rotation[1],r.rotation[2],r.scale,r.roomGroup));
            // A base's texture swaps change what its chunk shows: a key row of their own (none: the row as before).
            if(!r.alternateTextures.empty()) rows.back()+="|tx="+r.alternateTextures;
            // Local-map hiding and a non-static kind change the chunks too (absent: the row as before).
            if(r.hiddenOnLocalMap) rows.back()+="|lm";
            if(!r.kind.empty()) rows.back()+="|k="+r.kind;
            if(parts) placed.push_back(rows.back());
            std::string lit;
            for(const auto& [shape,lights]:r.lightGroups) {
                lit+=std::format("|{}=",shape);
                for(const auto& light:lights) lit+=light+',';
            }
            rows.back()+=lit;
            if(parts && !lit.empty()) groups.push_back(KeyText(r.refKey)+lit);
        }
        std::sort(rows.begin(),rows.end());
        if(parts) {
            const auto digest=[](std::vector<std::string> lines) {
                std::sort(lines.begin(),lines.end());
                std::string text;
                for(const auto& line:lines) text+=line+'\n';
                return HashHex(text.data(),text.size()).substr(0,8);
            };
            std::vector<std::string> models,spheres,lights;
            for(const auto& [model,mesh]:meshHashes) models.push_back(model+'='+mesh);
            for(const auto& [name,l]:job.lightSpheres)
                spheres.push_back(name.starts_with('@') ? name : std::format("{}={:.1f},{:.1f},{:.1f},{:.1f}",name,l[0],l[1],l[2],l[3]));
            for(const auto& l:job.keyLights) lights.push_back(std::format("{:.1f},{:.1f},{:.1f},{:.1f}",l[0],l[1],l[2],l[3]));
            *parts=std::format("references {} ({}), light groups {} ({} references), models {}, group lights {} ({}), lights {} ({})",
                digest(placed),placed.size(),digest(groups),groups.size(),digest(models),digest(spheres),spheres.size(),digest(lights),lights.size());
        }
        // The in-process baker is PrecombineMesh.exe's code (precombine::Bake), so both have one name; "b" is its output
        // version, so a baker fix bakes every cached cell again (review E7; "v3": that and the light rows below).
        std::string text=std::format("v3|b{}|{}|{}|{}|{}|",precombine::kOutputVersion,KeyText(job.cellKey),s.chunkSize,s.lightBudget,
                                     s.tool.empty() ? std::string("PrecombineMesh.exe") : Utf8(s.tool.filename()));
        // More mergeable shader types merge other shapes: a key of its own, and the default keeps every existing key.
        if(s.shaderTypes!=std::vector<uint32_t>{0}) {
            text+="S";
            for(const auto t:s.shaderTypes) text+=std::format("{},",t);
            text+='\n';
        }
        // Chunk triangles reordered for the vertex cache ("runtime_bake_vertex_cache", lab only): other bytes, a key of its own.
        if(s.vertexCache) text+="V1\n";
        // Additive effect shapes merged ("runtime_bake_effect_shaders"): other chunks, a key of its own.
        if(s.effectShaders) text+="E1\n";
        for(const auto& row:rows) text+=row+'\n';
        for(const auto& [model,hash]:meshHashes) text+=model+'='+hash+'\n';
        // A light without a record ("@x,y,z") is keyed by its position only: its live radius flickers.
        for(const auto& [name,l]:job.lightSpheres)
            text+=name.starts_with('@') ? std::format("G{}\n",name) : std::format("G{}={:.1f},{:.1f},{:.1f},{:.1f}\n",name,l[0],l[1],l[2],l[3]);
        // Lights reach the baker only with a budget (Light Limit Fix sets none), and count there in any order (review B4).
        if(s.lightBudget>=0) {
            auto lights=job.keyLights;
            std::sort(lights.begin(),lights.end());
            for(const auto& l:lights) text+=std::format("L{:.1f},{:.1f},{:.1f},{:.1f}\n",l[0],l[1],l[2],l[3]);
        }
        if(input) *input=text;
        return HashHex(text.data(),text.size());
    }

    std::vector<std::vector<size_t>> PlanParts(const Job& job,size_t first,size_t later) {
        std::vector<std::vector<size_t>> parts;
        if(job.references.empty()) return parts;
        if(!job.interior || !later) {
            parts.emplace_back(job.references.size());
            for(size_t i=0;i<job.references.size();++i) parts.back()[i]=i;
            return parts;
        }
        std::map<std::string,std::vector<size_t>> groups;
        for(size_t i=0;i<job.references.size();++i) groups[job.references[i].roomGroup].push_back(i);
        const auto distance=[&](const std::vector<size_t>& members) {
            double nearest=INFINITY;
            for(const auto i:members) {
                const auto& p=job.references[i].position;
                nearest=std::min(nearest,std::hypot(double(p[0])-job.origin[0],double(p[1])-job.origin[1],double(p[2])-job.origin[2]));
            }
            return nearest;
        };
        std::vector<std::pair<double,const std::string*>> order;
        for(const auto& [name,members]:groups) order.emplace_back(distance(members),&name);
        std::sort(order.begin(),order.end(),[](const auto& a,const auto& b) { return std::tie(a.first,*a.second)<std::tie(b.first,*b.second); });
        std::vector<size_t> current;
        size_t target=std::max<size_t>(first,1);
        for(const auto& [d,name]:order) {
            const auto& members=groups.at(*name);
            current.insert(current.end(),members.begin(),members.end());
            if(current.size()>=target) { std::sort(current.begin(),current.end()); parts.push_back(std::move(current)); current.clear(); target=later; }
        }
        if(!current.empty()) { std::sort(current.begin(),current.end()); parts.push_back(std::move(current)); }
        return parts;
    }

    std::string ActiveLightLimitFix() { return LightLimitFix(); }

    void Configure(const Settings& s) {
        S().settings=s;
        S().cpuDuty.store(std::clamp(s.cpuDuty,0.05f,1.0f),std::memory_order_relaxed);
        S().menuBoost.store(s.menuBoost,std::memory_order_relaxed);
    }

    void SetCpuDuty(float duty) {
        if(!std::isfinite(duty)) return;
        const float clamped=std::clamp(duty,0.05f,1.0f);
        const float prev=S().cpuDuty.exchange(clamped,std::memory_order_relaxed);
        if(std::abs(prev-clamped)>1e-4f)
            logger::info("Runtime bake CPU duty: {:.0f}%{}",clamped*100.f,
                clamped<0.999f && S().menuBoost.load(std::memory_order_relaxed) ? " (100% while paused in menus)" : "");
    }

    float CpuDuty() { return S().cpuDuty.load(std::memory_order_relaxed); }

    void SetMenuPaused(bool paused) { S().menuPaused.store(paused,std::memory_order_relaxed); }

    void PaceWork(Clock::time_point& stepStart,double& sleepDebtUs) {
        const float duty=EffectiveDuty();
        SyncWorkerPriority(duty<0.999f);
        const auto now=Clock::now();
        if(duty>=0.999f) {
            sleepDebtUs=0.0;
            stepStart=now;
            return;
        }
        const double workUs=static_cast<double>(std::chrono::duration_cast<std::chrono::microseconds>(now-stepStart).count());
        if(workUs>0.0) {
            sleepDebtUs+=workUs*(1.0-double(duty))/double(duty);
            if(sleepDebtUs>200000.0) sleepDebtUs=200000.0;
        }
        // Sleep in short slices once >= 4 ms of debt accumulates so opening a menu or raising the slider wakes promptly.
        while(sleepDebtUs>=4000.0 && EffectiveDuty()<0.999f) {
            const auto sliceUs=static_cast<long long>(std::min(sleepDebtUs,25000.0));
            const auto before=Clock::now();
            std::this_thread::sleep_for(std::chrono::microseconds(sliceUs));
            const double sleptUs=static_cast<double>(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-before).count());
            sleepDebtUs=std::max(0.0,sleepDebtUs-std::max(sleptUs,double(sliceUs)));
        }
        if(EffectiveDuty()>=0.999f) sleepDebtUs=0.0;
        stepStart=Clock::now();
    }

    void OnLoad() {
        {
            std::lock_guard lock(S().queueMutex);
            S().queuedOrDone.clear();
            S().prebaked.clear();
        }
        {
            std::lock_guard lock(S().pollMutex);
            S().waitingFor3D.clear();
            S().settling.clear();
            S().settlingModels.clear();
            S().destinationSizes.clear();
        }
    }

    void Start() {
        auto& cfg=S().settings;
        if(!cfg.enabled || S().started.exchange(true)) return;
#ifndef PRECOMBINES_BAKE_PLUGIN
        // An older install's separate SkyrimPrecombinesBake.dll bakes on its own: two bakers would bake every cell twice.
        if(GetModuleHandleW(L"SkyrimPrecombinesBake.dll")) {
            logger::warn("Runtime bake: SkyrimPrecombinesBake.dll from an older version is loaded and bakes instead; remove it and "
                         "Precombines/PrecombineMesh.exe, which this version no longer needs");
            return;
        }
#endif
        std::error_code ec;
        if(!cfg.tool.empty()) {
            const auto tool=fs::absolute(cfg.tool,ec);
            if(ec || !fs::exists(tool,ec)) { logger::error("Runtime bake disabled: {} is missing",Utf8(ec ? cfg.tool : tool)); return; }
            cfg.tool=tool;
        }
        fs::remove_all(AssetDir(),ec); fs::remove_all(ScratchDir()/"work",ec);
        // The scratch folders earlier versions kept in the cache (under Data, in MO2's overwrite, by default).
        if(ScratchDir()!=WorkDir()) { fs::remove_all(WorkDir()/"assets",ec); fs::remove_all(WorkDir()/"work",ec); }
        for(const auto& dir:{PartsDir(),RoomsDir(),AssetDir()})
            if(fs::create_directories(dir,ec);ec) {
                logger::error("Runtime bake disabled: cannot create {} ({}); set sCacheFolder in SkyrimPrecombines.ini to a folder the game can write in",
                    Utf8(dir),ec.message());
                return;
            }
        // kDataLoaded: every SKSE plugin is loaded, so the precombine plugin's export is resolvable now.
        if(const auto module=GetModuleHandleW(L"SkyrimPrecombines.dll")) {
            S().offerPart=reinterpret_cast<OfferPart>(GetProcAddress(module,"SkyrimPrecombines_RuntimeBakePart"));
            S().offerPrevis=reinterpret_cast<OfferPart>(GetProcAddress(module,"SkyrimPrecombines_RuntimeBakePrevis"));
        }
        if(cfg.previs) {
            if(cfg.previsTool.empty()) cfg.previsTool=fs::path(kManifestDir)/"VisibilityEstimate.exe";
            if(const auto tool=fs::absolute(cfg.previsTool,ec);!ec) cfg.previsTool=tool;
            if(ec || !fs::exists(cfg.previsTool,ec) || !S().offerPrevis) {
                logger::error("Runtime previs disabled: {}",!S().offerPrevis ? "SkyrimPrecombines.dll has no previs hand-off" : Utf8(cfg.previsTool)+" is missing");
                cfg.previsTool.clear();
            }
        }
        std::string lightLimitFix=cfg.detectLightLimitFix ? LightLimitFix() : std::string();
        S().shadowLightsOnly=!lightLimitFix.empty();
        if(cfg.detectLightLimitFix && cfg.lightBudget>=0 && S().shadowLightsOnly) cfg.lightBudget=-1;
        else lightLimitFix.clear();  // named in the log only when it removed the budget
        logger::info("Runtime bake: shapes merge only with shapes the engine lights alike ({})",
                     S().shadowLightsOnly ? "the same shadow lights; the Light Limit Fix shades the others" : "the same static lights");
        std::thread(Worker).detach();
        if(cfg.previs && !cfg.previsTool.empty()) std::thread(InteriorPrevisWorker).detach();
        if(cfg.previs && cfg.previsExterior && !cfg.previsTool.empty()) std::thread(ExteriorPrevisWorker).detach();
        // Poll attached cells every two seconds on the main-thread safe point (or an SKSE task in the standalone bake
        // plugin), coalesced so polls never pile up during stalls or loading screens.
        std::thread([] {
            while(true) {
                std::this_thread::sleep_for(std::chrono::seconds(2));
                if(S().pollQueued.exchange(true)) continue;
                auto run=[] {
                    struct Clear { ~Clear() { S().pollQueued.store(false); } } clear;
                    static std::atomic_bool logged{false};
                    try { Poll(); }
                    catch(const std::exception& e) { if(!logged.exchange(true)) logger::error("Runtime bake: a poll failed: {}",e.what()); }
                    catch(...) { if(!logged.exchange(true)) logger::error("Runtime bake: a poll failed: unknown error"); }
                };
#ifndef PRECOMBINES_BAKE_PLUGIN
                Precombines::ScheduleAtSafePoint(std::move(run));
#else
                if(auto* tasks=SKSE::GetTaskInterface()) tasks->AddTask(std::move(run));
                else S().pollQueued.store(false);
#endif
            }
        }).detach();
        std::string shaderTypes;
        for(const auto t:cfg.shaderTypes) shaderTypes+=std::format("{}{}",shaderTypes.empty() ? "" : ",",t);
        logger::info("Runtime bake enabled: {} (chunk size {}, light budget {}{}, parts of {}/{} references, door pre-bake {}, shader types {}, "
                     "CPU duty {:.0f}%{}, any core {}, free-space floor {} MB, compression {}); {}",
            cfg.tool.empty() ? std::string("in-process baker") : Utf8(cfg.tool),cfg.chunkSize,cfg.lightBudget,lightLimitFix.empty() ? "" : " because "+lightLimitFix+" is active",
            cfg.firstPartReferences,cfg.partReferences,cfg.prebakeDoors,shaderTypes,cfg.cpuDuty*100.f,
            cfg.cpuDuty<0.999f && cfg.menuBoost ? " / 100% in menus" : "",cfg.anyCore,cfg.minFreeDiskMB,cfg.compress,
            S().offerPart ? "parts are handed to SkyrimPrecombines.dll during play" : "SkyrimPrecombines.dll has no hand-off; baked Skyrim.esm cells are used from the next data load");
    }
}
