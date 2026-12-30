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

// Precombine geometry baker core (library, GPL-3.0-or-later with nifly): linked into both the SkyrimPrecombines
// SKSE plugin (for in-process runtime baking) and the standalone PrecombineMesh executable and its tests.
#include "PrecombineMeshCore.h"
#include <NifFile.hpp>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

using namespace nifly;
using json = nlohmann::json;
namespace fs = std::filesystem;

static void require(bool ok, const std::string& why) { if (!ok) throw std::runtime_error(why); }
static Vector3 vec(const json& a) { return {a.at(0), a.at(1), a.at(2)}; }
static json vec(const Vector3& a) { return {a.x, a.y, a.z}; }
static std::string hex(uint64_t v, int width = 16) {
    std::ostringstream out; out << std::hex << std::setw(width) << std::setfill('0') << v; return out.str();
}
// Scene paths are UTF-8 both ways. path::string() is the ANSI code page: its bytes fail JSON's UTF-8 check, and it
// throws for characters that page lacks, so one non-ASCII folder name failed every runtime bake (review B3).
static std::string utf8(const fs::path& path) { const auto text = path.u8string(); return std::string(text.begin(), text.end()); }
static fs::path pathOf(const std::string& text) { return fs::path(std::u8string(text.begin(), text.end())); }
static constexpr uint64_t kFnvBasis = 14695981039346656037ull;
static uint64_t fnv(uint64_t h, const char* data, size_t size) {
    for (size_t i = 0; i < size; ++i) h = (h ^ static_cast<unsigned char>(data[i])) * 1099511628211ull;
    return h;
}
static std::string hashFile(const fs::path& file) {
    std::ifstream in(file, std::ios::binary); require(bool(in), "Cannot read " + utf8(file));
    uint64_t h = kFnvBasis;
    char buf[65536];
    while (in) { in.read(buf, sizeof buf); h = fnv(h, buf, size_t(in.gcount())); }
    require(in.eof(), "Read failed: " + utf8(file)); return hex(h);
}
// The same hash of bytes held in memory (a chunk is hashed before it is written).
static std::string hashBytes(const std::string& data) { return hex(fnv(kFnvBasis, data.data(), data.size())); }

static MatTransform referenceTransform(const json& ref) {
    const auto a = vec(ref.at("rotation"));
    const float sx = std::sin(a.x), sy = std::sin(a.y), sz = std::sin(a.z);
    const float cx = std::cos(a.x), cy = std::cos(a.y), cz = std::cos(a.z);
    // Same convention as CommonLibSSE NiMatrix3::SetEulerAnglesXYZ.
    MatTransform t;
    t.rotation = Matrix3(cy*cz, cy*sz, -sy,
        sx*sy*cz-cx*sz, sx*sy*sz+cx*cz, sx*cy,
        cx*sy*cz+sx*sz, cx*sy*sz-sx*cz, cx*cy);
    t.translation = vec(ref.at("position")); t.scale = ref.at("scale");
    return t;
}
static json transformJson(const MatTransform& t) {
    return {{"position", vec(t.translation)}, {"scale", t.scale},
        {"matrix", {vec(t.rotation[0]), vec(t.rotation[1]), vec(t.rotation[2])}}};
}
static bool sane(const MatTransform& t) {
    if (!std::isfinite(t.scale) || t.scale <= 0) return false;
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(t.translation[i])) return false;
        for (int j = 0; j < 3; ++j) {
            if (!std::isfinite(t.rotation[i][j])) return false;
            float dot = 0;
            for (int k = 0; k < 3; ++k) dot += t.rotation[i][k] * t.rotation[j][k];
            if (std::abs(dot - (i == j ? 1.f : 0.f)) > 0.001f) return false;
        }
    }
    return std::abs(t.rotation.Determinant() - 1.f) < 0.001f;
}
static std::string bytes(NiObject& block, NiHeader& header) {
    std::ostringstream out(std::ios::binary);
    NiOStream stream(&out, &header); block.Put(stream); return out.str();
}
// nifly stores each component as uint8(round((x+1)/2*255)) without clamping.
// Vanilla vectors decode up to ~1% long, so a rotated component can exceed
// 1+1/255 and wrap 255->0, flipping the vector. Store unit, in-range vectors.
static Vector3 unitVector(Vector3 v) {
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) return {0.f, 0.f, 1.f};
    v.Normalize();
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) return {0.f, 0.f, 1.f};
    v.x = std::clamp(v.x, -1.f, 1.f); v.y = std::clamp(v.y, -1.f, 1.f); v.z = std::clamp(v.z, -1.f, 1.f);
    return v;
}

static std::unordered_map<const NiAVObject*, NiNode*> buildParentMap(NifFile& nif) {
    std::unordered_map<const NiAVObject*, NiNode*> parentOf;
    auto& header = nif.GetHeader();
    const uint32_t blocks = header.GetNumBlocks();
    for (uint32_t id = 0; id < blocks; ++id) {
        auto* node = header.GetBlock<NiNode>(id);
        if (!node) continue;
        for (auto& ref : node->childRefs) {
            if (auto* child = header.GetBlock<NiAVObject>(ref)) parentOf.emplace(child, node);
        }
    }
    return parentOf;
}

// Fallout 4 Creation Kit default small-object radius (RVA 0x3BD5A90 = 100.0). An exterior source
// fades as a small object when its whole model's bound radius x reference scale is below it.
constexpr double kSmallObjectRadius = 100.0;

// Smallest sphere holding both spheres (NiBound::Merge).
static BoundingSphere mergeBounds(const BoundingSphere& a, const BoundingSphere& b) {
    const Vector3 d = b.center - a.center;
    const float distance = d.length();
    if (distance + b.radius <= a.radius) return a;
    if (distance + a.radius <= b.radius) return b;
    const float radius = (distance + a.radius + b.radius) * 0.5f;
    return {a.center + d * ((radius - a.radius) / distance), radius};
}
// Bound of the whole model in root space: every shape reachable from the root (including
// shapes that cannot merge), merged in block order. All shapes of one reference share it.
static float modelBoundRadius(NifFile& nif, const std::unordered_map<const NiAVObject*, NiNode*>& parentOf) {
    std::optional<BoundingSphere> total;
    for (auto* shape : nif.GetShapes()) {
        MatTransform toRoot = shape->transform;
        NiAVObject* child = shape;
        std::set<NiAVObject*> visited;
        while (child && child != nif.GetRootNode() && visited.insert(child).second) {
            const auto it = parentOf.find(child);
            auto* parent = it != parentOf.end() ? it->second : nullptr;
            if (parent) toRoot = parent->transform.ComposeTransforms(toRoot);
            child = parent;
        }
        if (!child || child != nif.GetRootNode()) continue;
        const auto bounds = shape->GetBounds();
        if (!std::isfinite(bounds.radius) || bounds.radius < 0.f || !std::isfinite(bounds.center.x) || !std::isfinite(bounds.center.y) || !std::isfinite(bounds.center.z)) continue;
        const BoundingSphere sphere(toRoot.ApplyTransform(bounds.center), bounds.radius * std::abs(toRoot.scale));
        total = total ? mergeBounds(*total, sphere) : sphere;
    }
    return total ? total->radius : 0.f;
}
static std::string lower(std::string text) {
    for (auto& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return text;
}
// Plugin names end up in chunk and manifest file names: plain names with a plugin extension only.
static bool pluginName(const std::string& name) {
    if (name.size() < 5 || name.size() > 255) return false;
    const auto ext = lower(name.substr(name.size() - 4));
    if (ext != ".esm" && ext != ".esp" && ext != ".esl") return false;
    if (!std::isalnum(static_cast<unsigned char>(name.front()))) return false;
    for (const char c : name)
        if (!std::isalnum(static_cast<unsigned char>(c)) && (c == '\0' || !std::strchr(" _'()+,&!.-", c))) return false;
    return true;
}
// A form in a scene or manifest: a number (a Skyrim.esm form ID, as in old manifests) or a plugin-relative
// {"plugin": file, "id": local form ID}, also accepted as ["file", local form ID] (the runtime's resolveForm).
struct FormRef { std::string plugin; uint32_t id = 0; bool relative = false; };
static FormRef formRef(const json& value) {
    if (value.is_number_integer()) {
        const auto id = value.get<int64_t>();
        require(id > 0 && id < 0x1000000, "Invalid form reference");
        return {"Skyrim.esm", static_cast<uint32_t>(id), false};
    }
    FormRef form{{}, 0, true};
    int64_t id = 0;
    if (value.is_object() && value.size() == 2 && value.contains("plugin") && value.contains("id")
            && value.at("plugin").is_string() && value.at("id").is_number_integer()) {
        form.plugin = value.at("plugin").get<std::string>(); id = value.at("id").get<int64_t>();
    } else if (value.is_array() && value.size() == 2 && value[0].is_string() && value[1].is_number_integer()) {
        form.plugin = value[0].get<std::string>(); id = value[1].get<int64_t>();
    } else throw std::runtime_error("Invalid form reference");
    require(pluginName(form.plugin) && id > 0 && id < 0x1000000, "Invalid form reference");
    form.id = static_cast<uint32_t>(id);
    return form;
}
static std::string formKey(const json& value) {
    const auto form = formRef(value);
    return lower(form.plugin) + ':' + hex(form.id, 6);
}
// Manifest and chunk file stem. A numeric cell keeps the original 8-digit form ID name (unchanged for every
// existing scene); a plugin-relative cell of Skyrim.esm uses the same name, and a cell of another plugin is
// "<plugin in lower case>_<6-digit local form ID>" (tools/generate.py cell_stem, tools/verify_output.py).
static std::string cellStem(const json& cell) {
    if (cell.is_number_integer()) return hex(cell.get<uint32_t>(), 8);
    const auto form = formRef(cell);
    return lower(form.plugin) == "skyrim.esm" ? hex(form.id, 8) : lower(form.plugin) + '_' + hex(form.id, 6);
}
// Interior scenes are schema 1 as before; exterior scenes are schema 2 with worldspace and grid. A numeric cell
// is a Skyrim.esm form ("plugin": "Skyrim.esm"); a plugin-relative cell names its own plugin.
static bool exteriorScene(const json& scene) {
    const auto& schema = scene.at("schema");
    const auto& cell = scene.at("cell");
    const bool source = cell.is_number_integer() ? scene.at("plugin") == "Skyrim.esm"
        : scene.at("plugin").is_string() && lower(scene.at("plugin").get<std::string>()) == lower(formRef(cell).plugin);
    if (source && schema == 1 && scene.at("interior") == true && !scene.contains("worldspace") && !scene.contains("grid"))
        return false;
    require(source && schema == 2 && scene.at("interior") == false
        && scene.contains("worldspace") && scene.contains("grid"), "Unsupported scene schema or source");
    const auto& world = scene.at("worldspace");
    const auto& grid = scene.at("grid");
    const auto validWorld = [&] {
        if (!world.is_object() || world.size() != 2 || !world.contains("form_id") || !world.contains("editor_id")
                || !world.at("editor_id").is_string()) return false;
        const auto& form = world.at("form_id");
        if (form.is_number_integer()) return form.get<int64_t>() > 0 && form.get<int64_t>() < 0x1000000;
        try { formRef(form); return true; } catch (const std::runtime_error&) { return false; }
    };
    require(validWorld() && grid.is_array() && grid.size() == 2 && grid[0].is_number_integer() && grid[1].is_number_integer(),
        "Invalid exterior worldspace or grid");
    return true;
}

// Use every serialized shader/alpha value, not just textures and flag bits.
// Normalize only non-rendering names and block indices before comparing.
// Lighting shader types that may merge (scene "shader_types"; default {0}, the plain lighting shader).
// 1 = environment map (Dwemer metal), 2 = glow map, 3 = parallax, 11 = multilayer parallax (True PBR coat): identical
// serialized materials, the type's own fields included, share one shader permutation, and the baker rotates
// normals/tangents/bitangents like any other vertex.
// Per thread: one bake reconfigures it, so in-process callers may bake on several threads at once.
static thread_local std::set<uint32_t> mergeableShaderTypes{0};

// The skip reason of a shader that may not merge, by kind and lighting shader type (the baker's log counts each), to
// show which types would be worth allowing next.
static std::string unsupportedShader(NifFile& nif, BSTriShape& shape) {
    static constexpr const char* kTypes[] = {"default", "environment_map", "glow_map", "parallax", "face_tint", "skin_tint",
        "hair_tint", "parallax_occlusion", "multitexture_landscape", "lod_landscape", "snow", "multilayer_parallax",
        "tree_anim", "lod_objects", "sparkle_snow", "lod_objects_hd", "eye_envmap", "cloud", "lod_landscape_noise",
        "multitexture_landscape_lod_blend", "dismemberment"};
    auto* shader = nif.GetShader(&shape);
    if (!shader) return "unsupported_shader:none";
    if (auto* effect = dynamic_cast<BSEffectShaderProperty*>(shader)) {
        // Effect shapes an additive-only merge could take: additive blending (destination factor ONE, NiAlphaProperty bits
        // 5-8 = 0) without Z-write, dest-alpha dependence or controllers draws the same in any order; every other effect needs its draw order.
        auto* alpha = shape.HasAlphaProperty() ? nif.GetHeader().GetBlock<NiAlphaProperty>(shape.AlphaPropertyRef()) : nullptr;
        const unsigned srcBlend = alpha ? ((alpha->flags >> 1) & 0xFu) : 0u;
        const bool additive = alpha && (alpha->flags & 1) && ((alpha->flags >> 5) & 0xF) == 0 && !(effect->shaderFlags2 & 1u)
            && srcBlend != 8u && srcBlend != 9u && srcBlend != 10u;
        const bool still = effect->controllerRef.IsEmpty() && (!alpha || alpha->controllerRef.IsEmpty());
        return std::string("unsupported_shader:effect") + (additive && still ? "_additive" : "");
    }
    auto* lighting = dynamic_cast<BSLightingShaderProperty*>(shader);
    if (!lighting) return "unsupported_shader:other";
    const auto type = lighting->GetShaderType();
    return "unsupported_shader:" + (type < std::size(kTypes) ? std::string(kTypes[type]) : "type_" + std::to_string(type));
}

// The texture file a slot names. Case, slash style and a leading "data\" or "textures\" do not change which file the game
// loads (the plugin's TextureKey compares paths the same way), so they no longer keep two shapes apart; the chunk keeps
// the first source's spelling, which loads that file.
static std::string textureFileKey(const std::string& path) {
    auto key = lower(path);
    std::replace(key.begin(), key.end(), '/', '\\');
    for (const std::string_view prefix : {"data\\", "textures\\"}) if (key.rfind(prefix, 0) == 0) key.erase(0, prefix.size());
    return key;
}
// NiAVObject flags (CommonLibSSE NiAVObject::Flag) that only steer updates or animation sync: selective update (1-4, 7),
// external geometry data (9), no-anim-sync X/Y/Z/S (16-19) and dismember validity (21). A static shape without
// controllers draws the same with any of them, so they are left out of the key; every other bit still splits.
static constexpr uint32_t kNonDrawingNodeFlags = (1u<<1)|(1u<<2)|(1u<<3)|(1u<<4)|(1u<<7)|(1u<<9)|(1u<<16)|(1u<<17)|(1u<<18)|(1u<<19)|(1u<<21);

// Additive effect shaders (scene "effect_shaders"): light shafts, dust and glow cards, most of them in Nordic ruins
// (Bleak Falls Barrow 195 of 4,684 shapes, Alftand 100, Ustengrav 50). Additive blending (destination factor ONE) adds each
// surface's colour whatever the draw order, so shapes with the identical serialized effect material and alpha state draw
// the same merged. Animated, lit (Effect_Lighting), refracting and skinned effects and every other blend mode stay original.
static thread_local bool mergeEffects = false;
static std::string effectKey(NifFile& nif, BSTriShape& shape, BSEffectShaderProperty& effect, bool strict) {
    auto* alpha = shape.HasAlphaProperty() ? nif.GetHeader().GetBlock<NiAlphaProperty>(shape.AlphaPropertyRef()) : nullptr;
    const unsigned srcBlend = alpha ? ((alpha->flags >> 1) & 0xFu) : 0u;
    const bool destAlphaDep = srcBlend == 8u || srcBlend == 9u || srcBlend == 10u;  // DST_ALPHA, INV_DST_ALPHA, SRC_ALPHA_SAT
    if (!alpha || !(alpha->flags & 1) || ((alpha->flags >> 5) & 0xF) != 0 || destAlphaDep) throw std::runtime_error(unsupportedShader(nif, shape));
    require(effect.controllerRef.IsEmpty() && effect.extraDataRefs.GetSize() == 0 && alpha->controllerRef.IsEmpty()
        && alpha->extraDataRefs.GetSize() == 0, "animated_material");
    // Skinned, temporary refraction, refraction, fire refraction; ZBufferWrite (bit 0: order-dependent depth), Effect_Lighting (bit 30) and tree animation (bit 29).
    require(!(effect.shaderFlags1 & ((1u<<1)|(1u<<2)|(1u<<15)|(1u<<16))), "special_shader_flags");
    require(!(effect.shaderFlags2 & ((1u<<0)|(1u<<29)|(1u<<30))), "animated_or_lod_shader");
    auto copy = effect;
    copy.name.clear();
    if (!strict)
        for (auto* texture : {&copy.sourceTexture, &copy.greyscaleTexture, &copy.envMapTexture, &copy.normalTexture, &copy.envMaskTexture,
                              &copy.reflectanceTexture, &copy.lightingTexture, &copy.emitGradientTexture})
            texture->get() = textureFileKey(texture->get());
    auto alphaCopy = *alpha; alphaCopy.name.clear();
    std::string result = "effect:" + bytes(copy, nif.GetHeader()) + bytes(alphaCopy, nif.GetHeader());
    result += ':' + std::to_string(static_cast<unsigned>(shape.vertexDesc.GetFlags()) & ~VF_FULLPREC);
    result += ':' + std::to_string(strict ? shape.flags : shape.flags & ~kNonDrawingNodeFlags);
    return result;
}

// strict: the key as kOutputVersion 2 built it (raw texture spelling, every node flag), for the report's count of the
// shapes the looser key joined ("loose_key_joins").
static std::string materialKey(NifFile& nif, BSTriShape& shape, bool strict = false) {
    if (auto* effect = dynamic_cast<BSEffectShaderProperty*>(nif.GetShader(&shape)); effect && mergeEffects)
        return effectKey(nif, shape, *effect, strict);
    auto* shader = dynamic_cast<BSLightingShaderProperty*>(nif.GetShader(&shape));
    if (!shader || !mergeableShaderTypes.count(shader->GetShaderType())) throw std::runtime_error(unsupportedShader(nif, shape));
    require(shader->controllerRef.IsEmpty() && shader->extraDataRefs.GetSize() == 0, "animated_material");
    // Skinned, temporary refraction, model-space normals, refraction and dynamic decals. Static decals (bit 26) merge:
    // the flag is part of the serialized key, so a chunk holds decals only, all drawn with the decal state as before.
    require(!(shader->shaderFlags1 & ((1u<<1)|(1u<<2)|(1u<<12)|(1u<<15)|(1u<<27))), "special_shader_flags");
    // LOD landscape/objects, glow map (allowed only when shader type 2 is explicitly enabled), tree animation, HD LOD.
    // Double-sided is allowed: it is part of the serialized key, so merged sources all share it.
    const uint32_t badFlags2 = ((1u<<1)|(1u<<2)|(1u<<29)|(1u<<31)) | (shader->GetShaderType() == 2 ? 0u : (1u<<6));
    require(!(shader->shaderFlags2 & badFlags2), "animated_or_lod_shader");
    require(shader->alpha == 1.f && shader->refractionStrength == 0.f, "translucent_material");
    require(shader->name.get().empty() && shader->rootMaterialName.get().empty(), "external_material");
    auto* textures = nif.GetHeader().GetBlock(shader->textureSetRef);
    require(textures, "missing_textures");
    auto copy = *shader;
    copy.name.clear(); copy.rootMaterialName.clear(); copy.textureSetRef.Clear();
    auto textureCopy = *textures;
    if (!strict) for (auto& texture : textureCopy.textures) texture.get() = textureFileKey(texture.get());
    std::string result = bytes(copy, nif.GetHeader()) + bytes(textureCopy, nif.GetHeader());
    if (shape.HasAlphaProperty()) {
        auto* alpha = nif.GetHeader().GetBlock<NiAlphaProperty>(shape.AlphaPropertyRef());
        require(alpha && !(alpha->flags & 1) && alpha->controllerRef.IsEmpty() && alpha->extraDataRefs.GetSize() == 0, "alpha_blend_or_controller");
        auto alphaCopy = *alpha; alphaCopy.name.clear();
        result += bytes(alphaCopy, nif.GetHeader());
    }
    result += ':' + std::to_string(static_cast<unsigned>(shape.vertexDesc.GetFlags()) & ~VF_FULLPREC);
    result += ':' + std::to_string(strict ? shape.flags : shape.flags & ~kNonDrawingNodeFlags);
    return result;
}

// Deletes every block that the root does not reach through references. nifly's CloneShape from another file also clones
// each node under that file's root (meant for skeleton bones) and keeps the clones' extra-data references as the source
// file's block indices. Such a stale index can name another clone or the clone itself, and DeleteUnreferencedBlocks keeps
// whatever is referenced: torch meshes' "TorchFire" and "HeatRefraction" nodes were written into chunks with extra data
// naming nodes, and the engine crashed linking them (AE 1.6.1170 NiObjectNET::LinkObject, two players' crash logs).
static void keepReachable(NifFile& nif) {
    auto& header = nif.GetHeader();
    std::set<uint32_t> reachable;
    std::vector<uint32_t> pending{nif.GetBlockID(nif.GetRootNode())};
    while (!pending.empty()) {
        const uint32_t id = pending.back(); pending.pop_back();
        auto* block = header.GetBlock<NiObject>(id);
        if (!block || !reachable.insert(id).second) continue;
        std::set<NiRef*> refs; block->GetChildRefs(refs);
        for (auto* ref : refs) pending.push_back(ref->index);
    }
    for (uint32_t id = header.GetNumBlocks(); id-- > 0;) if (!reachable.count(id)) header.DeleteBlock(id);
}

// A chunk file holds its root (NiNode, or BSFadeNode for exteriors) and one shape with its shader, texture set and
// optional alpha property (an additive effect chunk: its effect shader and alpha property), nothing else. The plugin refuses any other runtime-baked file before the engine parses it.
static bool onlyChunkBlocks(NifFile& nif) {
    const auto& header = nif.GetHeader();
    const uint32_t count = header.GetNumBlocks();
    if (count < 4 || count > 5) return false;
    std::map<std::string, int> types;
    for (uint32_t id = 0; id < count; ++id) {
        auto* block = header.GetBlock<NiObject>(id);
        if (!block) return false;
        ++types[block->GetBlockName()];
    }
    auto* root = header.GetBlock<NiObject>(uint32_t{0});
    const std::string rootType = root ? root->GetBlockName() : "";
    if ((rootType != "NiNode" && rootType != "BSFadeNode") || types[rootType] != 1) return false;
    types.erase(rootType);
    const int alpha = types.count("NiAlphaProperty") ? types.at("NiAlphaProperty") : 0;
    types.erase("NiAlphaProperty");
    // An additive effect chunk ("effect_shaders"): the effect shader holds its textures and always has its alpha property.
    if (types == std::map<std::string, int>{{"BSEffectShaderProperty", 1}, {"BSTriShape", 1}}) return alpha == 1;
    return alpha <= 1 && types == std::map<std::string, int>{{"BSLightingShaderProperty", 1}, {"BSShaderTextureSet", 1}, {"BSTriShape", 1}};
}

// Base alternate textures (TES5 STAT MODS) as the game swaps them at 3D load. A scene reference may carry
// "alternate_textures": [{"name3d", "index3d", "texture_set", "textures": [TX00..TX07]}]; the shapes they swap
// merge with the swapped textures, and their manifest source records the swap ("texture_swap": index).
// The game (SkyrimSE 1.5.97: TESModelTextureSwap apply 0x19BAA0, walker 0x19C5C0) keys the swaps by 3D index,
// skips index -1, walks the loaded 3D depth-first counting every geometry (particle systems too), and gives a
// lighting or grass shader a fresh BSShaderTextureSet built from the record (0x2D19A0: all nine slots,
// "Data\Textures\" + path, empty record slots stay empty). A swap to NullTextureSet (form 0x28) hides the shape.
// - Which shape: the game uses index3d only, but it is checked against name3d. In Skyrim.esm both pick the same
//   unique shape for 1,291 of 1,307 swaps. A swap is applied only when its name and its index (depth-first and block
//   order) pick one shape with that name. Otherwise every shape that either could pick stays original
//   ("alternate_texture_ambiguous"); two swaps on one shape conflict.
// - Which slots: texture set records list diffuse, normal, environment mask, glow, height, environment, multilayer,
//   backlight (TX00..TX07); BGSTextureSet's path getter (0x2D1B00) returns them in SSE NIF slot order: diffuse,
//   normal, glow, height, environment, environment mask, multilayer, backlight (vanilla NIFs: _n in 1, _g/_sk in 2,
//   _e in 4, _em/_m in 5). The game replaces the whole set; a swap is applied only when every texture the shape had
//   is replaced by a non-empty one, so the chunk renders exactly what the game shows ("alternate_texture_partial").
//   NIF paths carry "textures\" (the runtime compares paths without a leading data\ or textures\).
// - The swapped texture set must belong to that shape alone ("alternate_texture_shared_material").
constexpr size_t kTextureSetToNifSlot[8]{0, 1, 5, 2, 3, 4, 6, 7};
static bool particleSystem(NiObject* block) {
    if (!block) return false;
    const std::string type = block->GetBlockName();
    return type == "NiParticleSystem" || type == "NiMeshParticleSystem" || type == "BSStripParticleSystem";
}
struct TextureSwaps {
    std::unique_ptr<NifFile> nif;                     // a private copy of the model with the swaps applied
    std::map<const NiShape*, int> applied;            // shape -> index of its swap
    std::map<const NiShape*, std::string> rejected;   // shape -> skip reason
};
static std::string nifTexturePath(const std::string& path) {
    const auto low = lower(path);
    return low.rfind("textures\\", 0) == 0 || low.rfind("textures/", 0) == 0 ? path : "textures\\" + path;
}
// Geometry in the order the game counts it for index3d: shapes and particle systems, depth-first from the root.
static void depthFirstShapes(NifFile& nif, NiNode* node, std::vector<NiObject*>& out, std::set<NiObject*>& seen, int depth) {
    if (!node || depth > 64 || !seen.insert(node).second) return;
    for (auto& ref : node->childRefs) {
        auto* child = nif.GetHeader().GetBlock(ref);
        if (dynamic_cast<NiShape*>(child) || particleSystem(child)) { if (seen.insert(child).second) out.push_back(child); }
        else if (auto* childNode = dynamic_cast<NiNode*>(child)) depthFirstShapes(nif, childNode, out, seen, depth + 1);
    }
}
static TextureSwaps applyTextureSwaps(const fs::path& file, const json& swaps) {
    require(swaps.is_array() && !swaps.empty() && swaps.size() <= 64, "Invalid alternate textures");
    TextureSwaps result;
    result.nif = std::make_unique<NifFile>();
    require(result.nif->Load(file) == 0 && result.nif->IsValid(), "Cannot reload a model for its texture swaps");
    auto& nif = *result.nif;
    std::vector<NiObject*> dfs, blocks;
    std::set<NiObject*> seen;
    depthFirstShapes(nif, nif.GetRootNode(), dfs, seen, 0);
    for (uint32_t id = 0; id < nif.GetHeader().GetNumBlocks(); ++id) {
        auto* block = nif.GetHeader().GetBlock<NiObject>(id);
        if (dynamic_cast<NiShape*>(block) || particleSystem(block)) blocks.push_back(block);
    }
    const auto named = [](NiObject* block) -> std::string {
        auto* object = dynamic_cast<NiAVObject*>(block);
        return object ? object->name.get() : std::string();
    };
    std::map<const NiShape*, int> target;
    std::set<const NiShape*> conflicts;
    for (int k = 0; k < int(swaps.size()); ++k) {
        const auto& swap = swaps.at(size_t(k));
        require(swap.at("name3d").is_string() && swap.at("index3d").is_number_integer() && swap.at("textures").is_array()
            && swap.at("textures").size() == 8, "Invalid alternate textures");
        formRef(swap.at("texture_set"));
        for (const auto& path : swap.at("textures")) require(path.is_string() && path.get<std::string>().size() < 260, "Invalid alternate textures");
        const auto name = swap.at("name3d").get<std::string>();
        const auto index = swap.at("index3d").get<int64_t>();
        if (index < 0) continue;  // the game never applies a swap without a 3D index
        std::set<NiObject*> candidates;
        for (auto* s : dfs) if (named(s) == name) candidates.insert(s);
        for (auto* s : blocks) if (named(s) == name) candidates.insert(s);
        if (index < int64_t(dfs.size())) candidates.insert(dfs[size_t(index)]);
        if (index < int64_t(blocks.size())) candidates.insert(blocks[size_t(index)]);
        if (candidates.empty()) continue;  // neither rule picks a shape: the game swaps nothing
        auto* only = dynamic_cast<NiShape*>(*candidates.begin());
        const bool indexOk = index < int64_t(dfs.size()) && index < int64_t(blocks.size())
            && dfs[size_t(index)] == only && blocks[size_t(index)] == only;
        if (candidates.size() != 1 || !only || named(only) != name || !indexOk) {
            for (auto* s : candidates) if (auto* shape = dynamic_cast<NiShape*>(s)) result.rejected[shape] = "alternate_texture_ambiguous";
            continue;
        }
        if (target.count(only)) conflicts.insert(only);
        target[only] = k;
    }
    for (auto* s : conflicts) result.rejected[s] = "alternate_texture_conflict";
    for (const auto& [constShape, k] : target) {
        if (result.rejected.count(constShape)) continue;
        auto* shape = const_cast<NiShape*>(constShape);
        auto* shader = dynamic_cast<BSLightingShaderProperty*>(nif.GetShader(shape));
        auto* textures = shader ? nif.GetHeader().GetBlock(shader->textureSetRef) : nullptr;
        if (!textures) { result.rejected[shape] = "alternate_texture_unsupported_shader"; continue; }
        size_t users = 0;
        for (auto* other : nif.GetShapes()) {
            auto* otherShader = dynamic_cast<BSLightingShaderProperty*>(nif.GetShader(other));
            users += otherShader == shader || (otherShader && nif.GetHeader().GetBlock(otherShader->textureSetRef) == textures);
        }
        if (users != 1) { result.rejected[shape] = "alternate_texture_shared_material"; continue; }
        std::vector<std::string> next;
        for (auto& texture : textures->textures) next.push_back(texture.get());
        std::set<size_t> written;
        bool partial = false;
        for (size_t t = 0; t < 8; ++t) {
            const auto path = swaps.at(size_t(k)).at("textures").at(t).get<std::string>();
            const size_t slot = kTextureSetToNifSlot[t];
            if (slot >= next.size()) { partial = partial || !path.empty(); continue; }
            written.insert(slot);
            if (path.empty()) partial = partial || !next[slot].empty();
            else next[slot] = nifTexturePath(path);
        }
        for (size_t slot = 0; slot < next.size(); ++slot) partial = partial || (!written.count(slot) && !next[slot].empty());
        if (partial) { result.rejected[shape] = "alternate_texture_partial"; continue; }
        size_t slot = 0;
        for (auto& texture : textures->textures) texture.get() = next[slot++];
        result.applied[shape] = k;
    }
    return result;
}

// The static lights the engine gave a shape (runtime bake "light_groups"; spheres in "group_lights") and its world bound.
// SkyrimPrecombines.dll lights a chunk with the union of its sources' light lists, and the engine's walk can leave a light
// off a shape that it reaches (a portal-strict light that does not see the shape through its portals): merged, the
// shape was lit by it (regress244, Understone Keep 7% brighter). So two shapes share a chunk only when neither would gain
// a light that reaches it: a light the other holds whose sphere touches its bound (the engine's sphere test, BSLight
// 0x131D000). A light that touches only the other adds nothing to it, attenuation being zero at the radius; requiring
// equal light lists instead kept 18% of Understone Keep's merged shapes apart (regress254). The spheres are the records'
// (base + XRDS); a light whose record flickers or pulses without being dynamic comes grown 1.4x (it reaches up to 1.36x,
// research/lighting-diagnosis-20261014.md), while dynamic lights, the usual flickering ones, are not in the lists at all.
// A light without a sphere counts as reaching.
using LightSpheres = std::map<std::string, std::array<double, 4>>;
constexpr double kLightReach = 1.0;
struct ShapeLights {
    bool grouped = false;  // the scene named this shape's lights
    std::set<std::string> lights;
    Vector3 center;
    float radius = 0.f;
    bool Reaches(const std::string& light, const LightSpheres& spheres) const {
        const auto found = spheres.find(light);
        if (found == spheres.end()) return true;
        const auto& s = found->second;
        const double dx = s[0] - center.x, dy = s[1] - center.y, dz = s[2] - center.z;
        return std::sqrt(dx * dx + dy * dy + dz * dz) - radius < s[3] * kLightReach;
    }
    // The light that keeps the two apart, or nullptr when they may share a chunk (an empty name: `other` is not grouped).
    const std::string* Conflict(const ShapeLights& other, const LightSpheres& spheres) const {
        static const std::string ungrouped;
        if (!other.grouped) return &ungrouped;
        for (const auto& light : other.lights) if (!lights.count(light) && Reaches(light, spheres)) return &light;
        for (const auto& light : lights) if (!other.lights.count(light) && other.Reaches(light, spheres)) return &light;
        return nullptr;
    }
    bool CompatibleWith(const ShapeLights& other, const LightSpheres& spheres) const { return !Conflict(other, spheres); }
};
struct PreparedShape {
    BSTriShape* shape{};
    std::string skipReason;
    std::string key, strictKey;
    json path;
    std::string joinedPath;
    MatTransform toRoot;
    BoundingSphere bounds;
    int swap = -1;
    // Cached unpacked tangent basis (populated lazily on first chunk emit).
    mutable bool unpacked = false;
    mutable std::vector<Vector3> ns, ts, bs;
    void EnsureUnpacked() const {
        if (unpacked) return;
        ns = shape->UpdateRawNormals();
        ts = shape->UpdateRawTangents();
        bs = shape->UpdateRawBitangents();
        unpacked = true;
    }
};
struct PreparedModel {
    NifFile* nif{};
    float boundRadius = 0.f;
    std::vector<PreparedShape> shapes;
};
// True when a shape carries glow mapping: GlowShader (type 2), SLSF2_Glow_Map (bit 6), or SLSF1_Own_Emit with
// non-zero emissive colour/multiple and a texture in slot 2 (glow map). Mods that add glow maps to metallic statics
// (e.g. Dwemer Pipework Reworked, Dwemer Automatons Glowmapped) often stack a glow-mapped shape onto an
// environment-mapped base shape in the same NIF; merging only the base leaves the glow overlay on the original
// reference where differing float32 transform paths cause depth z-fighting and flickering.
static bool isGlowMappedShape(NifFile& nif, NiShape* shape) {
    auto* shader = dynamic_cast<BSLightingShaderProperty*>(nif.GetShader(shape));
    if (!shader) return false;
    if (shader->GetShaderType() == 2 || (shader->shaderFlags2 & (1u << 6))) return true;
    if ((shader->shaderFlags1 & (1u << 22)) && shader->emissiveMultiple > 0.f
            && (shader->emissiveColor.x > 0.f || shader->emissiveColor.y > 0.f || shader->emissiveColor.z > 0.f)) {
        auto* textures = nif.GetHeader().GetBlock(shader->textureSetRef);
        if (textures && textures->textures.size() > 2 && !textures->textures[2].get().empty()) return true;
    }
    return false;
}
// Reachable visible transform to the NIF root for an unmerged sibling shape (used to detect stacked/coplanar overlays).
static bool visibleShapeToRoot(const NiAVObject* root, NiAVObject* shape,
                               const std::unordered_map<const NiAVObject*, NiNode*>& parentOf, MatTransform& out) {
    MatTransform toRoot = shape->transform;
    NiAVObject* child = shape;
    std::set<NiAVObject*> visited;
    while (child) {
        if (!visited.insert(child).second) return false;
        if (child->flags & 1) return false;  // hidden
        if (lower(child->name.get()).rfind("editormarker", 0) == 0) return false;
        if (!sane(child->transform)) return false;
        if (child == root) { out = toRoot; return true; }
        const auto pit = parentOf.find(child);
        auto* parent = pit != parentOf.end() ? pit->second : nullptr;
        if (!parent) return false;
        toRoot = parent->transform.ComposeTransforms(toRoot);
        child = parent;
    }
    return false;
}
// True when an unmerged visible shape has at least one triangle whose three vertices all sit within kCoplanarEps
// Skyrim units of vertices on `merged` (stacked/duplicated glow, effect, alpha-blended or animated overlay). Two
// adjacent panels meeting along a shared edge share at most two vertices of any triangle, never all three.
static bool hasCoplanarOverlay(const BSTriShape& merged, const MatTransform& mergedToRoot,
                               const BSTriShape& unmerged, const MatTransform& unmergedToRoot) {
    constexpr float kCoplanarEps = 0.25f;
    constexpr float kCoplanarEps2 = kCoplanarEps * kCoplanarEps;
    if (merged.vertData.empty() || unmerged.vertData.empty() || unmerged.triangles.empty()) return false;
    Vector3 mMin{1e30f, 1e30f, 1e30f}, mMax{-1e30f, -1e30f, -1e30f};
    std::vector<Vector3> mVerts;
    mVerts.reserve(merged.vertData.size());
    for (const auto& vd : merged.vertData) {
        const Vector3 p = mergedToRoot.ApplyTransform(vd.vert);
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
        mMin.x = std::min(mMin.x, p.x); mMin.y = std::min(mMin.y, p.y); mMin.z = std::min(mMin.z, p.z);
        mMax.x = std::max(mMax.x, p.x); mMax.y = std::max(mMax.y, p.y); mMax.z = std::max(mMax.z, p.z);
        mVerts.push_back(p);
    }
    if (mVerts.empty()) return false;
    Vector3 uMin{1e30f, 1e30f, 1e30f}, uMax{-1e30f, -1e30f, -1e30f};
    std::vector<Vector3> uVerts;
    uVerts.reserve(unmerged.vertData.size());
    for (const auto& vd : unmerged.vertData) {
        const Vector3 p = unmergedToRoot.ApplyTransform(vd.vert);
        uVerts.push_back(p);
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
        uMin.x = std::min(uMin.x, p.x); uMin.y = std::min(uMin.y, p.y); uMin.z = std::min(uMin.z, p.z);
        uMax.x = std::max(uMax.x, p.x); uMax.y = std::max(uMax.y, p.y); uMax.z = std::max(uMax.z, p.z);
    }
    if (uMax.x < mMin.x - kCoplanarEps || uMin.x > mMax.x + kCoplanarEps ||
        uMax.y < mMin.y - kCoplanarEps || uMin.y > mMax.y + kCoplanarEps ||
        uMax.z < mMin.z - kCoplanarEps || uMin.z > mMax.z + kCoplanarEps) return false;
    struct CellEntry {
        int32_t x, y, z;
        uint32_t index;
        bool operator<(const CellEntry& o) const {
            return std::tie(x, y, z) < std::tie(o.x, o.y, o.z);
        }
    };
    const auto cellOf = [](float v) { return static_cast<int32_t>(std::floor(v / kCoplanarEps)); };
    std::vector<CellEntry> grid;
    grid.reserve(mVerts.size());
    for (uint32_t i = 0; i < mVerts.size(); ++i)
        grid.push_back({cellOf(mVerts[i].x), cellOf(mVerts[i].y), cellOf(mVerts[i].z), i});
    std::sort(grid.begin(), grid.end());
    std::vector<uint8_t> matched(uVerts.size(), 0);
    size_t matchedCount = 0;
    for (size_t i = 0; i < uVerts.size(); ++i) {
        const Vector3& p = uVerts[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
        if (p.x < mMin.x - kCoplanarEps || p.x > mMax.x + kCoplanarEps ||
            p.y < mMin.y - kCoplanarEps || p.y > mMax.y + kCoplanarEps ||
            p.z < mMin.z - kCoplanarEps || p.z > mMax.z + kCoplanarEps) continue;
        const int32_t cx = cellOf(p.x), cy = cellOf(p.y), cz = cellOf(p.z);
        bool hit = false;
        for (int32_t dx = -1; dx <= 1 && !hit; ++dx)
            for (int32_t dy = -1; dy <= 1 && !hit; ++dy)
                for (int32_t dz = -1; dz <= 1 && !hit; ++dz) {
                    const CellEntry key{cx + dx, cy + dy, cz + dz, 0};
                    for (auto it = std::lower_bound(grid.begin(), grid.end(), key);
                         it != grid.end() && it->x == key.x && it->y == key.y && it->z == key.z; ++it) {
                        const Vector3 d = mVerts[it->index] - p;
                        if (d.x * d.x + d.y * d.y + d.z * d.z <= kCoplanarEps2) { hit = true; break; }
                    }
                }
        if (hit) { matched[i] = 1; ++matchedCount; }
    }
    if (matchedCount < 3) return false;
    for (const auto& tri : unmerged.triangles) {
        if (tri.p1 < matched.size() && tri.p2 < matched.size() && tri.p3 < matched.size()
                && matched[tri.p1] && matched[tri.p2] && matched[tri.p3]) return true;
    }
    return false;
}
static PreparedModel analyzeModel(NifFile& nif, const TextureSwaps* swaps, bool exterior) {
    PreparedModel prepared;
    prepared.nif = &nif;
    const auto parentOf = buildParentMap(nif);
    if (exterior) prepared.boundRadius = modelBoundRadius(nif, parentOf);
    auto* root = nif.GetRootNode();
    auto rawShapes = nif.GetShapes();
    prepared.shapes.reserve(rawShapes.size());
    bool modelHasGlowMap = false;
    struct UnmergedShape { const BSTriShape* shape; MatTransform toRoot; };
    std::vector<UnmergedShape> unmergedVisible;
    for (auto* generic : rawShapes) {
        PreparedShape ps;
        MatTransform visToRoot;
        const bool isVisible = generic && visibleShapeToRoot(root, generic, parentOf, visToRoot);
        if (isVisible && isGlowMappedShape(nif, generic)) modelHasGlowMap = true;
        try {
            auto* shape = dynamic_cast<BSTriShape*>(generic);
            require(shape && std::string(shape->GetBlockName()) == "BSTriShape", "unsupported_shape_type");
            require(shape->HasVertices() && shape->dataSize > 0 && shape->particleDataSize == 0
                && shape->GetNumVertices() && shape->GetNumTriangles() && !shape->IsSkinned() && !shape->HasSkinInstance(), "empty_or_skinned");
            require(shape->HasNormals() && shape->HasTangents() && shape->HasUVs() && !shape->HasSecondUVs() && !shape->HasEyeData(), "unsupported_vertex_layout");
            require(shape->extraDataRefs.GetSize() == 0 && shape->collisionRef.IsEmpty() && shape->propertyRefs.GetSize() == 0, "shape_extra_data");
            const auto bounds = shape->GetBounds();
            require(std::isfinite(bounds.radius) && bounds.radius >= 0.f && std::isfinite(bounds.center.x)
                && std::isfinite(bounds.center.y) && std::isfinite(bounds.center.z), "invalid_bounds");
            int swap = -1;
            if (swaps) {
                if (auto reason = swaps->rejected.find(shape); reason != swaps->rejected.end()) throw std::runtime_error(reason->second);
                if (auto applied = swaps->applied.find(shape); applied != swaps->applied.end()) swap = applied->second;
            }
            ps.key = materialKey(nif, *shape, false);
            ps.strictKey = materialKey(nif, *shape, true);
            MatTransform toRoot = shape->transform;
            std::vector<std::string> path;
            NiAVObject* child = shape;
            std::set<NiAVObject*> visited;
            while (child) {
                require(visited.insert(child).second, "cyclic_scenegraph");
                require(child->controllerRef.IsEmpty() && !(child->flags & 1), "controlled_or_hidden_node");
                require(lower(child->name.get()).rfind("editormarker", 0) != 0, "editor_marker");
                require(sane(child->transform), "non_rigid_transform");
                if (child == root) break;
                require(!child->name.get().empty(), "unnamed_path");
                path.push_back(child->name.get());
                const auto pit = parentOf.find(child);
                auto* parent = pit != parentOf.end() ? pit->second : nullptr;
                require(parent, "orphan_shape");
                const std::string type = parent->GetBlockName();
                require(type == "NiNode" || type == "BSFadeNode", "special_node");
                require(parent->effectRefs.GetSize() == 0, "node_effect");
                size_t names = 0;
                for (auto& sibling : parent->childRefs) {
                    auto* node = nif.GetHeader().GetBlock(sibling);
                    if (node && node->name.get() == child->name.get()) ++names;
                }
                require(names == 1, "ambiguous_shape_path");
                toRoot = parent->transform.ComposeTransforms(toRoot);
                child = parent;
            }
            require(child == root, "unreachable_shape");
            std::reverse(path.begin(), path.end());
            ps.joinedPath.clear();
            for (const auto& name : path) ps.joinedPath += (ps.joinedPath.empty() ? "" : "/") + name;
            ps.path = std::move(path);
            ps.shape = shape;
            ps.toRoot = toRoot;
            ps.bounds = bounds;
            ps.swap = swap;
        } catch (const std::runtime_error& e) {
            ps.skipReason = e.what();
            if (isVisible) {
                if (auto* tri = dynamic_cast<BSTriShape*>(generic); tri && tri->HasVertices() && tri->GetNumVertices() && tri->GetNumTriangles())
                    unmergedVisible.push_back({tri, visToRoot});
            }
        }
        prepared.shapes.push_back(std::move(ps));
    }
    if (modelHasGlowMap && !mergeableShaderTypes.count(2)) {
        for (auto& ps : prepared.shapes)
            if (ps.skipReason.empty()) ps.skipReason = "glow_mapped_model";
    } else if (!unmergedVisible.empty()) {
        for (auto& ps : prepared.shapes) {
            if (!ps.skipReason.empty() || !ps.shape) continue;
            for (const auto& u : unmergedVisible) {
                if (hasCoplanarOverlay(*ps.shape, ps.toRoot, *u.shape, u.toRoot)) {
                    ps.skipReason = "coplanar_unmerged_overlay";
                    break;
                }
            }
        }
    }
    return prepared;
}

struct Source {
    NifFile* nif{};
    const PreparedShape* prepared{};
    BSTriShape* shape{};
    const json* reference{};
    MatTransform world;
    MatTransform placement, toRoot;  // world == placement.ComposeTransforms(toRoot)
    int swap = -1;                   // index of the reference's alternate texture applied to this shape
    ShapeLights lit;
    bool localMapHidden = false;     // the local map never draws this shape (its group key carries it)
};
// The local map's accumulator skips geometry whose own model-bound radius is below this (SE 1.5.97 constant at 0x141548400).
// Chunks of their own for such shapes cost 0.8-1.4% of the merged draws in interiors, so only a scene that sets
// "local_map_min_radius" gets them; by default small shapes merge with their material and the map draws them, as before.
constexpr float kLocalMapMinRadius = 50.f;
struct Group {
    std::vector<Source> sources;
    size_t vertices = 0, triangles = 0;
    Vector3 origin;
    std::string fade;  // exterior only: "small" or "large"
    bool lightSplit = false;  // produced by halving a bin that touched too many lights
    std::string mergeKey;  // light-grouped bins: the key without the light list; bins of one key may merge
};

// Light-grouped bins of one material, grid, room and parent merge, largest first, while every pair of their shapes is
// compatible (ShapeLights) and the vertex and triangle counts fit one chunk. Starting from equal light lists, this never
// makes more chunks than those, and joins the lists that differ only in lights reaching no shape of the other.
// Emptied bins stay behind empty (the chunk loop skips them). Returns the report's "light_groups": bins before and after,
// merges a light refused, and the lights that refused most.
static json mergeLightGroups(std::map<std::string, std::vector<Group>>& groups, const LightSpheres& spheres) {
    // Intern light names to dense uint32_t IDs so pairwise conflict tests use flat sorted vectors and squared distances.
    std::unordered_map<std::string, uint32_t> nameToId;
    std::vector<std::string> idToName;
    std::vector<std::array<double, 4>> sphereArr;
    std::vector<uint8_t> hasSphere;
    const auto intern = [&](const std::string& name) -> uint32_t {
        const auto [it, added] = nameToId.try_emplace(name, static_cast<uint32_t>(idToName.size()));
        if (added) {
            idToName.push_back(name);
            const auto sf = spheres.find(name);
            if (sf != spheres.end()) { sphereArr.push_back(sf->second); hasSphere.push_back(1); }
            else { sphereArr.push_back({0.0, 0.0, 0.0, 0.0}); hasSphere.push_back(0); }
        }
        return it->second;
    };
    struct FastLit {
        bool grouped = false;
        std::vector<uint32_t> ids;
        double cx = 0.0, cy = 0.0, cz = 0.0, radius = 0.0;
    };
    const auto reaches = [&](const FastLit& fl, uint32_t lid) -> bool {
        if (!hasSphere[lid]) return true;
        const auto& s = sphereArr[lid];
        const double reach = s[3] * kLightReach + fl.radius;
        if (reach <= 0.0) return false;
        const double dx = s[0] - fl.cx, dy = s[1] - fl.cy, dz = s[2] - fl.cz;
        return dx * dx + dy * dy + dz * dz < reach * reach;
    };
    constexpr uint32_t kNoConflict = 0xFFFFFFFFu;
    constexpr uint32_t kUngrouped = 0xFFFFFFFEu;
    const auto conflictId = [&](const FastLit& a, const FastLit& b) -> uint32_t {
        if (!b.grouped) return kUngrouped;
        for (const uint32_t lid : b.ids)
            if (!std::binary_search(a.ids.begin(), a.ids.end(), lid) && reaches(a, lid)) return lid;
        for (const uint32_t lid : a.ids)
            if (!std::binary_search(b.ids.begin(), b.ids.end(), lid) && reaches(b, lid)) return lid;
        return kNoConflict;
    };

    std::map<std::string, std::vector<Group*>> byKey;
    size_t before = 0, after = 0, refused = 0;
    std::map<std::string, size_t> blame;
    for (auto& [key, bins] : groups)
        for (auto& g : bins) if (!g.mergeKey.empty()) { byKey[g.mergeKey].push_back(&g); ++before; }
    for (auto& [key, list] : byKey) {
        std::stable_sort(list.begin(), list.end(), [](const Group* a, const Group* b) { return a->sources.size() > b->sources.size(); });
        std::vector<std::vector<FastLit>> fast(list.size());
        for (size_t i = 0; i < list.size(); ++i) {
            fast[i].reserve(list[i]->sources.size());
            for (const auto& s : list[i]->sources) {
                FastLit fl;
                fl.grouped = s.lit.grouped;
                fl.cx = s.lit.center.x; fl.cy = s.lit.center.y; fl.cz = s.lit.center.z; fl.radius = s.lit.radius;
                fl.ids.reserve(s.lit.lights.size());
                for (const auto& name : s.lit.lights) fl.ids.push_back(intern(name));
                std::sort(fl.ids.begin(), fl.ids.end());
                fast[i].push_back(std::move(fl));
            }
        }
        for (size_t i = 0; i < list.size(); ++i) {
            auto& into = *list[i];
            if (into.sources.empty()) continue;
            for (size_t j = i + 1; j < list.size(); ++j) {
                auto& from = *list[j];
                if (from.sources.empty() || into.vertices + from.vertices > 65535 || into.triangles + from.triangles > 65535) continue;
                uint32_t conflict = kNoConflict;
                for (const auto& s : fast[j]) {
                    for (const auto& t : fast[i]) if ((conflict = conflictId(s, t)) != kNoConflict) break;
                    if (conflict != kNoConflict) break;
                }
                if (conflict != kNoConflict) {
                    ++refused;
                    ++blame[conflict == kUngrouped ? std::string() : idToName[conflict]];
                    continue;
                }
                for (auto& s : from.sources) into.sources.push_back(std::move(s));
                for (auto& fl : fast[j]) fast[i].push_back(std::move(fl));
                into.vertices += from.vertices; into.triangles += from.triangles;
                from.sources.clear(); fast[j].clear(); from.vertices = from.triangles = 0;
            }
        }
        for (const auto* g : list) after += !g->sources.empty();
    }
    std::vector<std::pair<size_t, std::string>> top;
    for (const auto& [light, count] : blame) top.emplace_back(count, light);
    std::sort(top.rbegin(), top.rend());
    json lights = json::array();
    for (size_t k = 0; k < top.size() && k < 8; ++k) lights.push_back({top[k].second, top[k].first});
    return {{"bins", before}, {"after_merging", after}, {"refused_merges", refused}, {"top_lights", lights}};
}

// Optional light budget. Skyrim SE 1.5.97 adds a light to a geometry when the light's sphere touches
// the geometry's world bound (|light - centre| - radius < light radius, BSLight 0x131D000), keeps
// lights in attach order (0x1310A30), and shades only the first seven of them in its single lighting
// pass (BSLightingShaderProperty::GetRenderPasses 0x12C6200 clamps the technique to min(n - 1, 7)).
// A merged chunk's bound is larger than any source's, so it touches more lights, and past seven the
// engine drops lights that do reach its geometry. Scene "light_budget" B with "lights" [[x, y, z, r]]
// (world space, radius = base + XRDS) keeps every chunk at B lights or fewer, which leaves 7 - B
// slots for torches and spells. Lights that touch only the bound add nothing: attenuation is zero
// at the radius.
struct LightBudget {
    int budget = -1;
    std::vector<std::array<double, 4>> spheres;
    size_t count(const BoundingSphere& local, const Vector3& origin) const {
        const double cx = double(local.center.x) + origin.x, cy = double(local.center.y) + origin.y,
                     cz = double(local.center.z) + origin.z;
        size_t n = 0;
        for (const auto& l : spheres) {
            const double dx = l[0] - cx, dy = l[1] - cy, dz = l[2] - cz;
            if (std::sqrt(dx * dx + dy * dy + dz * dz) - local.radius < l[3]) ++n;
        }
        return n;
    }
};

// The bound the bake stores for a group (relative to its origin): the same vertex positions in the
// same order, nifly's Miniball, then the same growth to the farthest vertex.
static BoundingSphere groupBound(const Group& group, bool exterior) {
    std::vector<Vector3> points;
    points.reserve(group.vertices);
    for (const auto& source : group.sources)
        for (const auto& input : source.shape->vertData) {
            Vector3 v = input.vert;
            if (!exterior) v = source.world.ApplyTransform(v) - group.origin;
            else v = source.placement.rotation * (source.toRoot.ApplyTransform(v) * source.placement.scale)
                    + (source.placement.translation - group.origin);
            points.push_back(v);
        }
    BoundingSphere bounds(points);
    float reach = 0.f;
    for (const auto& p : points) reach = std::max(reach, (p - bounds.center).length());
    if (!(reach <= bounds.radius + 0.05f)) bounds.radius = reach * 1.0001f + 0.01f;
    return bounds;
}

// Splits a group whose bound touches more than `budget` lights. Greedy sweep: along each axis, sources
// are ordered by their bound centres and the longest prefix that fits is found by binary search; the
// longest prefix over the three axes becomes a part (a prefix of one source stays original; the
// caller skips singletons) and the rest is split again. A prefix is only taken after its bound was
// counted, so every part keeps the budget. Fewer parts than halving (simulated -9% to -12% draws in
// Bleak Falls Barrow and Bthardamz).
static void splitByLights(Group group, bool exterior, const LightBudget& lights, std::vector<Group>& out, size_t& splits) {
    const auto fits = [&](const Group& g) {
        return g.sources.size() < 2 || lights.count(groupBound(g, exterior), g.origin) <= size_t(lights.budget);
    };
    if (lights.budget < 0 || fits(group)) {
        out.push_back(std::move(group));
        return;
    }
    ++splits;
    const size_t n = group.sources.size();
    std::vector<Vector3> centres;
    for (const auto& s : group.sources) centres.push_back(s.world.ApplyTransform(s.shape->GetBounds().center));
    const auto part = [&](const std::vector<size_t>& order, size_t begin, size_t end) {
        Group g;
        g.origin = group.origin; g.fade = group.fade; g.lightSplit = true;
        for (size_t k = begin; k < end; ++k) {
            const auto& s = group.sources[order[k]];
            g.vertices += s.shape->GetNumVertices();
            g.triangles += s.shape->GetNumTriangles();
            g.sources.push_back(s);
        }
        return g;
    };
    size_t bestLength = 0;
    std::vector<size_t> bestOrder;
    for (int axis = 0; axis < 3; ++axis) {
        std::vector<size_t> order(n);
        for (size_t i = 0; i < n; ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return centres[a][axis] < centres[b][axis]; });
        size_t lo = 1, hi = n - 1;  // the whole group does not fit
        while (lo < hi) {
            const size_t mid = (lo + hi + 1) / 2;
            if (fits(part(order, 0, mid))) lo = mid;
            else hi = mid - 1;
        }
        if (lo > bestLength) { bestLength = lo; bestOrder = std::move(order); }
    }
    out.push_back(part(bestOrder, 0, bestLength));
    splitByLights(part(bestOrder, bestLength, n), exterior, lights, out, splits);
}

// Triangle order for the GPU's post-transform vertex cache: Tom Forsyth, "Linear-Speed Vertex Cache Optimisation" (2006),
// with its usual constants (cache 32). Only the order of whole triangles changes, each triangle keeps its winding, and
// vertices are untouched. Vanilla Skyrim meshes and so the merged chunks are not ordered for it: on vanilla dungeon and
// architecture meshes a 32-entry FIFO transforms each vertex 1.25 times, 1.02 times after this (19% fewer vertex shader
// runs).
static std::vector<Triangle> vertexCacheOrder(const std::vector<Triangle>& input, size_t vertexCount) {
    constexpr int kCache = 32;
    constexpr float kDecay = 1.5f, kLastTriangle = 0.75f, kValenceScale = 2.f, kValencePower = 0.5f;
    const size_t count = input.size();
    if (count < 2 || vertexCount == 0) return input;
    std::array<float, kCache> positionScore{};
    for (int i = 0; i < kCache; ++i)
        positionScore[i] = i < 3 ? kLastTriangle : std::pow(1.f - float(i - 3) / float(kCache - 3), kDecay);
    std::vector<uint32_t> offset(vertexCount + 1, 0), remaining(vertexCount, 0);
    for (const auto& t : input) { ++remaining[t.p1]; ++remaining[t.p2]; ++remaining[t.p3]; }
    for (size_t v = 0; v < vertexCount; ++v) offset[v + 1] = offset[v] + remaining[v];
    std::vector<uint32_t> adjacency(offset[vertexCount]), fill(offset.begin(), offset.end() - 1);
    for (uint32_t i = 0; i < count; ++i) for (const auto v : {input[i].p1, input[i].p2, input[i].p3}) adjacency[fill[v]++] = i;
    std::vector<int> position(vertexCount, -1);
    const auto score = [&](size_t v) {
        if (remaining[v] == 0) return -1.f;
        return (position[v] >= 0 ? positionScore[position[v]] : 0.f) + kValenceScale * std::pow(float(remaining[v]), -kValencePower);
    };
    std::vector<float> vertexScore(vertexCount), triangleScore(count);
    for (size_t v = 0; v < vertexCount; ++v) vertexScore[v] = score(v);
    for (size_t i = 0; i < count; ++i) triangleScore[i] = vertexScore[input[i].p1] + vertexScore[input[i].p2] + vertexScore[input[i].p3];
    std::vector<char> added(count, 0);
    std::vector<uint16_t> cache, next;
    std::vector<Triangle> out;
    out.reserve(count);
    size_t scan = 0;
    int64_t best = -1;
    while (out.size() < count) {
        if (best < 0) {  // nothing in the cache to continue from: advance cursor in O(1) amortized
            while (scan < count && added[scan]) ++scan;
            best = int64_t(scan);
        }
        const auto& t = input[size_t(best)];
        added[size_t(best)] = 1;
        out.push_back(t);
        next.clear();
        for (const auto v : {t.p1, t.p2, t.p3})
            if (std::find(next.begin(), next.end(), v) == next.end()) next.push_back(v);
        for (const auto v : {t.p1, t.p2, t.p3}) {
            --remaining[v];
            auto* list = adjacency.data() + offset[v];
            const uint32_t n = remaining[v] + 1;
            for (uint32_t k = 0; k < n; ++k) if (list[k] == uint32_t(best)) { list[k] = list[n - 1]; break; }
        }
        for (const auto v : cache) if (v != t.p1 && v != t.p2 && v != t.p3) next.push_back(v);
        for (size_t i = kCache; i < next.size(); ++i) position[next[i]] = -1;  // evicted
        if (next.size() > size_t(kCache)) next.resize(kCache);
        for (size_t i = 0; i < next.size(); ++i) position[next[i]] = int(i);
        const auto rescore = [&](uint16_t v) {
            const float updated = score(v), diff = updated - vertexScore[v];
            vertexScore[v] = updated;
            for (uint32_t k = 0; k < remaining[v]; ++k) triangleScore[adjacency[offset[v] + k]] += diff;
        };
        for (const auto v : cache) if (position[v] < 0) rescore(v);
        for (const auto v : next) rescore(v);
        cache.swap(next);
        best = -1;
        float top = -1e30f;
        for (const auto v : cache)
            for (uint32_t k = 0; k < remaining[v]; ++k) {
                const uint32_t i = adjacency[offset[v] + k];
                if (triangleScore[i] > top) { top = triangleScore[i]; best = int64_t(i); }
            }
    }
    return out;
}

static json bake(const json& scene, const fs::path& output, const std::function<void()>& yield = {}) {
    const bool exterior = exteriorScene(scene);
    mergeableShaderTypes = {0};
    if (scene.contains("shader_types")) {
        mergeableShaderTypes.clear();
        for (const auto& t : scene.at("shader_types")) {
            const auto type = t.get<uint32_t>();
            require(type <= 3 || type == 11, "Shader type not allowed to merge");
            mergeableShaderTypes.insert(type);
        }
        require(mergeableShaderTypes.count(0), "Shader types must include the plain lighting shader");
    }
    mergeEffects = scene.value("effect_shaders", false);
    // 0 (the default) keeps shapes below the local map's radius in the chunks of their material (drawn on the map once merged).
    const float localMapMinRadius = scene.value("local_map_min_radius", 0.f);
    require(std::isfinite(localMapMinRadius) && localMapMinRadius >= 0, "Invalid local map radius");
    const float chunkSize = scene.at("chunk_size");
    require(std::isfinite(chunkSize) && chunkSize >= 128 && chunkSize <= 4096, "Invalid chunk size");
    const bool vertexCache = scene.value("vertex_cache", false);
    LightSpheres groupLights;
    if (scene.contains("group_lights")) {
        require(scene.at("group_lights").is_object(), "Invalid group lights");
        for (const auto& [name, sphere] : scene.at("group_lights").items()) {
            require(sphere.is_array() && sphere.size() == 4, "Invalid group lights");
            std::array<double, 4> s{};
            for (int i = 0; i < 4; ++i) { require(sphere[i].is_number(), "Invalid group lights"); s[i] = sphere[i].get<double>(); }
            require(std::isfinite(s[0]) && std::isfinite(s[1]) && std::isfinite(s[2]) && std::isfinite(s[3]) && s[3] >= 0, "Invalid group lights");
            groupLights.emplace(name, s);
        }
    }
    std::map<std::string, std::unique_ptr<NifFile>> models;
    std::map<std::string, size_t> skipped;
    for (auto it = scene.at("assets").begin(); it != scene.at("assets").end(); ++it) {
        const fs::path file = pathOf(it.value().at("file").get<std::string>());
        require(fs::file_size(file) == it.value().at("bytes").get<uint64_t>() && hashFile(file) == it.value().at("hash").get<std::string>(), "Source asset changed during generation");
        auto nif = std::make_unique<NifFile>();
        // A damaged mesh is left out, never fatal: nifly can throw (an absurd count asks for more memory than exists) as
        // well as report failure, and the bake runs inside the game.
        bool loaded = false;
        try { loaded = nif->Load(file) == 0 && nif->IsValid() && !nif->HasUnknown() && nif->GetHeader().GetVersion().IsSSE(); }
        catch (const std::exception&) { loaded = false; }
        if (!loaded) { ++skipped["unsupported_nif"]; continue; }
        auto root = nif->GetRootNode();
        if (!root || !root->transform.IsNearlyEqualTo(MatTransform{})) { ++skipped["non_identity_root"]; continue; }
        models[it.key()] = std::move(nif);
        if (yield) yield();
    }
    std::map<std::string, PreparedModel> preparedModels;
    for (auto& [name, nif] : models) {
        preparedModels.emplace(name, analyzeModel(*nif, nullptr, exterior));
        if (yield) yield();
    }
    // One private, swapped copy of a model per distinct alternate texture list (references of different bases can
    // share a model with different swaps).
    std::map<std::string, TextureSwaps> swapped;
    std::map<std::string, PreparedModel> preparedSwapped;

    std::map<std::string, std::vector<Group>> groups;
    size_t allShapes = 0;
    for (const auto& ref : scene.at("references")) {
        auto it = preparedModels.find(ref.at("model").get<std::string>());
        if (it == preparedModels.end()) continue;
        const PreparedModel* model = &it->second;
        if (ref.contains("alternate_textures")) {
            const auto key = it->first + '\n' + ref.at("alternate_textures").dump();
            auto pvar = preparedSwapped.find(key);
            if (pvar == preparedSwapped.end()) {
                const auto& asset = scene.at("assets").at(it->first);
                const fs::path file = pathOf(asset.at("file").get<std::string>());
                require(hashFile(file) == asset.at("hash").get<std::string>(), "Source asset changed during generation");
                auto [sit, _] = swapped.emplace(key, applyTextureSwaps(file, ref.at("alternate_textures")));
                pvar = preparedSwapped.emplace(key, analyzeModel(*sit->second.nif, &sit->second, exterior)).first;
                if (yield) yield();
            }
            model = &pvar->second;
        }
        // Sources of one chunk share an enable parent and its flags, so the chunk follows one enable state.
        std::string parentKey;
        if (ref.contains("enable_parent")) {
            const auto& parent = ref.at("enable_parent");
            require(parent.is_object() && parent.contains("ref") && parent.at("opposite").is_boolean()
                && (!parent.contains("pop_in") || parent.at("pop_in").is_boolean()) && parent.size() <= 3, "Invalid enable parent");
            parentKey = ":parent=" + formKey(parent.at("ref")) + (parent.at("opposite").get<bool>() ? ":opposite" : ":same")
                + (parent.value("pop_in", false) ? ":pop_in" : "");
        }
        const auto placement = referenceTransform(ref);
        const bool refLocalMapHidden = ref.value("hidden_on_local_map", false);
        const std::string refRoomSuffix = ref.contains("room_group") ? (":room=" + ref.at("room_group").get<std::string>()) : std::string();
        const json* refLightGroups = ref.contains("light_groups") ? &ref.at("light_groups") : nullptr;
        if (refLightGroups) require(refLightGroups->is_object(), "Invalid light groups");
        const std::string fade = exterior
            ? (double(model->boundRadius) * ref.at("scale").get<double>() < kSmallObjectRadius ? "small" : "large")
            : std::string();

        for (const auto& ps : model->shapes) {
            ++allShapes;
            if (!ps.skipReason.empty()) { ++skipped[ps.skipReason]; continue; }
            try {
                const auto world = placement.ComposeTransforms(ps.toRoot);
                require(sane(world), "invalid_world_transform");
                std::array<int, 3> grid{};
                const auto center = world.ApplyTransform(ps.bounds.center);
                for (int axis = 0; axis < 3; ++axis) grid[axis] = static_cast<int>(std::floor(center[axis] / chunkSize));
                std::string groupKey = ps.key + ':' + std::to_string(grid[0]) + ',' + std::to_string(grid[1]) + ',' + std::to_string(grid[2]);
                if (!refRoomSuffix.empty()) groupKey += refRoomSuffix;
                ShapeLights lit;
                if (refLightGroups || !groupLights.empty()) {
                    if (refLightGroups) {
                        if (const auto found = refLightGroups->find(ps.joinedPath); found != refLightGroups->end()) {
                            require(found->is_array(), "Invalid light groups");
                            for (const auto& light : *found) { require(light.is_string(), "Invalid light groups"); lit.lights.insert(light.get<std::string>()); }
                        }
                    }
                    lit.grouped = true;
                    lit.center = center;
                    lit.radius = ps.bounds.radius * world.scale;
                }
                groupKey += parentKey;
                const bool localMapHidden = refLocalMapHidden || ps.bounds.radius < localMapMinRadius;
                if (localMapHidden) groupKey += ":local_map_hidden";
                if (exterior) groupKey += ":fade=" + fade;
                const std::string mergeKey = lit.grouped ? groupKey : std::string();
                if (lit.grouped) {
                    groupKey += ":lights=";
                    for (const auto& light : lit.lights) groupKey += light + ',';
                }
                auto& bins = groups[groupKey];
                const auto verts = ps.shape->GetNumVertices();
                const auto tris = ps.shape->GetNumTriangles();
                if (bins.empty() || bins.back().vertices + verts > 65535 || bins.back().triangles + tris > 65535) {
                    Group group;
                    group.origin = {grid[0] * chunkSize, grid[1] * chunkSize, grid[2] * chunkSize};
                    group.fade = fade;
                    group.mergeKey = mergeKey;
                    bins.push_back(std::move(group));
                }
                auto& group = bins.back();
                group.sources.push_back({model->nif, &ps, ps.shape, &ref, world, placement, ps.toRoot, ps.swap, std::move(lit), localMapHidden});
                group.vertices += verts; group.triangles += tris;
            } catch (const std::runtime_error& e) { ++skipped[e.what()]; }
        }
    }
    const json lightGrouping = groupLights.empty() ? json() : mergeLightGroups(groups, groupLights);

    LightBudget lights;
    if (scene.contains("light_budget")) {
        lights.budget = scene.at("light_budget").get<int>();
        require(lights.budget >= 0 && lights.budget <= 16, "Invalid light budget");
        for (const auto& l : scene.at("lights")) {
            require(l.is_array() && l.size() == 4, "Invalid light sphere");
            const std::array<double, 4> sphere{l[0].get<double>(), l[1].get<double>(), l[2].get<double>(), l[3].get<double>()};
            require(std::isfinite(sphere[0]) && std::isfinite(sphere[1]) && std::isfinite(sphere[2]) && std::isfinite(sphere[3])
                && sphere[3] >= 0, "Invalid light sphere");
            lights.spheres.push_back(sphere);
        }
    } else require(!scene.contains("lights"), "Lights without a light budget");
    // Without a budget the groups and their order are exactly the bins' (outputs stay byte-identical).
    std::vector<Group> finalGroups;
    size_t lightSplits = 0;
    for (auto& [key, bins] : groups)
        for (auto& group : bins) if (!group.sources.empty()) splitByLights(std::move(group), exterior, lights, finalGroups, lightSplits);

    auto manifest = scene;
    manifest.erase("references"); manifest.erase("assets"); manifest.erase("lights"); manifest.erase("group_lights");
    if (lights.budget >= 0)
        manifest["light_budget"] = {{"budget", lights.budget}, {"lights", lights.spheres.size()},
            {"rule", "chunk world bound touches light sphere (radius = base + XRDS); at most budget per chunk"}};
    manifest["chunks"] = json::array();
    std::map<size_t, size_t> chunkLightHistogram;
    size_t covered = 0, totalVertices = 0, totalBytes = 0, grownBounds = 0, swappedShapes = 0, parentedChunks = 0;
    size_t looseKeyJoins = 0, localMapHiddenChunks = 0;
    std::map<std::string, size_t> fadeChunks{{"small", 0}, {"large", 0}}, fadeShapes{{"small", 0}, {"large", 0}};
    const std::string cellHex = cellStem(scene.at("cell"));
    fs::create_directories(output / "meshes/Precombined/Skyrim");
    fs::create_directories(output / "SKSE/Plugins/Precombines");
    for (auto& group : finalGroups) {
        if (group.sources.size() < 2) { ++skipped[group.lightSplit ? "light_budget_singleton" : "singleton"]; continue; }
        auto& first = group.sources.front();
        NifFile combined; combined.Create(first.nif->GetHeader().GetVersion());
        // Exterior chunks get a BSFadeNode root so the engine fades each chunk by its own bound.
        if (exterior) combined.GetHeader().ReplaceBlock(0, std::make_unique<BSFadeNode>());
        combined.GetRootNode()->name.get() = "SkyrimPrecombines";
        auto* result = dynamic_cast<BSTriShape*>(combined.CloneShape(first.shape, "Precombined", first.nif));
        require(result, "CloneShape failed");
        combined.GetRootNode()->childRefs.Clear();
        combined.GetRootNode()->childRefs.AddBlockRef(combined.GetBlockID(result));
        combined.DeleteUnreferencedBlocks();
        keepReachable(combined);
        result->transform.Clear(); result->SetFullPrecision(true);
        // Hide_On_Local_Map (shader flags 2, bit 18; CommonLibSSE kHideOnLocalMap): the local map draws no source of this
        // group (it is part of the group key). Effect shaders never draw on it anyway; the flag does no harm there.
        if (first.localMapHidden) {
            auto* chunkShader = dynamic_cast<BSShaderProperty*>(combined.GetShader(result));
            require(chunkShader, "Chunk shader missing");
            chunkShader->shaderFlags2 |= 1u << 18;
            ++localMapHiddenChunks;
        }
        for (const auto& source : group.sources) looseKeyJoins += source.prepared->strictKey != first.prepared->strictKey;
        std::vector<BSVertexData> vertices;
        std::vector<Vector3> normals, tangents, bitangents;
        std::vector<Triangle> triangles;
        vertices.reserve(group.vertices);
        normals.reserve(group.vertices);
        tangents.reserve(group.vertices);
        bitangents.reserve(group.vertices);
        triangles.reserve(group.triangles);
        json sources = json::array();
        for (auto& source : group.sources) {
            const auto& input = source.shape->vertData;
            source.prepared->EnsureUnpacked();
            const auto& ns = source.prepared->ns;
            const auto& ts = source.prepared->ts;
            const auto& bs = source.prepared->bs;
            const size_t base = vertices.size();
            require(ns.size() == input.size() && ts.size() == input.size() && bs.size() == input.size(), "Malformed tangent basis");
            for (size_t i = 0; i < input.size(); ++i) {
                auto v = input[i];
                if (!exterior) v.vert = source.world.ApplyTransform(v.vert) - group.origin;
                // Exterior coordinates reach about 250,000 units, where a float step is 1/64. Subtract
                // the chunk origin from the reference position first, so no sum is rounded at that size.
                else v.vert = source.placement.rotation * (source.toRoot.ApplyTransform(v.vert) * source.placement.scale)
                        + (source.placement.translation - group.origin);
                require(std::isfinite(v.vert.x) && std::isfinite(v.vert.y) && std::isfinite(v.vert.z), "Nonfinite vertex");
                vertices.push_back(v);
                normals.push_back(unitVector(source.world.rotation * ns[i]));
                tangents.push_back(unitVector(source.world.rotation * ts[i]));
                bitangents.push_back(unitVector(source.world.rotation * bs[i]));
            }
            for (const auto& tri : source.shape->triangles) {
                require(tri.p1 < input.size() && tri.p2 < input.size() && tri.p3 < input.size(), "Invalid source index");
                triangles.emplace_back(static_cast<uint16_t>(base + tri.p1), static_cast<uint16_t>(base + tri.p2), static_cast<uint16_t>(base + tri.p3));
            }
            auto record = *source.reference;
            record.erase("light_groups");
            record["path"] = source.prepared->path; record["world"] = transformJson(source.world);
            if (source.swap >= 0) { record["texture_swap"] = source.swap; ++swappedShapes; }
            record["vertices"] = input.size(); record["triangles"] = source.shape->triangles.size();
            const auto& modelName = record.at("model").get_ref<const std::string&>();
            const auto& asset = scene.at("assets").at(modelName);
            record["mesh_hash"] = asset.at("hash"); record["mesh_bytes"] = asset.at("bytes");
            if (exterior) record["model_bound_radius"] = preparedModels.at(modelName).boundRadius;
            sources.push_back(std::move(record));
        }
        if (vertexCache) triangles = vertexCacheOrder(triangles, vertices.size());
        result->SetVertexData(vertices); result->SetTriangles(triangles);
        result->SetNormals(normals); result->SetTangentData(tangents); result->SetBitangentData(bitangents);
        // Optimize & sort blocks once, then check/grow the bound before a single Save(keep) call (avoids reload+resave).
        combined.Optimize();
        combined.PrettySortBlocks();
        {
            auto bounds = result->GetBounds();
            float reach = 0.f;
            for (const auto& v : vertices) reach = std::max(reach, (v.vert - bounds.center).length());
            if (!(reach <= bounds.radius + 0.05f)) {
                bounds.radius = reach * 1.0001f + 0.01f;
                result->SetBounds(bounds);
                ++grownBounds;
            }
        }
        const std::string mesh = "Precombined/Skyrim/" + cellHex + '_' + std::to_string(manifest["chunks"].size()) + ".nif";
        const auto file = output / "meshes" / mesh;
        std::string data;
        {
            NifSaveOptions keep;
            keep.optimize = false;
            keep.sortBlocks = false;
            std::ostringstream out(std::ios::binary);
            require(combined.Save(out, keep) == 0 && bool(out), "Cannot save chunk " + utf8(file));
            data = std::move(out).str();
        }
        // Every output must round-trip through a separate NIF read before it is activated.
        NifFile check;
        {
            std::istringstream in(data, std::ios::binary);
            require(check.Load(in) == 0, "Output failed round-trip");
        }
        const auto shapes = check.GetShapes();
        require(check.IsValid() && shapes.size() == 1, "Output failed round-trip");
        require(onlyChunkBlocks(check), "Output holds blocks other than the chunk's");
        auto* verified = dynamic_cast<BSTriShape*>(shapes[0]);
        require(verified && verified->IsFullPrecision() && verified->GetNumVertices() == vertices.size() && verified->GetNumTriangles() == triangles.size(), "Output lost geometry or precision");
        const auto stored = verified->GetBounds();
        for (size_t i = 0; i < vertices.size(); ++i) {
            require((verified->vertData[i].vert - vertices[i].vert).length() < 0.001f, "Output vertex precision mismatch");
            require((verified->vertData[i].vert - stored.center).length() <= stored.radius + 0.1f, "Stored bound excludes a vertex");
        }
        {
            std::ofstream out(file, std::ios::binary);
            out.write(data.data(), std::streamsize(data.size()));
            out.close();
            require(bool(out), "Cannot save chunk " + utf8(file));
        }
        covered += group.sources.size(); totalVertices += vertices.size(); totalBytes += data.size();
        // The vertices' box in the shape's own space, each half-extent at least 1 unit (no flat axis): the runtime can cull a
        // chunk by it, where the sphere around pieces spread over a whole chunk cell reaches far past them.
        Vector3 boxMin = vertices.front().vert, boxMax = vertices.front().vert;
        for (const auto& v : vertices) {
            boxMin.x = std::min(boxMin.x, v.vert.x); boxMin.y = std::min(boxMin.y, v.vert.y); boxMin.z = std::min(boxMin.z, v.vert.z);
            boxMax.x = std::max(boxMax.x, v.vert.x); boxMax.y = std::max(boxMax.y, v.vert.y); boxMax.z = std::max(boxMax.z, v.vert.z);
        }
        for (float Vector3::*axis : {&Vector3::x, &Vector3::y, &Vector3::z}) {
            const float middle = (boxMin.*axis + boxMax.*axis) * 0.5f, half = std::max((boxMax.*axis - boxMin.*axis) * 0.5f + 0.01f, 1.f);
            boxMin.*axis = middle - half; boxMax.*axis = middle + half;
        }
        json chunk = {{"mesh", mesh}, {"mesh_bytes", data.size()}, {"mesh_hash", hashBytes(data)},
            {"origin", vec(group.origin)}, {"box", {{"min", vec(boxMin)}, {"max", vec(boxMax)}}},
            {"vertices", vertices.size()}, {"triangles", triangles.size()}, {"sources", std::move(sources)}};
        if (lights.budget >= 0) {
            // Counted again from the bound the engine will read; the split used the same computation.
            const size_t lit = lights.count(stored, group.origin);
            require(lit <= size_t(lights.budget), "Stored chunk bound exceeds the light budget");
            chunk["lights"] = lit;
            ++chunkLightHistogram[lit];
        }
        if (exterior) {
            chunk["fade_class"] = group.fade;
            ++fadeChunks.at(group.fade); fadeShapes.at(group.fade) += group.sources.size();
        }
        parentedChunks += first.reference->contains("enable_parent");
        manifest["chunks"].push_back(std::move(chunk));
        if (yield) yield();
    }
    const size_t chunks = manifest["chunks"].size();
    // An exterior cell without merges is reported (and skipped by the caller), not an error. An interior one names why its
    // shapes were left out after the fixed prefix callers look for, as the report's shape_skips do when there are chunks.
    if (!chunks && !exterior) {
        std::string reasons;
        for (const auto& [why, count] : skipped) reasons += (reasons.empty() ? "" : ", ") + why + " " + std::to_string(count);
        throw std::runtime_error("No eligible merges in this cell" + (reasons.empty() ? std::string() : " (shapes left out: " + reasons + ")"));
    }
    json report = {{"cell", scene.at("editor_id")}, {"cell_form_id", cellHex}, {"eligible_references", scene.at("references").size()},
        {"examined_shapes", allShapes}, {"covered_shapes", covered}, {"chunks", chunks}, {"draws_saved_if_all_chunks_accepted", covered - chunks},
        {"covered_shape_reduction", chunks ? double(covered) / chunks : 0.0}, {"vertices", totalVertices}, {"mesh_bytes", totalBytes},
        {"shape_skips", skipped}, {"record_skips", scene.at("record_skips")},
        {"note", "Offline counts, not measured draw calls. Runtime room, source and fade checks can reject chunks."}};
    if(scene.contains("room_grouping")) report["room_grouping"]=scene.at("room_grouping");
    if (!lightGrouping.is_null()) report["light_groups"] = lightGrouping;
    if (grownBounds) report["grown_bounds"] = grownBounds;  // chunks whose nifly sphere missed vertices
    // Covered shapes whose output-version-2 key (raw texture spelling, every node flag) differs from their chunk's first
    // source: what the looser key added. And the chunks built from references hidden from the local map.
    if (looseKeyJoins) report["loose_key_joins"] = looseKeyJoins;
    if (localMapHiddenChunks) report["local_map_hidden_chunks"] = localMapHiddenChunks;
    // Load-order scenes and expansions only (absent from older reports).
    if (swappedShapes) report["covered_shapes_with_texture_swaps"] = swappedShapes;
    if (parentedChunks) report["chunks_with_enable_parent"] = parentedChunks;
    for (const char* field : {"expansions", "override_audit"})
        if (scene.contains(field)) report[field] = scene.at(field);
    if (lights.budget >= 0) {
        json histogram = json::object();
        for (const auto& [lit, count] : chunkLightHistogram) histogram[std::to_string(lit)] = count;
        report["light_budget"] = {{"budget", lights.budget}, {"lights", lights.spheres.size()}, {"split_bins", lightSplits},
            {"singletons", skipped.count("light_budget_singleton") ? skipped.at("light_budget_singleton") : 0},
            {"chunk_light_histogram", histogram}};
    }
    if (exterior) {
        report["interior"] = false; report["worldspace"] = scene.at("worldspace"); report["grid"] = scene.at("grid");
        report["small_object_radius"] = kSmallObjectRadius;
        report["chunks_by_fade_class"] = fadeChunks; report["covered_shapes_by_fade_class"] = fadeShapes;
    }
    if (chunks) {
        std::ofstream manifestOut(output / "SKSE/Plugins/Precombines" / (cellHex + ".json"));
        manifestOut << manifest.dump(2); require(bool(manifestOut), "Manifest write failed");
    }
    std::ofstream reportOut(output / "generation-report.json"); reportOut << report.dump(2); require(bool(reportOut), "Report write failed");
    return report;
}

// Exterior (schema 2) scenes: BSFadeNode roots, whole-model fade classes, vertex precision far
// from the world origin, cells without merges, and malformed exterior scenes.
static void exteriorSelfTest(const fs::path& dir) {
    const std::vector<Vector3> vertices{{0,0,0},{2,0,0},{0,2,0}}, normals(3,Vector3{0,0,1});
    const std::vector<Vector2> uv{{0,0},{1,0},{0,1}};
    const std::vector<Triangle> triangles{{0,1,2}};
    const auto model=[&](const fs::path& file,const std::vector<std::pair<std::string,Vector3>>& shapes){
        NifFile nif; nif.Create(NiVersion::getSSE());
        for(const auto& [name,offset]:shapes){
            auto* shape=dynamic_cast<BSTriShape*>(nif.CreateShapeFromData(name,&vertices,&triangles,&uv,&normals));
            require(shape,"Exterior fixture shape missing");
            shape->SetTangents(true); shape->CalcTangentSpace(); shape->UpdateBounds();
            shape->transform.translation=offset;
        }
        require(nif.Save(file)==0,"Exterior fixture save failed");
        return json{{"file",utf8(file)},{"bytes",fs::file_size(file)},{"hash",hashFile(file)}};
    };
    // Each triangle's own bound radius is ~1.41; the whole two-shape model's is 150+sqrt(2).
    json scene={{"schema",2},{"plugin","Skyrim.esm"},{"interior",false},{"cell",0x42246u},{"editor_id","FixtureExterior"},
        {"worldspace",{{"form_id",0x16bb4u},{"editor_id","FixtureWorld"}}},{"grid",{41,-25}},{"chunk_size",2048},
        {"record_skips",json::object()},{"references",json::array()},
        {"assets",{{"pair.nif",model(dir/"pair.nif",{{"A",{0,0,0}},{"B",{300,0,0}}})},{"single.nif",model(dir/"single.nif",{{"A",{0,0,0}}})}}}};
    // Near Riften's real coordinates, where one float step is 1/64 unit. Scale 0.5 makes the same model small.
    const float scales[]{1.f,1.f,0.5f,0.5f};
    for(uint32_t i=0;i<4;++i) scene["references"].push_back({{"ref",0x300u+i},{"base",50u},{"model","pair.nif"},
        {"position",{169000.5f+20*i,-101000.25f,100.f}},{"rotation",{0.f,0.f,0.3f*i}},{"scale",scales[i]}});
    const auto report=bake(scene,dir/"exterior");
    require(report.at("chunks")==2 && report.at("covered_shapes")==8 && report.at("chunks_by_fade_class")==json{{"large",1},{"small",1}}
        && report.at("covered_shapes_by_fade_class")==json{{"large",4},{"small",4}} && report.at("interior")==false
        && report.at("grid")==scene.at("grid") && report.at("worldspace")==scene.at("worldspace"),"Exterior fixture did not split by whole-model fade class");
    std::ifstream in(dir/"exterior/SKSE/Plugins/Precombines/00042246.json");
    const auto manifest=json::parse(in);
    require(manifest.at("schema")==2 && manifest.at("interior")==false && manifest.at("worldspace")==scene.at("worldspace")
        && manifest.at("grid")==scene.at("grid") && manifest.at("chunks").size()==2,"Exterior manifest header wrong");
    for(const auto& chunk:manifest.at("chunks")){
        const bool small=chunk.at("fade_class")=="small";
        require(small || chunk.at("fade_class")=="large","Exterior chunk without fade class");
        NifFile nif(dir/"exterior/meshes"/chunk.at("mesh").get<std::string>());
        require(nif.IsValid() && std::string(nif.GetRootNode()->GetBlockName())=="BSFadeNode" && nif.GetRootNode()->name.get()=="SkyrimPrecombines"
            && nif.GetHeader().GetNumBlocks()==4 && nif.GetRootNode()->childRefs.GetSize()==1,"Exterior chunk root is not a BSFadeNode");
        auto* merged=dynamic_cast<BSTriShape*>(nif.GetShapes().at(0));
        require(merged && merged->vertData.size()==3*chunk.at("sources").size(),"Exterior chunk layout changed");
        const auto origin=vec(chunk.at("origin"));
        size_t base=0;
        for(const auto& source:chunk.at("sources")){
            require(std::abs(source.at("model_bound_radius").get<double>()-151.41421)<0.01,"Fade class did not use the whole model bound");
            require((source.at("scale").get<double>()<1)==small,"Fade class does not follow bound radius x reference scale");
            // Expected positions in double precision, directly from the reference placement.
            const auto placement=referenceTransform(source);
            const double offset=source.at("path").at(0)=="B" ? 300 : 0;
            for(size_t k=0;k<3;++k) for(int axis=0;axis<3;++axis){
                const double local[3]{vertices[k].x+offset,vertices[k].y,vertices[k].z};
                double expected=double(placement.translation[axis])-origin[axis];
                for(int j=0;j<3;++j) expected+=double(placement.rotation[axis][j])*local[j]*double(placement.scale);
                require(std::abs(merged->vertData[base+k].vert[axis]-expected)<0.001,"Exterior vertex lost precision far from the origin");
            }
            base+=3;
        }
    }
    // A cell whose only shape is a singleton is reported with zero chunks and no manifest.
    auto lone=scene; lone["references"]=json::array();
    lone["references"].push_back({{"ref",0x310u},{"base",50u},{"model","single.nif"},{"position",{1000.f,1000.f,0.f}},{"rotation",{0.f,0.f,0.f}},{"scale",1.f}});
    const auto empty=bake(lone,dir/"exterior-empty");
    require(empty.at("chunks")==0 && empty.at("covered_shape_reduction")==0.0 && empty.at("shape_skips").at("singleton")==1
        && !fs::exists(dir/"exterior-empty/SKSE/Plugins/Precombines/00042246.json") && fs::is_empty(dir/"exterior-empty/meshes/Precombined/Skyrim"),
        "Exterior cell without merges was not reported cleanly");
    const std::vector<std::pair<std::string,json>> malformed{{"schema",1},{"interior",true},{"grid",json::array({41})},{"worldspace",json::object()}};
    for(const auto& [field,value]:malformed){
        auto bad=scene; bad[field]=value;
        std::string why; try{bake(bad,dir/("exterior-bad-"+field));}catch(const std::runtime_error& e){why=e.what();}
        require(why=="Unsupported scene schema or source" || why=="Invalid exterior worldspace or grid","Malformed exterior scene accepted: "+field);
    }
    auto noGrid=scene; noGrid.erase("grid");
    std::string why; try{bake(noGrid,dir/"exterior-no-grid");}catch(const std::runtime_error& e){why=e.what();}
    require(why=="Unsupported scene schema or source","Exterior scene without grid accepted");
}

// Load-order scenes: plugin-relative cells and file stems, enable-parent grouping and base alternate textures.
static void loadOrderSelfTest(const fs::path& dir) {
    const std::vector<Vector3> vertices{{0,0,0},{2,0,0},{0,2,0}}, normals(3,Vector3{0,0,1});
    const std::vector<Vector2> uv{{0,0},{1,0},{0,1}};
    const std::vector<Triangle> triangles{{0,1,2}};
    using Shapes=std::vector<std::pair<std::string,std::vector<std::string>>>;  // name, texture slots
    const auto model=[&](const fs::path& file,const Shapes& shapes,bool shareFirstMaterial=false){
        NifFile nif; nif.Create(NiVersion::getSSE());
        BSLightingShaderProperty* firstShader=nullptr;
        for(size_t i=0;i<shapes.size();++i){
            auto* shape=dynamic_cast<BSTriShape*>(nif.CreateShapeFromData(shapes[i].first,&vertices,&triangles,&uv,&normals));
            require(shape,"Load-order fixture shape missing");
            shape->SetTangents(true); shape->CalcTangentSpace(); shape->UpdateBounds();
            shape->transform.translation={float(10*i),0,0};
            auto* shader=dynamic_cast<BSLightingShaderProperty*>(nif.GetShader(shape));
            auto* set=nif.GetHeader().GetBlock(shader->textureSetRef);
            require(set && set->textures.size()==9,"Load-order fixture texture set");
            for(size_t t=0;t<shapes[i].second.size();++t) set->textures[uint32_t(t)].get()=shapes[i].second[t];
            if(i==0) firstShader=shader;
            else if(shareFirstMaterial) shape->ShaderPropertyRef()->index=nif.GetBlockID(firstShader);
        }
        require(nif.Save(file)==0,"Load-order fixture save failed");
        return json{{"file",utf8(file)},{"bytes",fs::file_size(file)},{"hash",hashFile(file)}};
    };
    const auto form=[](const char* plugin,uint32_t id){ return json{{"plugin",plugin},{"id",id}}; };
    const auto reference=[&](uint32_t id,const char* mesh,float x){
        return json{{"ref",form("Dragonborn.esm",id)},{"base",form("Dragonborn.esm",0x900)},{"model",mesh},
            {"position",{x,0.f,0.f}},{"rotation",{0.f,0.f,0.f}},{"scale",1.f}};
    };
    const Shapes rock{{"Rock:0",{"textures\\rock.dds","textures\\rock_n.dds"}},{"Rock:1",{"textures\\rock.dds","textures\\rock_n.dds"}}};
    json scene={{"schema",1},{"plugin","Dragonborn.esm"},{"interior",true},{"cell",form("Dragonborn.esm",0x17c1a)},
        {"editor_id","FixtureDragonborn"},{"chunk_size",2048},{"record_skips",json::object()},
        {"assets",{{"rock.nif",model(dir/"rock.nif",rock)}}},{"references",json::array()}};

    // Enable parents: two sources follow the parent, two the opposite state, two have none; each pair is one chunk.
    for(uint32_t i=0;i<6;++i){
        auto ref=reference(0x800+i,"rock.nif",100.f+30*i);
        if(i<4) ref["enable_parent"]={{"ref",i<2 ? json(0x1234) : form("Dawnguard.esm",0x2345)},{"opposite",i>=2},{"pop_in",false}};
        scene["references"].push_back(ref);
    }
    // One shape per reference, so every chunk is one pair of references.
    scene["assets"]["rock.nif"]=model(dir/"rock.nif",{rock[0]});
    const auto parents=bake(scene,dir/"parents");
    require(parents.at("chunks")==3 && parents.at("covered_shapes")==6 && parents.at("chunks_with_enable_parent")==2
        && parents.at("cell_form_id")=="dragonborn.esm_017c1a","Enable-parent fixture did not group by parent");
    require(fs::exists(dir/"parents/meshes/Precombined/Skyrim/dragonborn.esm_017c1a_2.nif"),"Plugin-relative chunk name");
    std::ifstream parentInput(dir/"parents/SKSE/Plugins/Precombines/dragonborn.esm_017c1a.json");
    const auto parentManifest=json::parse(parentInput);
    require(parentManifest.at("cell")==scene.at("cell") && parentManifest.at("plugin")=="Dragonborn.esm","Plugin-relative manifest header");
    for(const auto& chunk:parentManifest.at("chunks")){
        const auto& sources=chunk.at("sources");
        require(sources.size()==2 && sources[0].value("enable_parent",json())==sources[1].value("enable_parent",json())
            && sources[0].at("ref").is_object(),"A chunk mixes enable parents");
    }
    int malformed=0;
    for(const auto& [field,value,why]:std::vector<std::tuple<std::string,json,std::string>>{
            {"plugin",json("Skyrim.esm"),"Unsupported scene schema or source"},
            {"cell",form("../Dragonborn.esm",0x17c1a),"Invalid form reference"},
            {"cell",form("Dragonborn.esm",0x1000000),"Invalid form reference"}}){
        auto bad=scene; bad[field]=value;
        std::string error; try{bake(bad,dir/("relative-bad-"+std::to_string(malformed++)));}catch(const std::runtime_error& e){error=e.what();}
        require(error==why,"Malformed plugin-relative scene accepted: "+field+" ("+error+")");
    }

    // Alternate textures: Rock:0 of reference A is swapped to the moss texture set and merges with a native moss
    // shape; Rock:1 of A and both shapes of B (no swaps) merge as rock.
    const auto txst=[&](std::vector<std::string> textures,const char* name,int index){
        textures.resize(8);
        return json{{"name3d",name},{"index3d",index},{"texture_set",form("Skyrim.esm",0x10e9e4)},{"textures",textures}};
    };
    auto swaps=scene; swaps["references"]=json::array();
    swaps["assets"]={{"rock.nif",model(dir/"rock.nif",rock)},{"moss.nif",model(dir/"moss.nif",{{"Moss:0",{"textures\\moss.dds","textures\\moss_n.dds"}}})}};
    auto a=reference(0x810,"rock.nif",100); a["alternate_textures"]=json::array({txst({"moss.dds","moss_n.dds"},"Rock:0",0)});
    swaps["references"].push_back(a);
    swaps["references"].push_back(reference(0x811,"moss.nif",150));
    swaps["references"].push_back(reference(0x812,"rock.nif",200));
    const auto swapped=bake(swaps,dir/"swaps");
    require(swapped.at("chunks")==2 && swapped.at("covered_shapes")==5 && swapped.at("covered_shapes_with_texture_swaps")==1,
        "Alternate texture fixture did not merge by swapped material");
    std::ifstream swapInput(dir/"swaps/SKSE/Plugins/Precombines/dragonborn.esm_017c1a.json");
    const auto swapManifest=json::parse(swapInput);
    size_t checkedMoss=0;
    for(const auto& chunk:swapManifest.at("chunks")){
        NifFile nif(dir/"swaps/meshes"/chunk.at("mesh").get<std::string>());
        auto* shader=dynamic_cast<BSLightingShaderProperty*>(nif.GetShader(nif.GetShapes().at(0)));
        const auto diffuse=nif.GetHeader().GetBlock(shader->textureSetRef)->textures[0].get();
        for(const auto& source:chunk.at("sources")){
            const bool swappedSource=source.at("ref")==a.at("ref") && source.at("path")==json::array({"Rock:0"});
            require(swappedSource==source.contains("texture_swap") && (!swappedSource || source.at("texture_swap")==0),"Texture swap not recorded");
            require(diffuse==(swappedSource || source.at("model")=="moss.nif" ? "textures\\moss.dds" : "textures\\rock.dds"),"Swapped textures not merged");
            checkedMoss+=swappedSource;
        }
    }
    require(checkedMoss==1,"Swapped source missing");
    // Name and index disagree (both shapes stay), an unknown name and index swap nothing, a partial set and a shared
    // material are not swapped, and a swap without a 3D index is never applied.
    auto unsure=swaps; unsure["references"]=json::array();
    unsure["assets"]["back.nif"]=model(dir/"back.nif",{{"Back:0",{"textures\\rock.dds","textures\\rock_n.dds","","","","","","textures\\back.dds"}}});
    unsure["assets"]["shared.nif"]=model(dir/"shared.nif",rock,true);
    auto ambiguous=reference(0x820,"rock.nif",100); ambiguous["alternate_textures"]=json::array({txst({"moss.dds","moss_n.dds"},"Rock:0",1)});
    auto nothing=reference(0x821,"rock.nif",150); nothing["alternate_textures"]=json::array({txst({"moss.dds","moss_n.dds"},"Nope",9)});
    auto partial=reference(0x822,"back.nif",200); partial["alternate_textures"]=json::array({txst({"moss.dds","moss_n.dds"},"Back:0",0)});
    auto shared=reference(0x823,"shared.nif",250); shared["alternate_textures"]=json::array({txst({"moss.dds","moss_n.dds"},"Rock:1",1)});
    // Without a 3D index the game never applies a swap: both shapes keep the rock material.
    auto unindexed=reference(0x826,"rock.nif",400); unindexed["alternate_textures"]=json::array({txst({"moss.dds","moss_n.dds"},"Rock:0",-1)});
    for(const auto& ref:{ambiguous,nothing,partial,shared,unindexed,reference(0x824,"back.nif",300),reference(0x825,"moss.nif",350)})
        unsure["references"].push_back(ref);
    const auto unsureReport=bake(unsure,dir/"swaps-unsure");
    const auto& skips=unsureReport.at("shape_skips");
    require(skips.at("alternate_texture_ambiguous")==2 && skips.at("alternate_texture_partial")==1
        && skips.at("alternate_texture_shared_material")==1 && !unsureReport.contains("covered_shapes_with_texture_swaps")
        && unsureReport.at("covered_shapes")==5,"Unsafe texture swaps were not kept original");
}

// A torch-like source: a node beside the merged shape whose extra data (block 4) comes before it (block 5), saved in that
// order. CloneShape's copy of the node lands at block 4 of the chunk with that index unchanged, naming itself, and its
// billboard child follows it; the chunk must still hold only its own blocks.
static void strayNodeSelfTest(const fs::path& dir) {
    NifFile torch; torch.Create(NiVersion::getSSE());
    std::vector<Vector3> vertices{{0,0,0},{2,0,0},{0,2,0}}, normals(3,Vector3{0,0,1});
    std::vector<Vector2> uv{{0,0},{1,0},{0,1}};
    std::vector<Triangle> triangles{{0,1,2}};
    auto* shape=dynamic_cast<BSTriShape*>(torch.CreateShapeFromData("Sconce",&vertices,&triangles,&uv,&normals));
    require(shape && torch.GetBlockID(shape)==3, "Torch fixture layout changed");
    shape->SetTangents(true); shape->CalcTangentSpace();
    auto& header=torch.GetHeader();
    auto note=std::make_unique<NiStringExtraData>(); note->name.get()="Note"; note->stringData.get()="fire";
    const uint32_t noteID=header.AddBlock(std::move(note));
    auto* fire=torch.AddNode("TorchFire",MatTransform{});
    require(noteID==4 && torch.GetBlockID(fire)==5, "Torch fixture layout changed");
    fire->extraDataRefs.AddBlockRef(noteID);
    auto heat=std::make_unique<NiBillboardNode>(); heat->name.get()="HeatRefraction";
    fire->childRefs.AddBlockRef(header.AddBlock(std::move(heat)));
    const fs::path mesh=dir/"torch.nif";
    NifSaveOptions asBuilt; asBuilt.optimize=false; asBuilt.sortBlocks=false;  // any block order is a valid file
    require(torch.Save(mesh,asBuilt)==0, "Torch fixture save failed");
    json scene={{"schema",1},{"plugin","Skyrim.esm"},{"interior",true},{"cell",42},{"editor_id","Torches"},{"chunk_size",2048},
        {"record_skips",json::object()},{"references",json::array()},
        {"assets",{{"torch.nif",{{"file",utf8(mesh)},{"bytes",fs::file_size(mesh)},{"hash",hashFile(mesh)}}}}}};
    for(uint32_t i=0;i<3;++i) scene["references"].push_back({{"ref",0x400u+i},{"base",60u},{"model","torch.nif"},
        {"position",{100.f*i,0.f,0.f}},{"rotation",{0.f,0.f,0.f}},{"scale",1.f}});
    const auto report=bake(scene,dir/"torches");
    require(report.at("chunks")==1 && report.at("covered_shapes")==3, "Torch fixture did not merge");
    NifFile chunk(dir/"torches/meshes/Precombined/Skyrim/0000002a_0.nif");
    require(onlyChunkBlocks(chunk) && !chunk.FindBlockByName<NiNode>("TorchFire") && !chunk.FindBlockByName<NiNode>("HeatRefraction"),
        "A source's nodes were written into the chunk");
}

// Output version 3: texture spelling and an update-only node flag no longer split a material, static decals merge with
// decals only, an EditorMarker block stays out, shapes the local map never draws (references hidden from it, shapes below
// a 50-unit radius) get chunks of their own carrying the shader's Hide_On_Local_Map flag, damaged meshes are left out
// without failing the cell, and additive effect shapes merge only when the scene allows effect shaders.
static void outputVersion3SelfTest(const fs::path& dir) {
    fs::create_directories(dir);
    // Radius ~141: drawn on the local map. The pebble's ~1.4 is below the map's 50-unit minimum.
    const std::vector<Vector3> big{{0,0,0},{200,0,0},{0,200,0}}, small{{0,0,0},{2,0,0},{0,2,0}}, normals(3,Vector3{0,0,1});
    const std::vector<Vector2> uv{{0,0},{1,0},{0,1}};
    const std::vector<Triangle> triangles{{0,1,2}};
    enum class Effect { none, additive, blended };
    struct Spec { std::string name, diffuse; uint32_t nodeFlags = 0; bool decal = false, marker = false, tiny = false; Effect effect = Effect::none; };
    const auto model=[&](const fs::path& file,const std::vector<Spec>& shapes){
        NifFile nif; nif.Create(NiVersion::getSSE());
        for(size_t i=0;i<shapes.size();++i){
            const auto& s=shapes[i];
            auto* shape=dynamic_cast<BSTriShape*>(nif.CreateShapeFromData(s.name,s.tiny ? &small : &big,&triangles,&uv,&normals));
            require(shape,"Version 3 fixture shape missing");
            shape->SetTangents(true); shape->CalcTangentSpace(); shape->UpdateBounds();
            shape->transform.translation={float(10*i),0,0};
            shape->flags|=s.nodeFlags;
            auto* shader=dynamic_cast<BSLightingShaderProperty*>(nif.GetShader(shape));
            auto* set=shader ? nif.GetHeader().GetBlock(shader->textureSetRef) : nullptr;
            require(set && set->textures.size()==9,"Version 3 fixture texture set");
            set->textures[0].get()=s.diffuse; set->textures[1].get()="textures\\rock_n.dds";
            if(s.decal) shader->shaderFlags1|=1u<<26;
            if(s.marker) nif.SetParentNode(shape,nif.AddNode("EditorMarker",MatTransform{}));
            if(s.effect!=Effect::none){
                auto effect=std::make_unique<BSEffectShaderProperty>(); effect->sourceTexture.get()=s.diffuse;
                effect->shaderFlags2 &= ~1u;  // additive light shafts/dust do not write depth
                shape->ShaderPropertyRef()->index=nif.GetHeader().AddBlock(std::move(effect));
                // Blend on, source SRC_ALPHA (6); destination ONE (0, additive) or INV_SRC_ALPHA (7).
                auto alpha=std::make_unique<NiAlphaProperty>(); alpha->flags=uint16_t(1|(6<<1)|((s.effect==Effect::additive ? 0 : 7)<<5));
                nif.AssignAlphaProperty(shape,std::move(alpha));
            }
        }
        require(nif.Save(file)==0,"Version 3 fixture save failed");
        return json{{"file",utf8(file)},{"bytes",fs::file_size(file)},{"hash",hashFile(file)}};
    };
    const auto raw=[&](const fs::path& file,const std::string& data){
        { std::ofstream out(file,std::ios::binary); out.write(data.data(),std::streamsize(data.size())); }
        return json{{"file",utf8(file)},{"bytes",fs::file_size(file)},{"hash",hashFile(file)}};
    };
    json assets={{"a.nif",model(dir/"a.nif",{{"Rock:0","textures\\rock.dds"}})},
        // Same file in other spelling, and kNoAnimSyncX (1 << 16) set: merges with a.nif under the looser key only.
        {"b.nif",model(dir/"b.nif",{{"Rock:0","Data/Textures/ROCK.dds",1u<<16}})},
        {"decal.nif",model(dir/"decal.nif",{{"Grime:0","textures\\rock.dds",0,true}})},
        {"marker.nif",model(dir/"marker.nif",{{"Mark:0","textures\\rock.dds",0,false,true},{"Rock:1","textures\\rock.dds"}})},
        {"pebble.nif",model(dir/"pebble.nif",{{"Pebble:0","textures\\rock.dds",0,false,false,true}})},
        {"rays.nif",model(dir/"rays.nif",{{"Rays:0","textures\\fx\\rays.dds",0,false,false,false,Effect::additive}})},
        {"smoke.nif",model(dir/"smoke.nif",{{"Smoke:0","textures\\fx\\smoke.dds",0,false,false,false,Effect::blended}})}};
    std::string whole;
    { std::ifstream in(dir/"a.nif",std::ios::binary); whole.assign(std::istreambuf_iterator<char>(in),{}); }
    assets["trunc.nif"]=raw(dir/"trunc.nif",whole.substr(0,whole.size()/2));
    assets["junk.nif"]=raw(dir/"junk.nif","Gamebryo File Format, Version 20.2.0.7\n"+std::string(64,'\xff'));
    json scene={{"schema",1},{"plugin","Skyrim.esm"},{"interior",true},{"cell",43},{"editor_id","Version3"},{"chunk_size",2048},
        {"record_skips",json::object()},{"assets",assets},{"references",json::array()}};
    uint32_t id=0x500;
    const auto add=[&](const char* mesh,float x,bool localMap=false){
        json ref={{"ref",id++},{"base",70},{"model",mesh},{"position",{x,0.f,0.f}},{"rotation",{0.f,0.f,0.f}},{"scale",1.f}};
        if(localMap) ref["hidden_on_local_map"]=true;
        scene["references"].push_back(ref);
    };
    add("a.nif",100); add("b.nif",150); add("decal.nif",200); add("decal.nif",250); add("marker.nif",300);
    add("a.nif",400,true); add("a.nif",450,true); add("pebble.nif",500); add("pebble.nif",520); add("trunc.nif",550); add("junk.nif",600);
    add("rays.nif",700); add("rays.nif",750); add("smoke.nif",800); add("smoke.nif",850);
    // Without effect shaders the additive pair is counted as such and stays original, as does the blended pair. Without
    // local_map_min_radius the pebbles merge with the drawn rocks of their material; only the flagged rocks are hidden.
    const auto plain=bake(scene,dir/"plain");
    require(plain.at("shape_skips").value("unsupported_shader:effect_additive",0)==2 && plain.at("shape_skips").value("unsupported_shader:effect",0)==2
        && plain.value("local_map_hidden_chunks",0)==1,"Effect shapes merged without effect_shaders, or local-map default: "+plain.dump());
    {
        std::ifstream plainIn(dir/"plain/SKSE/Plugins/Precombines/0000002b.json");
        const auto plainManifest=json::parse(plainIn);
        size_t pebbles=0;
        for(const auto& chunk:plainManifest.at("chunks")) for(const auto& source:chunk.at("sources")) if(source.at("model")=="pebble.nif"){
            NifFile nif(dir/"plain/meshes"/chunk.at("mesh").get<std::string>());
            auto* property=dynamic_cast<BSShaderProperty*>(nif.GetShader(nif.GetShapes().at(0)));
            require(property && !((property->shaderFlags2>>18)&1),"Small shapes left their material's drawn chunk by default");
            ++pebbles;
        }
        require(pebbles==2,"Default local-map grouping: the pebbles were not merged");
    }
    // With the game's radius the pebbles and the flagged rocks share one hidden chunk (same material, both off the map).
    scene["local_map_min_radius"]=kLocalMapMinRadius;
    scene["effect_shaders"]=true;
    const auto report=bake(scene,dir/"out");
    const auto& skips=report.at("shape_skips");
    require(report.at("chunks")==4 && report.at("covered_shapes")==11 && report.value("loose_key_joins",0)==1
        && skips.value("editor_marker",0)==1 && skips.value("unsupported_nif",0)>=1 && report.value("local_map_hidden_chunks",0)==1
        && skips.value("unsupported_shader:effect",0)==2,"Output version 3 rules: "+report.dump());
    std::ifstream in(dir/"out/SKSE/Plugins/Precombines/0000002b.json");
    const auto manifest=json::parse(in);
    size_t decals=0,hidden=0,effects=0;
    for(const auto& chunk:manifest.at("chunks")){
        const auto meshFile=dir/"out/meshes"/chunk.at("mesh").get<std::string>();
        NifFile nif(meshFile);
        require(onlyChunkBlocks(nif),"Version 3 chunk holds other blocks");
        auto* property=dynamic_cast<BSShaderProperty*>(nif.GetShader(nif.GetShapes().at(0)));
        require(property,"Version 3 chunk shader");
        const bool effect=dynamic_cast<BSEffectShaderProperty*>(property)!=nullptr;
        const bool decal=(property->shaderFlags1>>26)&1, localMap=(property->shaderFlags2>>18)&1;
        for(const auto& source:chunk.at("sources")){
            const auto mesh=source.at("model").get<std::string>();
            require(decal==(mesh=="decal.nif"),"A decal chunk mixed decals and other shapes");
            require(effect==(mesh=="rays.nif"),"An effect chunk mixed effect and other shapes");
            require(localMap==(source.value("hidden_on_local_map",false) || mesh=="pebble.nif"),"Hide_On_Local_Map does not follow the sources");
        }
        require(chunk.at("mesh_hash").get<std::string>()==hashFile(meshFile) && chunk.at("mesh_bytes")==fs::file_size(meshFile),
            "Chunk hash or size differs from the written file");
        decals+=decal; hidden+=localMap; effects+=effect;
    }
    require(decals==1 && hidden==1 && effects==1,"Version 3 chunks: decal, local-map or effect chunk missing");
}

// Output version 4: models carrying glow mapping (GlowShader, SLSF2_Glow_Map, or emissive + slot 2 glow map) and
// shapes covered by a coplanar unmerged overlay (effect/blended/animated) stay original so glow-mapped statics do
// not split across chunk and reference transforms and flicker.
static void glowAndCoplanarSelfTest(const fs::path& dir) {
    fs::create_directories(dir);
    const std::vector<Vector3> verts{{0,0,0},{100,0,0},{0,100,0}}, normals(3,Vector3{0,0,1});
    const std::vector<Vector2> uv{{0,0},{1,0},{0,1}};
    const std::vector<Triangle> tris{{0,1,2}};
    const auto addLit=[&](NifFile& nif,const std::string& name,uint32_t shaderType,uint32_t sf2,Vector3 offset,bool emissiveSlot2=false){
        auto* s=dynamic_cast<BSTriShape*>(nif.CreateShapeFromData(name,&verts,&tris,&uv,&normals));
        require(s,"Glow test shape missing");
        s->SetTangents(true); s->CalcTangentSpace(); s->UpdateBounds();
        s->transform.translation=offset;
        auto* shader=dynamic_cast<BSLightingShaderProperty*>(nif.GetShader(s));
        auto* set=shader ? nif.GetHeader().GetBlock(shader->textureSetRef) : nullptr;
        require(shader && set && set->textures.size()==9,"Glow test shader missing");
        shader->SetShaderType(shaderType);
        shader->shaderFlags2|=sf2;
        set->textures[0].get()="textures\\dungeons\\dwemer\\dwemetal.dds";
        set->textures[1].get()="textures\\dungeons\\dwemer\\dwemetal_n.dds";
        if(shaderType==2 || (sf2&(1u<<6)) || emissiveSlot2) {
            set->textures[2].get()="textures\\dungeons\\dwemer\\dwemetal_g.dds";
            shader->shaderFlags1|=1u<<22;
            shader->emissiveColor={1.f,0.5f,0.2f};
            shader->emissiveMultiple=2.f;
        }
        return s;
    };
    const auto save=[&](NifFile& nif,const fs::path& file){
        require(nif.Save(file)==0,"Glow test save failed");
        return json{{"file",utf8(file)},{"bytes",fs::file_size(file)},{"hash",hashFile(file)}};
    };
    // 1. Dwemer pipe with EnvMap (type 1) base + GlowMap (type 2 + SLSF2_Glow_Map) sibling: whole model excluded.
    NifFile glowPipe; glowPipe.Create(NiVersion::getSSE());
    addLit(glowPipe,"PipeMetal:0",1,0,{0,0,0});
    addLit(glowPipe,"PipeGlow:1",2,1u<<6,{0,0,50});  // even non-coplanar, glow-mapped model stays whole
    // 2. Misconfigured emissive + slot 2 glow map without type 2 / SLSF2_Glow_Map: excluded.
    NifFile slot2Pipe; slot2Pipe.Create(NiVersion::getSSE());
    addLit(slot2Pipe,"Slot2Metal:0",1,0,{0,0,0},true);
    // 3. EnvMap base with coplanar BSEffectShaderProperty overlay (0.05 units offset): base excluded by coplanar check.
    NifFile coplanarPipe; coplanarPipe.Create(NiVersion::getSSE());
    addLit(coplanarPipe,"PipeMetal:0",1,0,{0,0,0});
    {
        auto* fx=dynamic_cast<BSTriShape*>(coplanarPipe.CreateShapeFromData("GlowShell:1",&verts,&tris,&uv,&normals));
        require(fx,"Coplanar overlay missing");
        fx->SetTangents(true); fx->CalcTangentSpace(); fx->UpdateBounds();
        fx->transform.translation={0,0,0.05f};
        auto effect=std::make_unique<BSEffectShaderProperty>(); effect->sourceTexture.get()="textures\\fx\\glow.dds";
        fx->ShaderPropertyRef()->index=coplanarPipe.GetHeader().AddBlock(std::move(effect));
        auto alpha=std::make_unique<NiAlphaProperty>(); alpha->flags=uint16_t(1|(6<<1)|(7<<5));
        coplanarPipe.AssignAlphaProperty(fx,std::move(alpha));
    }
    // 4. EnvMap base with separate (non-coplanar, 50 units away) BSEffectShaderProperty sibling: base still merges.
    NifFile separatePipe; separatePipe.Create(NiVersion::getSSE());
    addLit(separatePipe,"PipeMetal:0",1,0,{0,0,0});
    {
        auto* fx=dynamic_cast<BSTriShape*>(separatePipe.CreateShapeFromData("SteamCard:1",&verts,&tris,&uv,&normals));
        require(fx,"Separate overlay missing");
        fx->SetTangents(true); fx->CalcTangentSpace(); fx->UpdateBounds();
        fx->transform.translation={0,0,50.f};
        auto effect=std::make_unique<BSEffectShaderProperty>(); effect->sourceTexture.get()="textures\\fx\\steam.dds";
        fx->ShaderPropertyRef()->index=separatePipe.GetHeader().AddBlock(std::move(effect));
        auto alpha=std::make_unique<NiAlphaProperty>(); alpha->flags=uint16_t(1|(6<<1)|(7<<5));
        separatePipe.AssignAlphaProperty(fx,std::move(alpha));
    }
    json assets={
        {"glow.nif",save(glowPipe,dir/"glow.nif")},
        {"slot2.nif",save(slot2Pipe,dir/"slot2.nif")},
        {"coplanar.nif",save(coplanarPipe,dir/"coplanar.nif")},
        {"separate.nif",save(separatePipe,dir/"separate.nif")},
    };
    json scene={{"schema",1},{"plugin","Skyrim.esm"},{"interior",true},{"cell",44},{"editor_id","GlowCoplanar"},
        {"chunk_size",2048},{"shader_types",{0,1}},{"record_skips",json::object()},{"assets",assets},{"references",json::array()}};
    uint32_t id=0x700;
    const auto addRef=[&](const char* mesh,float x){
        scene["references"].push_back({{"ref",id++},{"base",80},{"model",mesh},{"position",{x,0.f,0.f}},{"rotation",{0.f,0.f,0.f}},{"scale",1.f}});
    };
    addRef("glow.nif",0); addRef("glow.nif",200);
    addRef("slot2.nif",400); addRef("slot2.nif",600);
    addRef("coplanar.nif",800); addRef("coplanar.nif",1000);
    addRef("separate.nif",1200); addRef("separate.nif",1400);
    const auto report=bake(scene,dir/"out");
    const auto& skips=report.at("shape_skips");
    require(report.at("chunks")==1 && report.at("covered_shapes")==2
        && skips.value("glow_mapped_model",0)==4
        && skips.value("unsupported_shader:glow_map",0)==2
        && skips.value("coplanar_unmerged_overlay",0)==2
        && skips.value("unsupported_shader:effect",0)==4,
        "Glow/coplanar exclusion rules failed: "+report.dump());
}

// vertexCacheOrder keeps every triangle with its winding and, on a 64 x 64 grid whose triangles are shuffled, transforms
// fewer vertices in a 32-entry FIFO than half the shuffled order and under 1.4 per vertex (Forsyth gives 1.31 on a grid
// wider than the cache; offline simulation gives the same).
static void vertexCacheSelfTest() {
    constexpr uint16_t kSide = 65;
    std::vector<Triangle> grid;
    for (uint16_t y = 0; y + 1 < kSide; ++y)
        for (uint16_t x = 0; x + 1 < kSide; ++x) {
            const uint16_t a = uint16_t(y * kSide + x), b = uint16_t(a + 1), c = uint16_t(a + kSide), d = uint16_t(c + 1);
            grid.emplace_back(a, b, c); grid.emplace_back(b, d, c);
        }
    uint32_t seed = 12345;
    for (size_t i = grid.size() - 1; i > 0; --i) { seed = seed * 1664525u + 1013904223u; std::swap(grid[i], grid[seed % (i + 1)]); }
    const auto misses = [](const std::vector<Triangle>& list) {
        std::vector<uint16_t> fifo; size_t n = 0;
        for (const auto& t : list) for (const auto v : {t.p1, t.p2, t.p3})
            if (std::find(fifo.begin(), fifo.end(), v) == fifo.end()) { ++n; fifo.push_back(v); if (fifo.size() > 32) fifo.erase(fifo.begin()); }
        return n;
    };
    const auto ordered = vertexCacheOrder(grid, size_t(kSide) * kSide);
    const auto key = [](const Triangle& t) {  // the triangle with its winding, from its smallest vertex
        const uint16_t v[3]{t.p1, t.p2, t.p3};
        const int s = v[0] <= v[1] && v[0] <= v[2] ? 0 : v[1] <= v[2] ? 1 : 2;
        return std::tuple(v[s], v[(s + 1) % 3], v[(s + 2) % 3]);
    };
    std::vector<std::tuple<uint16_t, uint16_t, uint16_t>> before, after;
    for (const auto& t : grid) before.push_back(key(t));
    for (const auto& t : ordered) after.push_back(key(t));
    std::sort(before.begin(), before.end()); std::sort(after.begin(), after.end());
    require(before == after, "Vertex cache order changed the triangles");
    const size_t shuffled = misses(grid), optimised = misses(ordered);
    require(optimised * 2 < shuffled && optimised < size_t(kSide) * kSide * 14 / 10,
            "Vertex cache order did not help: " + std::to_string(shuffled) + " -> " + std::to_string(optimised));
    require(vertexCacheOrder({}, 0).empty() && vertexCacheOrder({Triangle{0, 1, 2}}, 3).size() == 1, "Vertex cache order edge cases");
}

static void selfTest(const fs::path& dir) {
    require(!fs::exists(dir), "Self-test needs a fresh directory");
    vertexCacheSelfTest();
    fs::create_directories(dir);
    NifFile fixture; fixture.Create(NiVersion::getSSE());
    std::vector<Vector3> vertices{{0,0,0},{2,0,0},{0,2,0}}, normals(3,Vector3{0,0,1});
    std::vector<Vector2> uv{{0,0},{1,0},{0,1}};
    std::vector<Triangle> triangles{{0,1,2}};
    auto* shape=dynamic_cast<BSTriShape*>(fixture.CreateShapeFromData("Triangle",&vertices,&triangles,&uv,&normals));
    require(shape, "Fixture shape missing");
    shape->SetTangents(true); shape->CalcTangentSpace();
    shape->SetVertexColors(true);
    shape->vertData[0].colorData[0]=42;
    auto* shader=dynamic_cast<BSLightingShaderProperty*>(fixture.GetShader(shape));
    require(shader, "Fixture shader missing");
    const auto originalKey=materialKey(fixture,*shape);
    shader->glossiness+=1;
    require(materialKey(fixture,*shape)!=originalKey,"Different glossiness merged");
    shader->glossiness-=1;
    auto alpha=std::make_unique<NiAlphaProperty>(); alpha->flags=4844; alpha->threshold=128;
    fixture.AssignAlphaProperty(shape,std::move(alpha));
    const auto alphaKey=materialKey(fixture,*shape);
    auto* alphaPtr=fixture.GetAlphaProperty(shape); alphaPtr->threshold=127;
    require(materialKey(fixture,*shape)!=alphaKey,"Different alpha threshold merged");
    alphaPtr->flags|=1;
    bool rejected=false; try{materialKey(fixture,*shape);}catch(const std::runtime_error&){rejected=true;}
    require(rejected,"Alpha blend accepted"); alphaPtr->flags&=~1;
    // Environment-mapped (type 1) materials merge only when the scene allows them, and the type is
    // part of the material key.
    shader->SetShaderType(1);
    rejected=false; try{materialKey(fixture,*shape);}catch(const std::runtime_error&){rejected=true;}
    require(rejected,"Environment-mapped material merged without shader_types");
    mergeableShaderTypes={0,1};
    const auto envKey=materialKey(fixture,*shape);
    shader->SetShaderType(0);
    require(materialKey(fixture,*shape)!=envKey,"Shader type is not part of the material key");
    mergeableShaderTypes={0};
    const fs::path mesh=dir/"source.nif";
    require(fixture.Save(mesh)==0,"Fixture save failed");
    const json asset={{"file",utf8(mesh)},{"bytes",fs::file_size(mesh)},{"hash",hashFile(mesh)}};
    json scene={{"schema",1},{"plugin","Skyrim.esm"},{"interior",true},{"cell",42},{"editor_id","Fixture"},
        {"chunk_size",2048},{"record_skips",json::object()},{"assets",{{"source.nif",asset}}},{"references",json::array()}};
    for(uint32_t i=0;i<3;++i) scene["references"].push_back({{"ref",100+i},{"base",50},{"model","source.nif"},
        {"position",{100.f+10*i,100.f,100.f}},{"rotation",{0.f,0.f,1.57079632679f}},{"scale",2.f}});
    const auto report=bake(scene,dir/"rotated");
    require(report.at("chunks")==1 && report.at("covered_shapes")==3,"Fixture did not merge");
    NifFile output(dir/"rotated/meshes/Precombined/Skyrim/0000002a_0.nif");
    require(std::string(output.GetRootNode()->GetBlockName())=="NiNode" && output.GetRootNode()->name.get()=="SkyrimPrecombines","Interior root changed");
    auto* actual=dynamic_cast<BSTriShape*>(output.GetShapes().at(0));
    require(actual && actual->IsFullPrecision() && actual->vertData.size()==9,"Fixture round-trip changed layout");
    // Positive Skyrim Z rotation is clockwise, independently checked here.
    require((actual->vertData[1].vert-Vector3{100,96,100}).length()<0.001f,"Incorrect reference rotation/scale");
    require(actual->vertData[0].colorData[0]==42 && actual->vertData[1].uv==Vector2{1,0},"UV or color lost");
    require(actual->triangles[1].p1==3 && actual->triangles[2].p3==8,"Triangle offsets corrupted");
    // Non-ASCII folders (review B3: an accented Latin letter and Cyrillic): the scene names its assets in UTF-8, survives
    // JSON's strict dump and parse, and bakes into an output folder of the same name on any ANSI code page.
    const fs::path unicodeDir=dir/fs::path(u8"Cache \u00e9 \u0418\u0433\u0440\u044b");
    fs::create_directories(unicodeDir);
    fs::copy_file(mesh,unicodeDir/"source.nif");
    auto unicode=scene;
    unicode["assets"]["source.nif"]["file"]=utf8(unicodeDir/"source.nif");
    const auto unicodeReport=bake(json::parse(unicode.dump()),unicodeDir/"out");
    require(unicodeReport.at("chunks")==1 && fs::exists(unicodeDir/"out/meshes/Precombined/Skyrim/0000002a_0.nif")
        && fs::exists(unicodeDir/"out/SKSE/Plugins/Precombines/0000002a.json"),"Non-ASCII asset or output folder failed");
    auto rooms=scene;
    rooms["references"][0]["room_group"]="observed:a";
    rooms["references"][1]["room_group"]="observed:a";
    rooms["references"][2]["room_group"]="observed:b";
    const auto roomSplit=bake(rooms,dir/"rooms");
    require(roomSplit.at("chunks")==1 && roomSplit.at("covered_shapes")==2,"Cross-room sources merged");
    std::ifstream roomInput(dir/"rooms/SKSE/Plugins/Precombines/0000002a.json");
    const auto roomManifest=json::parse(roomInput);
    for(const auto& source:roomManifest.at("chunks").at(0).at("sources"))
        require(source.at("room_group")=="observed:a","Wrong room source in output");
    // Light budget: three sources 600 units apart in one bin, each touching only its own light.
    // Merged they touch all three; a budget of two merges the first two (the longest prefix that
    // fits) and leaves the last original.
    auto lit=scene;
    lit["references"]=json::array();
    lit["lights"]=json::array();
    for(uint32_t i=0;i<3;++i) {
        lit["references"].push_back({{"ref",300+i},{"base",50},{"model","source.nif"},
            {"position",{100.f+600*i,100.f,100.f}},{"rotation",{0.f,0.f,0.f}},{"scale",1.f}});
        lit["lights"].push_back({101.0+600*i,101.0,100.0,50.0});
    }
    lit["light_budget"]=3;
    const auto litAll=bake(lit,dir/"lights3");
    require(litAll.at("chunks")==1 && litAll.at("covered_shapes")==3 && litAll.at("light_budget").at("split_bins")==0
        && litAll.at("light_budget").at("chunk_light_histogram")==json{{"3",1}},"Light budget split a fitting chunk");
    lit["light_budget"]=2;
    const auto litTwo=bake(lit,dir/"lights2");
    require(litTwo.at("chunks")==1 && litTwo.at("covered_shapes")==2 && litTwo.at("shape_skips").at("light_budget_singleton")==1
        && litTwo.at("light_budget").at("chunk_light_histogram")==json{{"2",1}},"Light budget did not split");
    // Light groups (runtime bakes): light "l" (radius 50) is the first triangle's. The second, 600 units away, lacks it
    // and is out of its reach; the third, 30 units from it, lacks it within reach (a portal-strict light the engine kept
    // off it). The second and third merge; the first stays apart, and the report names "l".
    auto grouped=scene;
    grouped["references"]=json::array();
    for(const float x:{100.f,700.f,130.f})
        grouped["references"].push_back({{"ref",400+grouped["references"].size()},{"base",50},{"model","source.nif"},
            {"position",{x,100.f,100.f}},{"rotation",{0.f,0.f,0.f}},{"scale",1.f}});
    grouped["references"][0]["light_groups"]={{"Triangle",{"l"}}};
    grouped["group_lights"]={{"l",{101.0,101.0,100.0,50.0}}};
    const auto groupedReport=bake(grouped,dir/"lightgroups");
    require(groupedReport.at("chunks")==1 && groupedReport.at("covered_shapes")==2 && groupedReport.at("shape_skips").at("singleton")==1
        && groupedReport.at("light_groups").at("refused_merges")==1 && groupedReport.at("light_groups").at("top_lights").at(0).at(0)=="l",
        "Light groups merged a shape with a light it lacks within reach");
    std::ifstream groupedInput(dir/"lightgroups/SKSE/Plugins/Precombines/0000002a.json");
    const auto groupedManifest=json::parse(groupedInput);
    for(const auto& source:groupedManifest.at("chunks").at(0).at("sources"))
        require(source.at("ref")!=400,"Light groups: the light's own shape merged with one lacking it");
    std::ifstream litInput(dir/"lights2/SKSE/Plugins/Precombines/0000002a.json");
    const auto litManifest=json::parse(litInput);
    require(litManifest.at("chunks").at(0).at("lights")==2 && !litManifest.contains("lights")
        && litManifest.at("light_budget").at("budget")==2 && litManifest.at("chunks").at(0).at("sources").at(0).at("ref")==300
        && litManifest.at("chunks").at(0).at("sources").at(1).at("ref")==301,
        "Light budget manifest wrong");
    auto unlit=lit; unlit.erase("light_budget");
    std::string litWhy; try{bake(unlit,dir/"lights-without-budget");}catch(const std::runtime_error& e){litWhy=e.what();}
    require(litWhy=="Lights without a light budget","Lights accepted without a budget");
    // Vanilla tangent-basis bytes decode up to ~1% long. Rotations that align such
    // a vector with an axis used to round to 256 and wrap to 0, flipping it.
    const auto plainVertices=shape->vertData;
    for(auto& v:shape->vertData){
        v.normal[0]=81;v.normal[1]=8;v.normal[2]=138;          // |n| = 1.009 (Ustengrav pillar)
        v.tangent[0]=247;v.tangent[1]=81;v.tangent[2]=128;     // |t| = 1.006
        v.bitangentX=0.08f;v.bitangentY=133;v.bitangentZ=255;  // |b| = 1.004
    }
    require(fixture.Save(mesh)==0,"Tangent-basis fixture save failed");
    auto basis=scene;
    basis["assets"]["source.nif"]={{"file",utf8(mesh)},{"bytes",fs::file_size(mesh)},{"hash",hashFile(mesh)}};
    basis["references"]=json::array();
    std::vector<Vector3> angles;
    for(int i=0;i<72;++i) angles.push_back({0.f,0.f,i*0.0872664626f});
    for(const Vector3& a:{Vector3{0.5f,0.f,0.3f},Vector3{0.f,1.2f,2.f},Vector3{3.14159265f,0.f,0.f},
            Vector3{1.57079633f,0.f,0.f},Vector3{0.f,1.57079633f,0.f},Vector3{-0.7f,0.4f,4.38739347f}}) angles.push_back(a);
    for(uint32_t i=0;i<angles.size();++i) basis["references"].push_back({{"ref",200+i},{"base",50},{"model","source.nif"},
        {"position",{100.f,100.f,100.f}},{"rotation",{angles[i].x,angles[i].y,angles[i].z}},{"scale",1.f}});
    const auto basisReport=bake(basis,dir/"basis");
    require(basisReport.at("chunks")==1 && basisReport.at("covered_shapes")==angles.size(),"Tangent-basis fixture did not merge");
    NifFile basisOut(dir/"basis/meshes/Precombined/Skyrim/0000002a_0.nif");
    auto* merged=dynamic_cast<BSTriShape*>(basisOut.GetShapes().at(0));
    require(merged && merged->vertData.size()==3*angles.size(),"Tangent-basis fixture layout changed");
    const auto unpack=[](const uint8_t* b){return Vector3(b[0]/255.f*2-1,b[1]/255.f*2-1,b[2]/255.f*2-1);};
    for(uint32_t i=0;i<angles.size();++i) {
        const auto rotation=referenceTransform(basis["references"][i]).rotation;
        for(uint32_t k=0;k<3;++k) {
            const auto& in=shape->vertData[k];
            const auto& out=merged->vertData[3*i+k];
            const Vector3 bitIn(in.bitangentX,in.bitangentY/255.f*2-1,in.bitangentZ/255.f*2-1);
            const Vector3 bitOut(out.bitangentX,out.bitangentY/255.f*2-1,out.bitangentZ/255.f*2-1);
            for(const auto& [expected,actual]:{std::pair{rotation*unpack(in.normal),unpack(out.normal)},
                    std::pair{rotation*unpack(in.tangent),unpack(out.tangent)},std::pair{rotation*bitIn,bitOut}})
                require(expected.dot(actual)>0.999f*expected.length()*actual.length(),"Rotated tangent basis flipped or bent");
        }
    }
    shape->vertData=plainVertices;
    // A single source with many triangles tests the independent 16-bit triangle
    // limit: three instances must split into a two-instance chunk plus singleton.
    shape->SetTriangles(std::vector<Triangle>(30000,Triangle{0,1,2}));
    require(fixture.Save(mesh)==0,"Large fixture save failed");
    scene["assets"]["source.nif"]={{"file",utf8(mesh)},{"bytes",fs::file_size(mesh)},{"hash",hashFile(mesh)}};
    const auto split=bake(scene,dir/"triangles");
    require(split.at("covered_shapes")==2 && split.at("chunks")==1,"Triangle limit failed to split");
    NifFile splitNif(dir/"triangles/meshes/Precombined/Skyrim/0000002a_0.nif");
    require(splitNif.GetShapes().at(0)->GetNumTriangles()==60000,"Triangle count overflow");
    const auto originalVertices=shape->vertData;
    std::vector<BSVertexData> manyVertices(22000,originalVertices[0]);
    manyVertices[1]=originalVertices[1]; manyVertices[2]=originalVertices[2];
    shape->SetVertexData(manyVertices); shape->SetTriangles(triangles);
    scene["references"].push_back({{"ref",103},{"base",50},{"model","source.nif"},
        {"position",{130.f,100.f,100.f}},{"rotation",{0.f,0.f,1.57079632679f}},{"scale",2.f}});
    require(fixture.Save(mesh)==0,"Vertex fixture save failed");
    scene["assets"]["source.nif"]={{"file",utf8(mesh)},{"bytes",fs::file_size(mesh)},{"hash",hashFile(mesh)}};
    const auto vertexSplit=bake(scene,dir/"vertices");
    require(vertexSplit.at("chunks")==2 && vertexSplit.at("covered_shapes")==4,"Vertex limit failed to split");
    shape->SetVertexData(originalVertices);
    MatTransform branchTransform; branchTransform.translation={3,4,5};
    branchTransform.rotation=Matrix3(0,-1,0,1,0,0,0,0,1);
    auto* branch=fixture.AddNode("Branch",branchTransform);
    fixture.SetParentNode(shape,branch); shape->transform.translation={7,8,9};
    require(fixture.Save(mesh)==0,"Nested fixture save failed");
    scene["assets"]["source.nif"]={{"file",utf8(mesh)},{"bytes",fs::file_size(mesh)},{"hash",hashFile(mesh)}};
    size_t yieldCalls = 0;
    bake(scene,dir/"nested",[&] { ++yieldCalls; });
    require(yieldCalls >= 3,"Yield callback was not invoked during bake");
    NifFile nested(dir/"nested/meshes/Precombined/Skyrim/0000002a_0.nif");
    auto* nestedShape=dynamic_cast<BSTriShape*>(nested.GetShapes().at(0));
    require((nestedShape->vertData[1].vert-Vector3{126,110,128}).length()<0.001f,"Nested transform order incorrect");
    const auto nestedNormal=nestedShape->UpdateRawNormals().at(0);
    require(std::abs(nestedNormal.z-1.f)<0.01f,"Normal rotation corrupted");
    auto withGrid=scene; withGrid["grid"]={0,0};
    std::string why; try{bake(withGrid,dir/"interior-grid");}catch(const std::runtime_error& e){why=e.what();}
    require(why=="Unsupported scene schema or source","Interior scene with exterior fields accepted");
    scene["assets"]["source.nif"]["hash"]="0000000000000000";
    rejected=false; try{bake(scene,dir/"stale");}catch(const std::runtime_error&){rejected=true;}
    require(rejected,"Stale source fingerprint accepted");
    strayNodeSelfTest(dir);
    exteriorSelfTest(dir);
    fs::create_directories(dir/"load-order");
    loadOrderSelfTest(dir/"load-order");
    outputVersion3SelfTest(dir/"version3");
    glowAndCoplanarSelfTest(dir/"glow");
    std::cout<<"PASS: output version 4 (glow-mapped model and coplanar overlay exclusion, texture spelling and update-only node flags, static decals, EditorMarker, Hide_On_Local_Map chunks, damaged meshes, in-memory write), material properties, alpha threshold/blend, rotated/scaled positions, nested transforms, UV/color preservation, index offsets, non-ASCII paths, room grouping, light budget, light groups, over-length rotated tangent bases, vertex/triangle limits, full precision, round-trip, chunk blocks only (stray source nodes), stale source rejection, "
               "exterior schema 2 (BSFadeNode root, whole-model fade classes, far-from-origin precision, cells without merges, malformed scenes), "
               "load-order scenes (plugin-relative cells and file names, enable-parent grouping, alternate textures: applied, ambiguous, partial, shared, no-op)\n";
}

namespace precombine {
    json Bake(const json& scene, const fs::path& output, const std::function<void()>& yield) { return bake(scene, output, yield); }
    void SelfTest(const fs::path& directory) { selfTest(directory); }
}
