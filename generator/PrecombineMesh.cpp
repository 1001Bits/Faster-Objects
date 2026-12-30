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

// Offline geometry baker CLI (tools and "runtime_bake_tool"; the plugin bakes in-process with the same core).
// The merge core lives in PrecombineMeshCore.cpp (precombine::Bake).
#include "PrecombineMeshCore.h"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("Usage: PrecombineMesh scene.json output-directory");
        if (std::string(argv[1]) == "--self-test") { precombine::SelfTest(std::filesystem::path(argv[2])); return 0; }
        std::ifstream input(argv[1]);
        if (!input) throw std::runtime_error("Cannot read scene");
        const auto scene = nlohmann::json::parse(input);
        std::cout << precombine::Bake(scene, std::filesystem::path(argv[2])).dump(2) << '\n';
        return 0;
    } catch (const std::exception& e) { std::cerr << "PrecombineMesh: " << e.what() << '\n'; return 1; }
}
