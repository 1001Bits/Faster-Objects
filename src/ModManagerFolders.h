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

// The variables sCacheFolder may hold, so one INI line fits every player of a collection: %MO2% (the folder of the Mod
// Organizer 2 instance that runs the game, which holds its mods, profiles and overwrite folders), %VORTEX% (Vortex's staging
// folder for this game) and any environment variable (%LOCALAPPDATA%, %USERPROFILE%). Header-only, so tests/ConfigTest.cpp
// runs the same code through Config.cpp. MO2's instance is found as Faster Archives finds it (its Mo2Env.cpp): the
// ModOrganizer.exe among the game's parents, else every running one, whose ModOrganizer.ini manages this game folder.

#include <windows.h>
#include <TlHelp32.h>

#include <cwctype>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace ModManagerFolders {
    namespace fs = std::filesystem;

    // A variable's folder, or none with the reason; how says where it came from, for the log.
    struct Found { fs::path folder; std::string how; };

    namespace detail {
        inline std::string Utf8(const fs::path& p) { const auto t=p.u8string(); return std::string(t.begin(),t.end()); }

        inline std::wstring Widen(std::string_view utf8) {
            if(utf8.empty()) return {};
            const int n=MultiByteToWideChar(CP_UTF8,0,utf8.data(),static_cast<int>(utf8.size()),nullptr,0);
            std::wstring w(static_cast<size_t>(n>0 ? n : 0),L' ');
            if(n>0) MultiByteToWideChar(CP_UTF8,0,utf8.data(),static_cast<int>(utf8.size()),w.data(),n);
            return w;
        }

        inline bool EqualsI(std::wstring_view a,std::wstring_view b) {
            if(a.size()!=b.size()) return false;
            for(size_t i=0;i<a.size();++i) if(std::towlower(a[i])!=std::towlower(b[i])) return false;
            return true;
        }

        inline std::optional<fs::path> ProcessImage(DWORD pid) {
            const HANDLE h=OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION,FALSE,pid);
            if(!h) return std::nullopt;
            std::wstring buffer(32768,L'\0');
            DWORD n=static_cast<DWORD>(buffer.size());
            const BOOL ok=QueryFullProcessImageNameW(h,0,buffer.data(),&n);
            CloseHandle(h);
            if(!ok) return std::nullopt;
            buffer.resize(n);
            return fs::path(buffer);
        }

        // The ModOrganizer.exe that started the game (directly, or through skse64_loader, which may have exited), and every
        // other running one after it.
        inline std::vector<fs::path> ModOrganizers(bool& parentFound) {
            std::vector<fs::path> out;
            parentFound=false;
            const HANDLE snap=CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS,0);
            if(snap==INVALID_HANDLE_VALUE) return out;
            std::vector<PROCESSENTRY32W> all;
            PROCESSENTRY32W e{}; e.dwSize=sizeof(e);
            for(BOOL ok=Process32FirstW(snap,&e);ok;ok=Process32NextW(snap,&e)) all.push_back(e);
            CloseHandle(snap);
            auto find=[&](DWORD pid) -> const PROCESSENTRY32W* {
                for(const auto& p:all) if(p.th32ProcessID==pid) return &p;
                return nullptr;
            };
            DWORD pid=GetCurrentProcessId();
            for(int depth=0;depth<6;++depth) {
                const auto* self=find(pid);
                const auto* parent=self ? find(self->th32ParentProcessID) : nullptr;
                if(!parent) break;
                if(EqualsI(parent->szExeFile,L"ModOrganizer.exe")) {
                    if(auto image=ProcessImage(parent->th32ProcessID)) { out.push_back(*image); parentFound=true; }
                    break;
                }
                pid=parent->th32ProcessID;
            }
            for(const auto& p:all)
                if(EqualsI(p.szExeFile,L"ModOrganizer.exe"))
                    if(auto image=ProcessImage(p.th32ProcessID); image && (out.empty() || *image!=out.front())) out.push_back(*image);
            return out;
        }

        // MO2 (QSettings) writes some paths as @ByteArray(...) or quoted "..." with doubled backslashes / \xHH escapes.
        inline std::wstring IniPath(std::string value) {
            if(value.rfind("@ByteArray(",0)==0 && value.back()==')') value=value.substr(11,value.size()-12);
            if(value.size()>=2 && value.front()=='"' && value.back()=='"') value=value.substr(1,value.size()-2);
            const auto hex=[](char c) -> int {
                if(c>='0' && c<='9') return c-'0';
                if(c>='a' && c<='f') return 10+c-'a';
                if(c>='A' && c<='F') return 10+c-'A';
                return -1;
            };
            std::string out;
            out.reserve(value.size());
            for(size_t i=0;i<value.size();++i) {
                if(value[i]=='\\' && i+1<value.size()) {
                    if(value[i+1]=='\\' || value[i+1]=='"') { out+=value[++i]; continue; }
                    if(value[i+1]=='x' && i+3<value.size()) {
                        const int hi=hex(value[i+2]),lo=hex(value[i+3]);
                        if(hi>=0 && lo>=0) { out+=static_cast<char>((hi<<4)|lo); i+=3; continue; }
                    }
                }
                out+=value[i];
            }
            return Widen(out);
        }

        inline std::wstring ReadSetting(const fs::path& ini,std::string_view section,std::string_view key) {
            std::ifstream in(ini,std::ios::binary);
            std::string line,current;
            const std::string prefix=std::string(key)+"=";
            while(std::getline(in,line)) {
                if(!line.empty() && line.back()=='\r') line.pop_back();
                if(line.size()>1 && line.front()=='[' && line.back()==']') current=line.substr(1,line.size()-2);
                else if(current==section && line.rfind(prefix,0)==0) return IniPath(line.substr(prefix.size()));
            }
            return {};
        }

        inline std::wstring CurrentInstanceName() {
            HKEY key=nullptr;
            if(RegOpenKeyExW(HKEY_CURRENT_USER,L"Software\\Mod Organizer Team\\Mod Organizer",0,KEY_READ,&key)!=ERROR_SUCCESS) return {};
            wchar_t buffer[512]{};
            DWORD size=sizeof(buffer)-sizeof(wchar_t),type=0;
            std::wstring name;
            if(RegQueryValueExW(key,L"CurrentInstance",nullptr,&type,reinterpret_cast<LPBYTE>(buffer),&size)==ERROR_SUCCESS && type==REG_SZ) name=buffer;
            RegCloseKey(key);
            return name;
        }

        // An instance's folder (portable: beside ModOrganizer.exe; else the global one last selected), its base folder
        // (base_directory, or the instance folder) and the game folder it manages.
        struct Instance { fs::path instanceDir,baseDir,gameDir; };
        inline std::optional<Instance> InstanceOf(const fs::path& exe) {
            std::error_code ec;
            const auto exeDir=exe.parent_path();
            const auto name=CurrentInstanceName();
            Instance i;
            if(fs::exists(exeDir/L"portable.txt",ec)) i.instanceDir=exeDir;
            else {
                wchar_t* local=nullptr; size_t size=0;
                const bool haveGlobal=!_wdupenv_s(&local,&size,L"LOCALAPPDATA") && local && *local && !name.empty();
                const fs::path globalDir=haveGlobal ? fs::path(local)/L"ModOrganizer"/name : fs::path();
                free(local);
                if(haveGlobal && fs::exists(globalDir/L"ModOrganizer.ini",ec)) i.instanceDir=globalDir;
                else if(fs::exists(exeDir/L"ModOrganizer.ini",ec)) i.instanceDir=exeDir;
                else return std::nullopt;
            }
            const auto ini=i.instanceDir/L"ModOrganizer.ini";
            if(!fs::exists(ini,ec)) return std::nullopt;
            auto resolve=[&](const fs::path& p) { return (p.empty() || p.is_absolute() ? p : i.instanceDir/p).lexically_normal().make_preferred(); };
            const auto base=ReadSetting(ini,"Settings","base_directory");
            i.baseDir=base.empty() ? i.instanceDir.lexically_normal().make_preferred() : resolve(base);
            i.gameDir=resolve(ReadSetting(ini,"General","gamePath"));
            return i;
        }
    }

    // %MO2%: the base folder of the instance that runs this game (gameDir). Only under MO2's virtual file system (usvfs in
    // the process); the instance that manages this game folder wins, else the one that started the game.
    inline Found Mo2(const fs::path& gameDir) {
        if(!GetModuleHandleW(L"usvfs_x64.dll")) return {{},"the game was not started from Mod Organizer 2"};
        bool parentFound=false;
        const auto exes=detail::ModOrganizers(parentFound);
        if(exes.empty()) return {{},"no running Mod Organizer 2 was found"};
        std::optional<detail::Instance> parent;
        std::error_code ec;
        for(size_t n=0;n<exes.size();++n) {
            const auto instance=detail::InstanceOf(exes[n]);
            if(!instance) continue;
            if(n==0 && parentFound) parent=instance;
            if(fs::equivalent(instance->gameDir,gameDir,ec))
                return {instance->baseDir,"the Mod Organizer 2 instance in "+detail::Utf8(instance->instanceDir)+", which manages this game"};
        }
        if(parent) return {parent->baseDir,"the Mod Organizer 2 instance in "+detail::Utf8(parent->instanceDir)+", which started the game"};
        return {{},"no Mod Organizer 2 instance manages "+detail::Utf8(gameDir)};
    }

    // %VORTEX%: the staging folder Vortex names in the deployment manifest it writes into Data (vortex.deployment.json).
    inline Found Vortex(const fs::path& dataDir) {
        std::error_code ec;
        std::vector<fs::path> manifests{dataDir/L"vortex.deployment.json"};
        for(const auto& entry:fs::directory_iterator(dataDir,ec)) {
            const auto name=entry.path().filename().wstring();
            if(name.size()>22 && detail::EqualsI(name.substr(0,18),L"vortex.deployment.") && detail::EqualsI(name.substr(name.size()-5),L".json") &&
               !detail::EqualsI(name,L"vortex.deployment.json"))
                manifests.push_back(entry.path());
        }
        for(const auto& manifest:manifests) {
            std::ifstream in(manifest,std::ios::binary);
            if(!in) continue;
            // Fast scan of the header chunk to extract "stagingPath" without DOM-parsing tens of megabytes of file entries.
            std::string head(65536,'\0');
            in.read(head.data(),static_cast<std::streamsize>(head.size()));
            head.resize(static_cast<size_t>(in.gcount()));
            std::string staging;
            if(const auto key=head.find("\"stagingPath\""); key!=std::string::npos) {
                const auto colon=head.find(':',key+13);
                const auto quote=colon!=std::string::npos ? head.find('"',colon+1) : std::string::npos;
                if(quote!=std::string::npos) {
                    size_t end=quote+1;
                    while(end<head.size() && head[end]!='"') end+=(head[end]=='\\' && end+1<head.size()) ? 2 : 1;
                    if(end<head.size()) {
                        const auto val=nlohmann::json::parse(head.substr(quote,end-quote+1),nullptr,false);
                        if(val.is_string()) staging=val.get<std::string>();
                    }
                }
            }
            if(staging.empty() && !in.eof()) {
                in.clear(); in.seekg(0);
                const auto parsed=nlohmann::json::parse(in,nullptr,false);
                if(parsed.is_object() && parsed.contains("stagingPath") && parsed["stagingPath"].is_string())
                    staging=parsed["stagingPath"].get<std::string>();
            }
            if(!staging.empty())
                return {fs::path(detail::Widen(staging)).lexically_normal().make_preferred(),
                        "Vortex's staging folder, from "+detail::Utf8(manifest.filename())};
        }
        return {{},"Vortex has not deployed this game (no vortex.deployment.json in Data)"};
    }

    // Replaces each %NAME% in text: MO2 and VORTEX (any case) through resolve, any other name by that environment variable.
    // problem names the first variable that could not be replaced (the text is then not usable); how lists what each was.
    // A '%' without a closing one is kept.
    struct Expanded { std::wstring text; std::string problem; std::vector<std::string> how; };
    inline Expanded Expand(std::wstring_view text,const std::function<Found(std::wstring_view)>& resolve) {
        Expanded out;
        for(size_t at=0;at<text.size();) {
            const auto open=text.find(L'%',at);
            const auto close=open==std::wstring_view::npos ? open : text.find(L'%',open+1);
            if(close==std::wstring_view::npos) { out.text.append(text.substr(at)); break; }
            out.text.append(text.substr(at,open-at));
            const auto name=text.substr(open+1,close-open-1);
            if(name.empty()) { out.text.push_back(L'%'); at=close+1; continue; }
            const auto label="%"+detail::Utf8(fs::path(std::wstring(name)))+"%";
            if(detail::EqualsI(name,L"MO2") || detail::EqualsI(name,L"VORTEX")) {
                const auto found=resolve(name);
                if(found.folder.empty()) { if(out.problem.empty()) out.problem=label+": "+found.how; }
                else { out.text.append(found.folder.wstring()); out.how.push_back(label+" is "+detail::Utf8(found.folder)+" ("+found.how+")"); }
            } else {
                wchar_t* value=nullptr; size_t size=0;
                const std::wstring key(name);
                if(key.empty() || _wdupenv_s(&value,&size,key.c_str()) || !value || !*value) {
                    if(out.problem.empty()) out.problem=label+": no such environment variable";
                } else out.text.append(value);
                free(value);
            }
            at=close+1;
        }
        return out;
    }
}
