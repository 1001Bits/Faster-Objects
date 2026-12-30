// Faster Objects (SkyrimPrecombines): precombined meshes and Hi-Z occlusion culling for Skyrim.
// Copyright (c) 2026 Asciimov. SPDX-License-Identifier: GPL-3.0-or-later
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

// What the runtime bake asks Windows about its threads and its cache drive: scheduling on any idle core (out of power
// throttling), the cache drive's kind and free space, and LZX compression of finished cache files. Header-only and free of
// game code. Every function answers "unknown" or false where Windows does not answer, and none throws.

#include <windows.h>
#include <winioctl.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

namespace BakeSystem {
    namespace fs = std::filesystem;

    namespace detail {
        inline std::string Utf8(const fs::path& p) {
            try { const auto t=p.u8string(); return std::string(t.begin(),t.end()); } catch(...) { return {}; }
        }
        inline bool EqualsI(const std::wstring& a,const wchar_t* b) { return CompareStringOrdinal(a.c_str(),-1,b,-1,TRUE)==CSTR_EQUAL; }

        // Power throttling as processthreadsapi.h declares it (THREAD_ and PROCESS_POWER_THROTTLING_STATE share this layout).
        // The information classes are ThreadPowerThrottling (3) and ProcessPowerThrottling (4); declared here because the
        // SDK hides them below some _WIN32_WINNT targets.
        struct PowerThrottlingState { ULONG version, controlMask, stateMask; };
        constexpr ULONG kPowerThrottlingVersion = 1;
        constexpr ULONG kExecutionSpeed = 0x1;
        constexpr int kThreadPowerThrottling = 3;
        constexpr int kProcessPowerThrottling = 4;
        using SetThreadInformationFn = BOOL (WINAPI*)(HANDLE,int,LPVOID,DWORD);
        using SetProcessInformationFn = BOOL (WINAPI*)(HANDLE,int,LPVOID,DWORD);

        // Resolved at run time, so the DLL loads on a Windows without them (both are kernel32 exports since Windows 8; the
        // classes need Windows 10 1709, older systems refuse the call, which is harmless).
        inline FARPROC Kernel32(const char* name) {
            const HMODULE kernel=GetModuleHandleW(L"kernel32.dll");
            return kernel ? GetProcAddress(kernel,name) : nullptr;
        }

        // The volume's device (\\.\Volume{...} without the trailing separator), opened for queries only.
        inline HANDLE OpenVolume(const std::wstring& root) {
            wchar_t name[MAX_PATH]{};
            if(!GetVolumeNameForVolumeMountPointW(root.c_str(),name,MAX_PATH)) return INVALID_HANDLE_VALUE;
            std::wstring device(name);
            if(!device.empty() && device.back()==L'\\') device.pop_back();
            return CreateFileW(device.c_str(),0,FILE_SHARE_READ|FILE_SHARE_WRITE,nullptr,OPEN_EXISTING,0,nullptr);
        }
    }

    // Lets the calling thread run on any idle core at its own priority: Windows 11 keeps a low-priority thread of a hybrid
    // processor on its efficiency cores (EcoQoS), where a busy game can leave it ready but unscheduled for minutes. The
    // priority still puts the game first. False when Windows has no such control or refuses it.
    inline bool AnyCoreThread() noexcept {
        static const auto set=reinterpret_cast<detail::SetThreadInformationFn>(detail::Kernel32("SetThreadInformation"));
        if(!set) return false;
        detail::PowerThrottlingState state{detail::kPowerThrottlingVersion,detail::kExecutionSpeed,0};
        return set(GetCurrentThread(),detail::kThreadPowerThrottling,&state,sizeof state)!=FALSE;
    }

    // The same for a whole child process (every thread it starts), given a handle with PROCESS_SET_INFORMATION access.
    inline bool AnyCoreProcess(HANDLE process) noexcept {
        static const auto set=reinterpret_cast<detail::SetProcessInformationFn>(detail::Kernel32("SetProcessInformation"));
        if(!set || !process) return false;
        detail::PowerThrottlingState state{detail::kPowerThrottlingVersion,detail::kExecutionSpeed,0};
        return set(process,detail::kProcessPowerThrottling,&state,sizeof state)!=FALSE;
    }

    // The folder, or its nearest existing parent (the cache folder's subfolders may not exist yet).
    inline fs::path NearestExisting(const fs::path& folder) noexcept {
        try {
            std::error_code ec;
            fs::path at=fs::absolute(folder,ec);
            if(ec) return {};
            while(!at.empty() && !fs::exists(at,ec) && at!=at.root_path()) at=at.parent_path();
            return at;
        } catch(...) { return {}; }
    }

    // Bytes the game may still write on the drive of folder (quotas included); none when Windows does not answer.
    inline std::optional<uint64_t> FreeBytes(const fs::path& folder) noexcept {
        try {
            const auto at=NearestExisting(folder);
            if(at.empty()) return std::nullopt;
            ULARGE_INTEGER available{};
            if(!GetDiskFreeSpaceExW(at.c_str(),&available,nullptr,nullptr)) return std::nullopt;
            return available.QuadPart;
        } catch(...) { return std::nullopt; }
    }

    // What Windows says about the drive a folder is on. Fields stay false (fileSystem empty) where Windows does not answer.
    struct DriveInfo {
        bool network=false;      // a mapped drive or a network share
        bool removable=false;    // removable media, or a disk on the USB, SD or MMC bus
        bool seekPenalty=false;  // a spinning hard disk (the storage stack reports a seek penalty)
        std::wstring fileSystem; // "NTFS", "exFAT", "FAT32", "ReFS", ...
    };

    inline DriveInfo QueryDrive(const fs::path& folder) noexcept {
        DriveInfo info;
        try {
            const auto at=NearestExisting(folder);
            if(at.empty()) return info;
            wchar_t root[MAX_PATH]{};
            if(!GetVolumePathNameW(at.c_str(),root,MAX_PATH)) return info;
            const std::wstring rootText(root);
            const UINT type=GetDriveTypeW(root);
            info.network=type==DRIVE_REMOTE || (rootText.rfind(L"\\\\",0)==0 && rootText.rfind(L"\\\\?\\",0)!=0);
            info.removable=type==DRIVE_REMOVABLE;
            wchar_t fileSystem[MAX_PATH+1]{};
            if(GetVolumeInformationW(root,nullptr,0,nullptr,nullptr,nullptr,fileSystem,MAX_PATH+1)) info.fileSystem=fileSystem;
            if(info.network) return info;
            const HANDLE volume=detail::OpenVolume(rootText);
            if(volume==INVALID_HANDLE_VALUE) return info;
            struct VolumeGuard { HANDLE h; ~VolumeGuard() { CloseHandle(h); } } guard{volume};
            DWORD returned=0;
            STORAGE_PROPERTY_QUERY query{};
            query.QueryType=PropertyStandardQuery;
            query.PropertyId=StorageDeviceSeekPenaltyProperty;
            DEVICE_SEEK_PENALTY_DESCRIPTOR penalty{};
            if(DeviceIoControl(volume,IOCTL_STORAGE_QUERY_PROPERTY,&query,sizeof query,&penalty,sizeof penalty,&returned,nullptr) &&
               returned>=sizeof penalty)
                info.seekPenalty=penalty.IncursSeekPenalty!=FALSE;
            query.PropertyId=StorageDeviceProperty;
            std::vector<std::byte> buffer(1024);
            if(DeviceIoControl(volume,IOCTL_STORAGE_QUERY_PROPERTY,&query,sizeof query,buffer.data(),static_cast<DWORD>(buffer.size()),&returned,nullptr) &&
               returned>=sizeof(STORAGE_DEVICE_DESCRIPTOR)) {
                const auto* device=reinterpret_cast<const STORAGE_DEVICE_DESCRIPTOR*>(buffer.data());
                if(device->BusType==BusTypeUsb || device->BusType==BusTypeSd || device->BusType==BusTypeMmc) info.removable=true;
                if(device->RemovableMedia) info.removable=true;
            }
        } catch(...) {}
        return info;
    }

    inline bool IsNtfs(const DriveInfo& info) { return detail::EqualsI(info.fileSystem,L"NTFS"); }

    // One line for the player when the drive is a poor place for the cache (it is read while cells load), else empty. The
    // first that applies: network share, removable or USB drive, hard disk, a file system other than NTFS.
    inline std::string DriveWarning(const DriveInfo& info,const fs::path& folder) {
        const auto where=detail::Utf8(folder);
        if(info.network)
            return "The runtime bake cache folder "+where+" is on a network drive: cells may load slowly in game. A folder on a local SSD "
                   "is best (sCacheFolder in SkyrimPrecombines.ini).";
        if(info.removable)
            return "The runtime bake cache folder "+where+" is on a USB or removable drive: cells may load slowly in game, and the cache "
                   "is lost to the game while the drive is unplugged. A folder on an internal SSD is best (sCacheFolder in SkyrimPrecombines.ini).";
        if(info.seekPenalty)
            return "The runtime bake cache folder "+where+" is on a hard disk: cells may load slower in game. A folder on an SSD is best "
                   "(sCacheFolder in SkyrimPrecombines.ini).";
        if(!info.fileSystem.empty() && !IsNtfs(info))
            return "The runtime bake cache folder "+where+" is on a "+detail::Utf8(fs::path(info.fileSystem))+" drive, not NTFS: its files "
                   "cannot be stored compressed and take more space. An NTFS drive is best (sCacheFolder in SkyrimPrecombines.ini).";
        return {};
    }

    // Stores a finished file LZX-compressed through Windows' file-backed compression (WOF, as "compact /exe:lzx" does); it
    // reads back unchanged through any reader. The bytes it takes on disk afterwards, or none when the file system refuses
    // (the file then stays as it was). The caller must be the only one with the file open for writing.
    inline std::optional<uint64_t> StoreCompressed(const fs::path& file) noexcept {
        try {
#ifdef FSCTL_SET_EXTERNAL_BACKING
            constexpr DWORD kSetExternalBacking = FSCTL_SET_EXTERNAL_BACKING;
#else
            constexpr DWORD kSetExternalBacking = CTL_CODE(FILE_DEVICE_FILE_SYSTEM,195,METHOD_BUFFERED,FILE_SPECIAL_ACCESS);
#endif
            // WOF_EXTERNAL_INFO {version 1, WOF_PROVIDER_FILE 2} then FILE_PROVIDER_EXTERNAL_INFO_V1 {version 1,
            // FILE_PROVIDER_COMPRESSION_LZX 1, no flags}.
            struct { ULONG wofVersion, provider, fileVersion, algorithm, flags; } info{1,2,1,1,0};
            const HANDLE h=CreateFileW(file.c_str(),GENERIC_READ|FILE_WRITE_ATTRIBUTES,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_SEQUENTIAL_SCAN,nullptr);
            if(h==INVALID_HANDLE_VALUE) return std::nullopt;
            DWORD returned=0;
            const bool ok=DeviceIoControl(h,kSetExternalBacking,&info,sizeof info,nullptr,0,&returned,nullptr)!=0;
            CloseHandle(h);
            if(!ok) return std::nullopt;
            DWORD high=0;
            const DWORD low=GetCompressedFileSizeW(file.c_str(),&high);
            if(low==INVALID_FILE_SIZE && GetLastError()!=NO_ERROR) return std::nullopt;
            return (static_cast<uint64_t>(high)<<32)|low;
        } catch(...) { return std::nullopt; }
    }
}
