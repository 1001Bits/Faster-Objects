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

#include "CrashLog.h"

#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstring>

// Fatal unhandled-exception logger: uses SetUnhandledExceptionFilter (never first-chance VEH) and raw WriteFile with
// static/stack buffers so it never allocates on the CRT heap, acquires spdlog locks, or runs heavy work on stack overflow.
namespace CrashLog {
    namespace {
        std::atomic<int> logged{0};
        LPTOP_LEVEL_EXCEPTION_FILTER previousFilter=nullptr;
        wchar_t crashPath[MAX_PATH]{};

        void WriteRaw(HANDLE file,const char* text) {
            if(file==INVALID_HANDLE_VALUE || !text) return;
            DWORD written=0;
            WriteFile(file,text,static_cast<DWORD>(std::strlen(text)),&written,nullptr);
        }

        void FormatAddress(std::uintptr_t address,bool allowModuleLookup,char* out,size_t cap) {
            if(allowModuleLookup) {
                HMODULE module{};
                if(GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                      reinterpret_cast<LPCWSTR>(address),&module) && module) {
                    wchar_t path[MAX_PATH]{};
                    const DWORD len=GetModuleFileNameW(module,path,MAX_PATH);
                    if(len>0 && len<MAX_PATH) {
                        const wchar_t* base=path;
                        for(DWORD i=0;i<len;++i) if(path[i]==L'\\' || path[i]==L'/') base=path+i+1;
                        char name[128]{};
                        size_t n=0;
                        while(*base && n+1<sizeof(name)) { name[n++]=*base<128 ? static_cast<char>(*base) : '?'; ++base; }
                        std::snprintf(out,cap,"%s+0x%llx",name,static_cast<unsigned long long>(address-reinterpret_cast<std::uintptr_t>(module)));
                        return;
                    }
                }
            }
            std::snprintf(out,cap,"0x%llx",static_cast<unsigned long long>(address));
        }

        bool Executable(std::uintptr_t address) {
            MEMORY_BASIC_INFORMATION info{};
            if(!VirtualQuery(reinterpret_cast<LPCVOID>(address),&info,sizeof(info)) || info.State!=MEM_COMMIT) return false;
            return (info.Protect&(PAGE_EXECUTE|PAGE_EXECUTE_READ|PAGE_EXECUTE_READWRITE|PAGE_EXECUTE_WRITECOPY))!=0 && info.Type==MEM_IMAGE;
        }

        LONG WINAPI UnhandledHandler(EXCEPTION_POINTERS* info) {
            if(info && info->ExceptionRecord && info->ContextRecord && logged.fetch_add(1)<4) {
                const auto* record=info->ExceptionRecord;
                const auto* context=info->ContextRecord;
                const bool stackOverflow=record->ExceptionCode==EXCEPTION_STACK_OVERFLOW;
                HANDLE file=crashPath[0] ? CreateFileW(crashPath,FILE_APPEND_DATA,FILE_SHARE_READ,nullptr,OPEN_ALWAYS,FILE_ATTRIBUTE_NORMAL,nullptr)
                                         : INVALID_HANDLE_VALUE;
                if(file!=INVALID_HANDLE_VALUE) {
                    char line[512]{};
                    char where[160]{};
                    FormatAddress(static_cast<std::uintptr_t>(context->Rip),!stackOverflow,where,sizeof(where));
                    if(record->ExceptionCode==EXCEPTION_ACCESS_VIOLATION && record->NumberParameters>=2) {
                        const char* op=record->ExceptionInformation[0]==0 ? "read" : record->ExceptionInformation[0]==1 ? "write" : "execute";
                        std::snprintf(line,sizeof(line),"Unhandled exception 0x%08x on thread %lu at %s (%s 0x%llx)\r\n",
                            static_cast<unsigned>(record->ExceptionCode),static_cast<unsigned long>(GetCurrentThreadId()),where,op,
                            static_cast<unsigned long long>(record->ExceptionInformation[1]));
                    } else {
                        std::snprintf(line,sizeof(line),"Unhandled exception 0x%08x on thread %lu at %s\r\n",
                            static_cast<unsigned>(record->ExceptionCode),static_cast<unsigned long>(GetCurrentThreadId()),where);
                    }
                    WriteRaw(file,line);
                    std::snprintf(line,sizeof(line),"  rax=0x%llx rbx=0x%llx rcx=0x%llx rdx=0x%llx rsi=0x%llx rdi=0x%llx rbp=0x%llx rsp=0x%llx\r\n",
                        static_cast<unsigned long long>(context->Rax),static_cast<unsigned long long>(context->Rbx),
                        static_cast<unsigned long long>(context->Rcx),static_cast<unsigned long long>(context->Rdx),
                        static_cast<unsigned long long>(context->Rsi),static_cast<unsigned long long>(context->Rdi),
                        static_cast<unsigned long long>(context->Rbp),static_cast<unsigned long long>(context->Rsp));
                    WriteRaw(file,line);
                    std::snprintf(line,sizeof(line),"  r8=0x%llx r9=0x%llx r10=0x%llx r11=0x%llx r12=0x%llx r13=0x%llx r14=0x%llx r15=0x%llx\r\n",
                        static_cast<unsigned long long>(context->R8),static_cast<unsigned long long>(context->R9),
                        static_cast<unsigned long long>(context->R10),static_cast<unsigned long long>(context->R11),
                        static_cast<unsigned long long>(context->R12),static_cast<unsigned long long>(context->R13),
                        static_cast<unsigned long long>(context->R14),static_cast<unsigned long long>(context->R15));
                    WriteRaw(file,line);
                    if(!stackOverflow) {
                        const auto* tib=reinterpret_cast<const NT_TIB*>(NtCurrentTeb());
                        const auto low=reinterpret_cast<std::uintptr_t>(tib->StackLimit),high=reinterpret_cast<std::uintptr_t>(tib->StackBase);
                        const auto start=static_cast<std::uintptr_t>(context->Rsp);
                        const auto end=std::min<std::uintptr_t>(high,start+0x3000);
                        int found=0;
                        for(auto slot=start;slot+8<=end && found<24;slot+=8) {
                            if(slot<low) continue;
                            const auto value=*reinterpret_cast<const std::uintptr_t*>(slot);
                            if(Executable(value)) {
                                FormatAddress(value,true,where,sizeof(where));
                                std::snprintf(line,sizeof(line),"  stack[rsp+0x%llx] %s\r\n",static_cast<unsigned long long>(slot-start),where);
                                WriteRaw(file,line);
                                ++found;
                            }
                        }
                    }
                    FlushFileBuffers(file);
                    CloseHandle(file);
                }
            }
            return previousFilter ? previousFilter(info) : EXCEPTION_CONTINUE_SEARCH;
        }
    }

    void Install() {
        if(auto dir=SKSE::log::log_directory()) {
            const auto path=(*dir/"SkyrimPrecombines-crash.log").wstring();
            if(path.size()<MAX_PATH) std::wmemcpy(crashPath,path.c_str(),path.size()+1);
        }
        previousFilter=SetUnhandledExceptionFilter(UnhandledHandler);
        logger::info("Crash logging installed");
    }
}
