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

#include <d3d11.h>

#include <atomic>
#include <cstdint>

// Diagnostics: the GPU time of one span of commands per frame, from timestamp queries read back several frames later
// without waiting (D3D11_ASYNC_GETDATA_DONOTFLUSH). A frame whose slot has not come back yet is not measured. One
// thread only (the render thread), except Totals, which any thread may read.
class GpuTimer {
public:
    GpuTimer()=default;
    GpuTimer(const GpuTimer&)=delete;
    GpuTimer& operator=(const GpuTimer&)=delete;
    void Begin(ID3D11Device* device,ID3D11DeviceContext* context) {
        if(open_) {
            context->End(frames_[next_].disjoint);
            open_=false;
        }
        Collect(context);
        auto& f=frames_[next_];
        if(f.pending) return;
        if(!f.disjoint) {
            D3D11_QUERY_DESC desc{D3D11_QUERY_TIMESTAMP_DISJOINT,0};
            const bool okDisjoint=SUCCEEDED(device->CreateQuery(&desc,&f.disjoint));
            desc.Query=D3D11_QUERY_TIMESTAMP;
            const bool okBegin=okDisjoint && SUCCEEDED(device->CreateQuery(&desc,&f.begin));
            const bool okEnd=okBegin && SUCCEEDED(device->CreateQuery(&desc,&f.end));
            if(!okEnd) {
                if(f.end) { f.end->Release(); f.end=nullptr; }
                if(f.begin) { f.begin->Release(); f.begin=nullptr; }
                if(f.disjoint) { f.disjoint->Release(); f.disjoint=nullptr; }
                return;
            }
        }
        if(!f.begin || !f.end) return;
        context->Begin(f.disjoint);
        context->End(f.begin);
        open_=true;
    }
    void End(ID3D11DeviceContext* context) {
        if(!open_) return;
        auto& f=frames_[next_];
        context->End(f.end);
        context->End(f.disjoint);
        f.pending=true;
        next_=(next_+1)%kFrames;
        open_=false;
    }
    // Milliseconds summed over the spans measured since the previous call, and their number.
    void Take(double& ms,uint32_t& spans) { ms=sum_; spans=count_; sum_=0.0; count_=0; }
    // Nanoseconds and spans measured since the start (a timing window differences two reads); any thread.
    void Totals(uint64_t& nanos,uint64_t& spans) const {
        for(;;) {
            const uint32_t s1=totalsSeq_.load(std::memory_order_acquire);
            if(s1&1u) continue;
            const uint64_t n=totalNanos_.load(std::memory_order_relaxed);
            const uint64_t c=totalSpans_.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            if(totalsSeq_.load(std::memory_order_relaxed)==s1) { nanos=n; spans=c; return; }
        }
    }

private:
    static constexpr int kFrames=8;
    struct Frame { ID3D11Query* disjoint{}; ID3D11Query* begin{}; ID3D11Query* end{}; bool pending=false; };
    void Collect(ID3D11DeviceContext* context) {
        for(auto& f:frames_) {
            if(!f.pending) continue;
            D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disjoint{};
            UINT64 begin=0,end=0;
            const HRESULT hd=context->GetData(f.disjoint,&disjoint,sizeof(disjoint),D3D11_ASYNC_GETDATA_DONOTFLUSH);
            if(hd==S_FALSE) continue;
            if(FAILED(hd)) { f.pending=false; continue; }
            const HRESULT hb=context->GetData(f.begin,&begin,sizeof(begin),D3D11_ASYNC_GETDATA_DONOTFLUSH);
            if(hb==S_FALSE) continue;
            if(FAILED(hb)) { f.pending=false; continue; }
            const HRESULT he=context->GetData(f.end,&end,sizeof(end),D3D11_ASYNC_GETDATA_DONOTFLUSH);
            if(he==S_FALSE) continue;
            f.pending=false;
            if(FAILED(he) || disjoint.Disjoint || !disjoint.Frequency || end<begin) continue;
            const double ms=double(end-begin)*1000.0/double(disjoint.Frequency);
            sum_+=ms;
            ++count_;
            const uint32_t seq=totalsSeq_.load(std::memory_order_relaxed);
            totalsSeq_.store(seq+1u,std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_release);
            totalNanos_.store(totalNanos_.load(std::memory_order_relaxed)+static_cast<uint64_t>(ms*1.0e6+0.5),std::memory_order_relaxed);
            totalSpans_.store(totalSpans_.load(std::memory_order_relaxed)+1,std::memory_order_relaxed);
            totalsSeq_.store(seq+2u,std::memory_order_release);
        }
    }
    Frame frames_[kFrames];
    int next_=0;
    bool open_=false;
    double sum_=0.0;
    uint32_t count_=0;
    std::atomic<uint32_t> totalsSeq_{0};
    std::atomic<uint64_t> totalNanos_{0}, totalSpans_{0};
};
