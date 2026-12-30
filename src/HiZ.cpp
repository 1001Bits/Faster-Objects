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

#include "HiZ.h"

#include <algorithm>
#include <bit>
#include <emmintrin.h>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <utility>

namespace HiZ {
    Mat4 Mat4::Identity() {
        Mat4 out;
        for(int i=0;i<4;++i) out.m[i][i]=1.f;
        return out;
    }

    Mat4 Multiply(const Mat4& a,const Mat4& b) {
        Mat4 out;
        for(int r=0;r<4;++r) for(int c=0;c<4;++c) {
            float sum=0.f;
            for(int k=0;k<4;++k) sum+=a.m[r][k]*b.m[k][c];
            out.m[r][c]=sum;
        }
        return out;
    }

    Mat4 Transpose(const Mat4& a) {
        Mat4 out;
        for(int r=0;r<4;++r) for(int c=0;c<4;++c) out.m[r][c]=a.m[c][r];
        return out;
    }

    Mat4d ToDouble(const Mat4& a) {
        Mat4d out;
        for(int r=0;r<4;++r) for(int c=0;c<4;++c) out.m[r][c]=a.m[r][c];
        return out;
    }

    Mat4 ToFloat(const Mat4d& a) {
        Mat4 out;
        for(int r=0;r<4;++r) for(int c=0;c<4;++c) out.m[r][c]=static_cast<float>(a.m[r][c]);
        return out;
    }

    Mat4d Multiply(const Mat4d& a,const Mat4d& b) {
        Mat4d out;
        for(int r=0;r<4;++r) for(int c=0;c<4;++c) {
            double sum=0.0;
            for(int k=0;k<4;++k) sum+=a.m[r][k]*b.m[k][c];
            out.m[r][c]=sum;
        }
        return out;
    }

    // Gauss-Jordan elimination with partial pivoting, in double precision: world coordinates reach
    // hundreds of thousands of units, and the inverse feeds every reprojected texel.
    bool Invert(const Mat4d& in,Mat4d& out) {
        double a[4][8];
        for(int r=0;r<4;++r) for(int c=0;c<4;++c) {
            if(!std::isfinite(in.m[r][c])) return false;
            a[r][c]=in.m[r][c]; a[r][c+4]=r==c ? 1.0:0.0;
        }
        for(int col=0;col<4;++col) {
            int pivot=col;
            for(int r=col+1;r<4;++r) if(std::abs(a[r][col])>std::abs(a[pivot][col])) pivot=r;
            if(!(std::abs(a[pivot][col])>=1e-12) || !std::isfinite(a[pivot][col])) return false;
            if(pivot!=col) for(int c=0;c<8;++c) std::swap(a[pivot][c],a[col][c]);
            const double scale=1.0/a[col][col];
            for(int c=0;c<8;++c) a[col][c]*=scale;
            for(int r=0;r<4;++r) {
                if(r==col) continue;
                const double factor=a[r][col];
                if(factor!=0.0) for(int c=0;c<8;++c) a[r][c]-=factor*a[col][c];
            }
        }
        for(int r=0;r<4;++r) for(int c=0;c<4;++c) out.m[r][c]=a[r][c+4];
        return true;
    }

    bool Invert(const Mat4& in,Mat4& out) {
        Mat4d inverse;
        if(!Invert(ToDouble(in),inverse)) return false;
        out=ToFloat(inverse);
        return true;
    }

    bool Reprojection(const Mat4d& current,const Mat4d& captured,Mat4& out) {
        Mat4d inverse;
        if(!Invert(captured,inverse)) return false;
        const Mat4d r=Multiply(current,inverse);
        const bool same=std::memcmp(&current,&captured,sizeof(Mat4d))==0;
        for(int i=0;i<4;++i) for(int j=0;j<4;++j) {
            if(!std::isfinite(r.m[i][j])) return false;
            if(same && std::abs(r.m[i][j]-(i==j ? 1.0:0.0))>1e-6) return false;
        }
        out=ToFloat(r);
        return true;
    }

    Mat4 Relative(const Mat4d& worldToClip,const std::array<float,3>& origin) {
        Mat4d out=worldToClip;
        const auto& m=worldToClip.m;
        for(int r=0;r<4;++r) out.m[r][3]=m[r][3]+m[r][0]*double(origin[0])+m[r][1]*double(origin[1])+m[r][2]*double(origin[2]);
        return ToFloat(out);
    }

    bool ScreenRect(const Mat4& worldToClip,const float c[3],float radius,float rect[4]) {
        if(!(radius>=0.f)) return false;
        const auto& m=worldToClip.m;
        float norm[4];
        for(int r=0;r<4;++r) norm[r]=std::sqrt(m[r][0]*m[r][0]+m[r][1]*m[r][1]+m[r][2]*m[r][2]);
        const float cx=m[0][0]*c[0]+m[0][1]*c[1]+m[0][2]*c[2]+m[0][3];
        const float cy=m[1][0]*c[0]+m[1][1]*c[1]+m[1][2]*c[2]+m[1][3];
        const float cw=m[3][0]*c[0]+m[3][1]*c[1]+m[3][2]*c[2]+m[3][3];
        // Over the sphere each clip component varies by at most radius times its row length (as in Pyramid::Occluded).
        const float wmin=cw-radius*norm[3],wmax=cw+radius*norm[3];
        if(!(wmin>1.f)) return false;
        const auto range=[&](float v,float r,float& lo,float& hi) {
            const float a=(v-r)/wmin,b=(v-r)/wmax,d=(v+r)/wmin,e=(v+r)/wmax;
            lo=std::min({a,b,d,e}); hi=std::max({a,b,d,e});
        };
        range(cx,radius*norm[0],rect[0],rect[2]);
        range(cy,radius*norm[1],rect[1],rect[3]);
        return true;
    }

    float FarthestW(const Mat4& worldToClip,const float c[3],float radius) {
        const auto& m=worldToClip.m;
        const float norm=std::sqrt(m[3][0]*m[3][0]+m[3][1]*m[3][1]+m[3][2]*m[3][2]);
        return m[3][0]*c[0]+m[3][1]*c[1]+m[3][2]*c[2]+m[3][3]+radius*norm;
    }

    Mat4 FromTransform(const float r[3][3],float scale,const float t[3]) {
        Mat4 out;
        for(int i=0;i<3;++i) {
            for(int j=0;j<3;++j) out.m[i][j]=r[i][j]*scale;
            out.m[i][3]=t[i];
        }
        out.m[3][3]=1.f;
        return out;
    }

    uint32_t Pyramid::Build(const Grid& grid,const Mat4& worldToClip,const DepthModel& depth,const std::array<float,3>& eye,float nearExempt,
                            const Mat4d* exact) {
        return BuildImpl(grid,worldToClip,depth,eye,nearExempt,nullptr,exact);
    }

    uint32_t Pyramid::Build(const Grid& grid,const Mat4& worldToClip,const DepthModel& depth,const std::array<float,3>& eye,float nearExempt,
                            const Both& both,const Mat4d* exact) {
        return BuildImpl(grid,worldToClip,depth,eye,nearExempt,&both,exact);
    }

    uint32_t Pyramid::BuildImpl(const Grid& grid,const Mat4& worldToClip,const DepthModel& depth,const std::array<float,3>& eye,float nearExempt,
                                const Both* both,const Mat4d* exact) {
        depth_=depth; eye_=eye; nearExempt_=nearExempt;
        ready_=false;
        const uint32_t w=grid.width,h=grid.height;
        // One matrix takes a captured texel (NDC x, y and depth) straight to the current clip space, composed in double
        // (see Mat4d).
        Mat4 r;
        const Mat4d current=exact ? *exact : ToDouble(worldToClip),captured=grid.hasExact ? grid.exact : ToDouble(grid.worldToClip);
        // Keep clip_ relative to eye_ (rotation and projection only) so float32 clip coordinates keep full precision
        // far from the world origin (Fort Amol ~100k units).
        clip_=Relative(current,eye);
        for(int row=0;row<4;++row) rowNorm_[row]=std::sqrt(clip_.m[row][0]*clip_.m[row][0]+clip_.m[row][1]*clip_.m[row][1]+clip_.m[row][2]*clip_.m[row][2]);
        if(!w || !h || grid.depth.size()!=size_t(w)*h || !Reprojection(current,captured,r)) return 0;
        const bool moved=std::memcmp(&current,&captured,sizeof(Mat4d))!=0;
        if(widths_.empty() || widths_[0]!=w || heights_[0]!=h) {
            levels_.clear(); widths_.clear(); heights_.clear();
            uint32_t lw=w,lh=h;
            while(true) {
                levels_.emplace_back(size_t(lw)*lh); widths_.push_back(lw); heights_.push_back(lh);
                if(lw==1 && lh==1) break;
                lw=std::max(1u,(lw+1)/2); lh=std::max(1u,(lh+1)/2);
            }
            levelCount_=std::min(levels_.size(),kMaxLevels);
            for(size_t i=0;i<levelCount_;++i) { levelPtr_[i]=levels_[i].data(); levelW_[i]=widths_[i]; levelH_[i]=heights_[i]; }
        }
        uint32_t landed=0;
        if(!moved) {
            // Still view: every valid texel lands on itself without reprojection rounding drift (which otherwise shifts
            // far-plane depths by up to 1e-6 NDC) or scatter/scratch overhead.
            const size_t total=size_t(w)*h;
            const float* src=grid.depth.data();
            float* dst=levels_[0].data();
            const __m128 zero=_mm_setzero_ps(),one=_mm_set1_ps(1.f);
            size_t i=0;
            for(;i+4<=total;i+=4) {
                const __m128 d=_mm_loadu_ps(src+i);
                const __m128 valid=_mm_and_ps(_mm_cmplt_ps(d,one),_mm_cmpge_ps(d,zero));
                const int mask=_mm_movemask_ps(valid);
                landed+=static_cast<uint32_t>(std::popcount(static_cast<unsigned>(mask)));
                _mm_storeu_ps(dst+i,_mm_or_ps(_mm_and_ps(valid,d),_mm_andnot_ps(valid,one)));
            }
            for(;i<total;++i) {
                const float d=src[i];
                if(d>=0.f && d<1.f) { dst[i]=d; ++landed; }
                else dst[i]=1.f;
            }
        } else {
            // Moved view: land into a 1-texel border ring and take the 3x3 farthest to avoid disocclusion leaks.
            const uint32_t ring=1u,pw=w+2u*ring,ph=h+2u*ring;
            const float fring=1.f,fpw=static_cast<float>(pw),fph=static_cast<float>(ph);
            auto& landing=padded_;
            landing.assign(size_t(pw)*ph,-1.f);
            if(both) scratch_.assign(size_t(pw)*ph,-1.f);
            else if(scratch_.size()<size_t(w)*ph) scratch_.resize(size_t(w)*ph);
            const float fw=static_cast<float>(w),fh=static_cast<float>(h),step=2.f/fw;
            const auto rows=[&](uint32_t yBegin,uint32_t yEnd,std::vector<float>& level,uint32_t& count) {
                const __m128 one=_mm_set1_ps(1.f),zero=_mm_setzero_ps(),half=_mm_set1_ps(.5f),wMin=_mm_set1_ps(1e-4f);
                const __m128 vfw=_mm_set1_ps(fw),vfh=_mm_set1_ps(fh),lanes=_mm_setr_ps(0.f,1.f,2.f,3.f),vstep=_mm_set1_ps(step);
                const __m128 vfring=_mm_set1_ps(fring),vfpw=_mm_set1_ps(fpw),vfph=_mm_set1_ps(fph);
                __m128 a[4],b[4];
                for(int k=0;k<4;++k) { a[k]=_mm_set1_ps(r.m[k][0]); b[k]=_mm_set1_ps(r.m[k][2]); }
                alignas(16) float zs[4];
                alignas(16) int32_t ixs[4],iys[4];
                float* levelData=level.data();
                for(uint32_t y=yBegin;y<yEnd;++y) {
                    const float ny=1.f-(y+.5f)*2.f/fh;
                    const float* row=grid.depth.data()+size_t(y)*w;
                    float rc[4];
                    for(int k=0;k<4;++k) rc[k]=r.m[k][1]*ny+r.m[k][3];
                    const __m128 c0=_mm_set1_ps(rc[0]),c1=_mm_set1_ps(rc[1]),c2=_mm_set1_ps(rc[2]),c3=_mm_set1_ps(rc[3]);
                    uint32_t x=0;
                    for(;x+4<=w;x+=4) {
                        const __m128 d=_mm_loadu_ps(row+x);
                        __m128 valid=_mm_and_ps(_mm_cmplt_ps(d,one),_mm_cmpge_ps(d,zero));
                        if(!_mm_movemask_ps(valid)) continue;
                        const __m128 nx=_mm_sub_ps(_mm_mul_ps(_mm_add_ps(_mm_set1_ps(static_cast<float>(x)+.5f),lanes),vstep),one);
                        const __m128 cw=_mm_add_ps(_mm_add_ps(_mm_mul_ps(a[3],nx),_mm_mul_ps(b[3],d)),c3);
                        valid=_mm_and_ps(valid,_mm_cmpgt_ps(cw,wMin));
                        const __m128 inv=_mm_div_ps(one,cw);
                        const __m128 z=_mm_mul_ps(_mm_add_ps(_mm_add_ps(_mm_mul_ps(a[2],nx),_mm_mul_ps(b[2],d)),c2),inv);
                        // Add fring BEFORE bounds checking so IEEE-754 rounding at 2^k boundaries can never produce ix == pw.
                        const __m128 pxs=_mm_add_ps(_mm_mul_ps(_mm_add_ps(_mm_mul_ps(_mm_mul_ps(_mm_add_ps(_mm_add_ps(_mm_mul_ps(a[0],nx),_mm_mul_ps(b[0],d)),c0),inv),half),half),vfw),vfring);
                        const __m128 pys=_mm_add_ps(_mm_mul_ps(_mm_sub_ps(half,_mm_mul_ps(_mm_mul_ps(_mm_add_ps(_mm_add_ps(_mm_mul_ps(a[1],nx),_mm_mul_ps(b[1],d)),c1),inv),half)),vfh),vfring);
                        valid=_mm_and_ps(valid,_mm_and_ps(_mm_cmpge_ps(z,zero),_mm_cmplt_ps(z,one)));
                        valid=_mm_and_ps(valid,_mm_and_ps(_mm_and_ps(_mm_cmpge_ps(pxs,zero),_mm_cmplt_ps(pxs,vfpw)),
                                                          _mm_and_ps(_mm_cmpge_ps(pys,zero),_mm_cmplt_ps(pys,vfph))));
                        const int mask=_mm_movemask_ps(valid);
                        if(!mask) continue;
                        _mm_store_ps(zs,z);
                        _mm_store_si128(reinterpret_cast<__m128i*>(ixs),_mm_cvttps_epi32(pxs));
                        _mm_store_si128(reinterpret_cast<__m128i*>(iys),_mm_cvttps_epi32(pys));
                        for(int lane=0;lane<4;++lane) if(mask&(1<<lane)) {
                            const uint32_t ix=static_cast<uint32_t>(ixs[lane]),iy=static_cast<uint32_t>(iys[lane]);
                            if(ix<pw && iy<ph) {
                                float& target=levelData[size_t(iy)*pw+ix];
                                target=std::max(target,zs[lane]);
                                ++count;
                            }
                        }
                    }
                    for(;x<w;++x) {
                        const float d=row[x];
                        if(!(d<1.f) || d<0.f) continue;
                        const float nx=(x+.5f)*step-1.f;
                        const float cw=r.m[3][0]*nx+r.m[3][2]*d+rc[3];
                        if(!(cw>1e-4f)) continue;
                        const float inv=1.f/cw;
                        const float z=(r.m[2][0]*nx+r.m[2][2]*d+rc[2])*inv;
                        if(!(z>=0.f && z<1.f)) continue;
                        const float pxs=((r.m[0][0]*nx+r.m[0][2]*d+rc[0])*inv*.5f+.5f)*fw+fring;
                        const float pys=(.5f-(r.m[1][0]*nx+r.m[1][2]*d+rc[1])*inv*.5f)*fh+fring;
                        if(!(pxs>=0.f && pys>=0.f && pxs<fpw && pys<fph)) continue;
                        const uint32_t ix=static_cast<uint32_t>(static_cast<int32_t>(pxs));
                        const uint32_t iy=static_cast<uint32_t>(static_cast<int32_t>(pys));
                        if(ix<pw && iy<ph) {
                            float& target=levelData[size_t(iy)*pw+ix];
                            target=std::max(target,z);
                            ++count;
                        }
                    }
                }
            };
            const __m128 zero=_mm_setzero_ps(),one=_mm_set1_ps(1.f);
            if(both) {
                uint32_t landedFirst=0,landedSecond=0;
                const uint32_t middle=h/2;
                (*both)([&] { rows(0,middle,landing,landedFirst); },[&] { rows(middle,h,scratch_,landedSecond); });
                landed=landedFirst+landedSecond;
                // Fuse merge of the two scatter halves with sentinel (-1 -> 1) replacement.
                const size_t total=landing.size();
                float* l=landing.data();
                const float* s=scratch_.data();
                size_t i=0;
                for(;i+4<=total;i+=4) {
                    const __m128 v=_mm_max_ps(_mm_loadu_ps(l+i),_mm_loadu_ps(s+i));
                    const __m128 neg=_mm_cmplt_ps(v,zero);
                    _mm_storeu_ps(l+i,_mm_or_ps(_mm_and_ps(neg,one),_mm_andnot_ps(neg,v)));
                }
                for(;i<total;++i) {
                    const float v=std::max(l[i],s[i]);
                    l[i]=v<0.f ? 1.f : v;
                }
            } else {
                rows(0,h,landing,landed);
                const size_t total=landing.size();
                float* l=landing.data();
                size_t i=0;
                for(;i+4<=total;i+=4) {
                    const __m128 v=_mm_loadu_ps(l+i);
                    const __m128 neg=_mm_cmplt_ps(v,zero);
                    _mm_storeu_ps(l+i,_mm_or_ps(_mm_and_ps(neg,one),_mm_andnot_ps(neg,v)));
                }
                for(;i<total;++i) if(l[i]<0.f) l[i]=1.f;
            }
            // The 3x3 farthest in two SSE passes: across each padded row into scratch_ (now free), then down into level 0.
            for(uint32_t y=0;y<ph;++y) {
                const float* in=landing.data()+size_t(y)*pw;
                float* out=scratch_.data()+size_t(y)*w;
                uint32_t x=0;
                for(;x+4<=w;x+=4)
                    _mm_storeu_ps(out+x,_mm_max_ps(_mm_max_ps(_mm_loadu_ps(in+x),_mm_loadu_ps(in+x+1)),_mm_loadu_ps(in+x+2)));
                for(;x<w;++x) out[x]=std::max(std::max(in[x],in[x+1]),in[x+2]);
            }
            float* level=levels_[0].data();
            for(uint32_t y=0;y<h;++y) {
                const float* r0=scratch_.data()+size_t(y)*w;
                const float* r1=r0+w;
                const float* r2=r1+w;
                float* dst=level+size_t(y)*w;
                uint32_t x=0;
                for(;x+4<=w;x+=4)
                    _mm_storeu_ps(dst+x,_mm_max_ps(_mm_max_ps(_mm_loadu_ps(r0+x),_mm_loadu_ps(r1+x)),_mm_loadu_ps(r2+x)));
                for(;x<w;++x) dst[x]=std::max(std::max(r0[x],r1[x]),r2[x]);
            }
        }
        for(size_t i=1;i<levels_.size();++i) {
            const uint32_t pw=widths_[i-1],ph=heights_[i-1],nw=widths_[i],nh=heights_[i];
            const float* prev=levels_[i-1].data();
            float* next=levels_[i].data();
            const uint32_t pairs=pw/2;
            for(uint32_t y=0;y<nh;++y) {
                const uint32_t y0=std::min(2*y,ph-1),y1=std::min(2*y+1,ph-1);
                const float* r0=prev+size_t(y0)*pw;
                const float* r1=prev+size_t(y1)*pw;
                float* dst=next+size_t(y)*nw;
                uint32_t x=0;
                for(;x+4<=pairs;x+=4) {
                    const __m128 a=_mm_max_ps(_mm_loadu_ps(r0+2*x),_mm_loadu_ps(r1+2*x));
                    const __m128 b=_mm_max_ps(_mm_loadu_ps(r0+2*x+4),_mm_loadu_ps(r1+2*x+4));
                    const __m128 even=_mm_shuffle_ps(a,b,_MM_SHUFFLE(2,0,2,0));
                    const __m128 odd=_mm_shuffle_ps(a,b,_MM_SHUFFLE(3,1,3,1));
                    _mm_storeu_ps(dst+x,_mm_max_ps(even,odd));
                }
                for(;x<nw;++x) {
                    const uint32_t x0=std::min(2*x,pw-1),x1=std::min(2*x+1,pw-1);
                    dst[x]=std::max(std::max(r0[x0],r0[x1]),std::max(r1[x0],r1[x1]));
                }
            }
        }
        ready_=true;
        return landed;
    }

    size_t Pyramid::SelectLevel(uint32_t tx0,uint32_t ty0,uint32_t tx1,uint32_t ty1) const {
        const uint32_t span=std::max(tx1-tx0,ty1-ty0);
        size_t level=span>=4u ? std::min<size_t>(static_cast<size_t>(std::bit_width(span))-2u,levelCount_-1u) : 0u;
        if(level+1u<levelCount_ && ((tx1>>level)-(tx0>>level)>=4u || (ty1>>level)-(ty0>>level)>=4u)) ++level;
        return level;
    }

    float Pyramid::MaxOver(size_t level,uint32_t x0,uint32_t y0,uint32_t x1,uint32_t y1) const {
        const float* data=levelPtr_[level];
        const uint32_t w=levelW_[level];
        float out=0.f;
        for(uint32_t y=y0;y<=y1;++y) {
            const float* row=data+size_t(y)*w;
            for(uint32_t x=x0;x<=x1;++x) out=std::max(out,row[x]);
        }
        return out;
    }

    bool Pyramid::OccludedRect(uint32_t tx0,uint32_t ty0,uint32_t tx1,uint32_t ty1,float wmin,float margin) const {
        const size_t level=SelectLevel(tx0,ty0,tx1,ty1);
        const float* data=levelPtr_[level];
        const uint32_t w=levelW_[level];
        const uint32_t x0=tx0>>level,y0=ty0>>level,x1=tx1>>level,y1=ty1>>level;
        const float ceiling=std::min(1.f,depth_.a);
        // Conservative early-exit NDC ceiling: any texel at or beyond this cannot satisfy wmin > ViewDepth(z)*1.001 + 1 + margin.
        float early=ceiling;
        const float avail=wmin-1.f-margin;
        if(depth_.b<0.f && avail>0.f) early=std::min(ceiling,depth_.a+depth_.b*1.001f/avail+1e-5f);
        float occluder=0.f;
        for(uint32_t y=y0;y<=y1;++y) {
            const float* row=data+size_t(y)*w;
            for(uint32_t x=x0;x<=x1;++x) {
                const float v=row[x];
                if(!(v<early)) return false;
                if(v>occluder) occluder=v;
            }
        }
        if(!(occluder<depth_.a) || occluder>=1.f) return false;
        return wmin>depth_.ViewDepth(occluder)*1.001f+1.f+margin;
    }

    bool Pyramid::Occluded(const float c[3],float radius) const {
        if(!ready_ || !(radius>=0.f)) return false;
        const float ex=c[0]-eye_[0],ey=c[1]-eye_[1],ez=c[2]-eye_[2];
        const float limit=nearExempt_+radius;
        if(limit>0.f && !(ex*ex+ey*ey+ez*ez>=limit*limit)) return false;
        const auto& m=clip_.m;
        const float cx=m[0][0]*ex+m[0][1]*ey+m[0][2]*ez+m[0][3];
        const float cy=m[1][0]*ex+m[1][1]*ey+m[1][2]*ez+m[1][3];
        const float cw=m[3][0]*ex+m[3][1]*ey+m[3][2]*ez+m[3][3];
        // Over the sphere each clip component varies by at most radius times its row length.
        const float xr=radius*rowNorm_[0],yr=radius*rowNorm_[1],wr=radius*rowNorm_[3];
        const float wmin=cw-wr,wmax=cw+wr;
        if(!(wmin>1.f)) return false;  // reaches the near plane or lies behind the eye
        const auto range=[&](float v,float r,float& lo,float& hi) {
            const float a=v-r,b=v+r;
            lo=a>=0.f ? a/wmax : a/wmin;
            hi=b>=0.f ? b/wmin : b/wmax;
        };
        float x0,x1,y0,y1;
        range(cx,xr,x0,x1); range(cy,yr,y0,y1);
        if(!(x1>=-1.f && x0<=1.f && y1>=-1.f && y0<=1.f)) return false;  // off screen or NaN: frustum culling decides
        x0=std::max(x0,-1.f); x1=std::min(x1,1.f); y0=std::max(y0,-1.f); y1=std::min(y1,1.f);
        const uint32_t w=levelW_[0],h=levelH_[0];
        const auto texel=[](float v,uint32_t size) { return std::min(size-1,static_cast<uint32_t>(std::max(0.f,v*size))); };
        const uint32_t tx0=texel(x0*.5f+.5f,w),tx1=texel(x1*.5f+.5f,w);
        const uint32_t ty0=texel(.5f-y1*.5f,h),ty1=texel(.5f-y0*.5f,h);
        return OccludedRect(tx0,ty0,tx1,ty1,wmin,0.f);
    }

    bool Pyramid::OccludedBox(const float c[3],const float a[3][3]) const {
        if(!ready_) return false;
        // The eye's distance to the box: its offset along each axis beyond that axis' half-length (squared, no sqrt).
        const float dx=c[0]-eye_[0],dy=c[1]-eye_[1],dz=c[2]-eye_[2];
        float outside2=0.f;
        for(int i=0;i<3;++i) {
            const float len2=a[i][0]*a[i][0]+a[i][1]*a[i][1]+a[i][2]*a[i][2];
            if(!(len2>0.f)) return false;
            const float proj=std::fabs(dx*a[i][0]+dy*a[i][1]+dz*a[i][2]);
            if(proj>len2) { const float excess=proj-len2; outside2+=(excess*excess)/len2; }
        }
        if(nearExempt_>0.f && !(outside2>=nearExempt_*nearExempt_)) return false;
        const auto& m=clip_.m;
        const auto value=[&](int r) { return m[r][0]*dx+m[r][1]*dy+m[r][2]*dz+m[r][3]; };
        const auto extent=[&](int r) {
            float sum=0.f;
            for(int i=0;i<3;++i) sum+=std::fabs(m[r][0]*a[i][0]+m[r][1]*a[i][1]+m[r][2]*a[i][2]);
            return sum;
        };
        const float cx=value(0),cy=value(1),cw=value(3);
        const float xr=extent(0),yr=extent(1),wr=extent(3);
        const float wmin=cw-wr,wmax=cw+wr;
        if(!(wmin>1.f)) return false;  // reaches the near plane or lies behind the eye
        const auto range=[&](float v,float r,float& lo,float& hi) {
            const float lowest=v-r,highest=v+r;
            lo=lowest>=0.f ? lowest/wmax : lowest/wmin;
            hi=highest>=0.f ? highest/wmin : highest/wmax;
        };
        float x0,x1,y0,y1;
        range(cx,xr,x0,x1); range(cy,yr,y0,y1);
        if(!(x1>=-1.f && x0<=1.f && y1>=-1.f && y0<=1.f)) return false;  // off screen or NaN: frustum culling decides
        x0=std::max(x0,-1.f); x1=std::min(x1,1.f); y0=std::max(y0,-1.f); y1=std::min(y1,1.f);
        const uint32_t w=levelW_[0],h=levelH_[0];
        const auto texel=[](float v,uint32_t size) { return std::min(size-1,static_cast<uint32_t>(std::max(0.f,v*size))); };
        const uint32_t tx0=texel(x0*.5f+.5f,w),tx1=texel(x1*.5f+.5f,w);
        const uint32_t ty0=texel(.5f-y1*.5f,h),ty1=texel(.5f-y0*.5f,h);
        return OccludedRect(tx0,ty0,tx1,ty1,wmin,0.f);
    }

    bool Pyramid::CapsuleUnseen(const float a[3],const float b[3],float radius,float margin) const {
        if(!ready_ || !(radius>=0.f) || !(margin>=0.f)) return false;
        const float ax=a[0]-eye_[0],ay=a[1]-eye_[1],az=a[2]-eye_[2];
        const float bx=b[0]-eye_[0],by=b[1]-eye_[1],bz=b[2]-eye_[2];
        const auto& m=clip_.m;
        float ca[4],cb[4];
        for(int r=0;r<4;++r) {
            ca[r]=m[r][0]*ax+m[r][1]*ay+m[r][2]*az+m[r][3];
            cb[r]=m[r][0]*bx+m[r][1]*by+m[r][2]*bz+m[r][3];
        }
        // The frustum's side, top, bottom and near planes in clip space (NDC depth 0 at the near plane): w + x, w - x,
        // w + y, w - y and z are not negative inside. The capsule lies wholly outside a plane when both end spheres do.
        const auto outside=[&](float sx,int r,float sw) {
            float n[3];
            for(int i=0;i<3;++i) n[i]=sw*m[3][i]+sx*m[r][i];
            const float reach=radius*std::sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
            return sw*ca[3]+sx*ca[r]< -reach && sw*cb[3]+sx*cb[r]< -reach;
        };
        if(outside(1.f,0,1.f) || outside(-1.f,0,1.f) || outside(1.f,1,1.f) || outside(-1.f,1,1.f) || outside(1.f,2,0.f)) return true;
        // The eye's distance to the segment (squared, no sqrt).
        const float ab[3]={bx-ax,by-ay,bz-az},ae[3]={-ax,-ay,-az};
        const float length2=ab[0]*ab[0]+ab[1]*ab[1]+ab[2]*ab[2];
        const float t=length2>0.f ? std::clamp((ae[0]*ab[0]+ae[1]*ab[1]+ae[2]*ab[2])/length2,0.f,1.f) : 0.f;
        const float dx=ae[0]-t*ab[0],dy=ae[1]-t*ab[1],dz=ae[2]-t*ab[2];
        const float limit=nearExempt_+radius;
        if(limit>0.f && !(dx*dx+dy*dy+dz*dz>=limit*limit)) return false;
        const float wr=radius*rowNorm_[3];
        const float wminA=ca[3]-wr,wmaxA=ca[3]+wr,wminB=cb[3]-wr,wmaxB=cb[3]+wr;
        if(!(wminA>1.f) || !(wminB>1.f)) return false;  // reaches the near plane or lies behind the eye
        const auto range=[](float v,float r,float wmin,float wmax,float& lo,float& hi) {
            const float lowest=v-r,highest=v+r;
            lo=lowest>=0.f ? lowest/wmax : lowest/wmin;
            hi=highest>=0.f ? highest/wmin : highest/wmax;
        };
        const float xr=radius*rowNorm_[0],yr=radius*rowNorm_[1];
        float x0,x1,y0,y1,u0,u1,v0,v1;
        range(ca[0],xr,wminA,wmaxA,x0,x1); range(ca[1],yr,wminA,wmaxA,y0,y1);
        range(cb[0],xr,wminB,wmaxB,u0,u1); range(cb[1],yr,wminB,wmaxB,v0,v1);
        if(!std::isfinite(x0) || !std::isfinite(x1) || !std::isfinite(y0) || !std::isfinite(y1) ||
           !std::isfinite(u0) || !std::isfinite(u1) || !std::isfinite(v0) || !std::isfinite(v1)) return false;
        x0=std::min(x0,u0); x1=std::max(x1,u1); y0=std::min(y0,v0); y1=std::max(y1,v1);
        if(x1<-1.f || x0>1.f || y1<-1.f || y0>1.f) return true;  // in front of the eye and off screen
        x0=std::max(x0,-1.f); x1=std::min(x1,1.f); y0=std::max(y0,-1.f); y1=std::min(y1,1.f);
        const uint32_t w=levelW_[0],h=levelH_[0];
        const auto texel=[](float v,uint32_t size) { return std::min(size-1,static_cast<uint32_t>(std::max(0.f,v*size))); };
        const uint32_t tx0=texel(x0*.5f+.5f,w),tx1=texel(x1*.5f+.5f,w);
        const uint32_t ty0=texel(.5f-y1*.5f,h),ty1=texel(.5f-y0*.5f,h);
        return OccludedRect(tx0,ty0,tx1,ty1,std::min(wminA,wminB),margin);
    }

    bool Pyramid::OccludedReference(const float c[3],float radius) const {
        if(!ready_ || !(radius>=0.f)) return false;
        const float ex=c[0]-eye_[0],ey=c[1]-eye_[1],ez=c[2]-eye_[2];
        if(std::sqrt(ex*ex+ey*ey+ez*ez)-radius<nearExempt_) return false;
        const auto& m=clip_.m;
        const float cx=m[0][0]*ex+m[0][1]*ey+m[0][2]*ez+m[0][3];
        const float cy=m[1][0]*ex+m[1][1]*ey+m[1][2]*ez+m[1][3];
        const float cw=m[3][0]*ex+m[3][1]*ey+m[3][2]*ez+m[3][3];
        // Over the sphere each clip component varies by at most radius times its row length.
        const float xr=radius*rowNorm_[0],yr=radius*rowNorm_[1],wr=radius*rowNorm_[3];
        const float wmin=cw-wr,wmax=cw+wr;
        if(!(wmin>1.f)) return false;  // reaches the near plane or lies behind the eye
        const auto range=[&](float v,float r,float& lo,float& hi) {
            const float a=(v-r)/wmin,b=(v-r)/wmax,d=(v+r)/wmin,e=(v+r)/wmax;
            lo=std::min({a,b,d,e}); hi=std::max({a,b,d,e});
        };
        float x0,x1,y0,y1;
        range(cx,xr,x0,x1); range(cy,yr,y0,y1);
        if(!(x1>=-1.f && x0<=1.f && y1>=-1.f && y0<=1.f)) return false;  // off screen: frustum culling decides
        x0=std::max(x0,-1.f); x1=std::min(x1,1.f); y0=std::max(y0,-1.f); y1=std::min(y1,1.f);
        const uint32_t w=widths_[0],h=heights_[0];
        const auto texel=[](float v,uint32_t size) { return std::min(size-1,static_cast<uint32_t>(std::max(0.f,v*size))); };
        uint32_t tx0=texel(x0*.5f+.5f,w),tx1=texel(x1*.5f+.5f,w);
        uint32_t ty0=texel(.5f-y1*.5f,h),ty1=texel(.5f-y0*.5f,h);
        size_t level=0;
        while(level+1<levels_.size() && ((tx1>>level)-(tx0>>level)>=4 || (ty1>>level)-(ty0>>level)>=4)) ++level;
        const float occluder=MaxOver(level,tx0>>level,ty0>>level,tx1>>level,ty1>>level);
        if(!(occluder<depth_.a) || occluder>=1.f) return false;  // something in the rectangle is far or unknown
        // Compare in view depth: NDC depth is too compressed near the far plane for a fixed tolerance.
        return wmin>depth_.ViewDepth(occluder)*1.001f+1.f;
    }

    Pyramid::Explanation Pyramid::Explain(const float c[3],float radius) const {
        Explanation out;
        if(!ready_ || !(radius>=0.f)) { out.why="no pyramid"; return out; }
        const float ex=c[0]-eye_[0],ey=c[1]-eye_[1],ez=c[2]-eye_[2];
        out.distance=std::sqrt(ex*ex+ey*ey+ez*ez);
        if(out.distance-radius<nearExempt_) { out.why="near the eye"; return out; }
        const auto& m=clip_.m;
        const float cx=m[0][0]*ex+m[0][1]*ey+m[0][2]*ez+m[0][3];
        const float cy=m[1][0]*ex+m[1][1]*ey+m[1][2]*ez+m[1][3];
        const float cw=m[3][0]*ex+m[3][1]*ey+m[3][2]*ez+m[3][3];
        const float xr=radius*rowNorm_[0],yr=radius*rowNorm_[1],wr=radius*rowNorm_[3];
        const float wmin=cw-wr,wmax=cw+wr;
        out.wmin=wmin;
        if(!(wmin>1.f)) { out.why="reaches the near plane"; return out; }
        const auto range=[&](float v,float r,float& lo,float& hi) {
            const float a=v-r,b=v+r;
            lo=a>=0.f ? a/wmax : a/wmin;
            hi=b>=0.f ? b/wmin : b/wmax;
        };
        float x0,x1,y0,y1;
        range(cx,xr,x0,x1); range(cy,yr,y0,y1);
        if(!(x1>=-1.f && x0<=1.f && y1>=-1.f && y0<=1.f)) { out.why="off screen"; return out; }
        x0=std::max(x0,-1.f); x1=std::min(x1,1.f); y0=std::max(y0,-1.f); y1=std::min(y1,1.f);
        const uint32_t w=widths_[0],h=heights_[0];
        const auto texel=[](float v,uint32_t size) { return std::min(size-1,static_cast<uint32_t>(std::max(0.f,v*size))); };
        out.tx0=texel(x0*.5f+.5f,w); out.tx1=texel(x1*.5f+.5f,w);
        out.ty0=texel(.5f-y1*.5f,h); out.ty1=texel(.5f-y0*.5f,h);
        size_t level=0;
        while(level+1<levels_.size() && ((out.tx1>>level)-(out.tx0>>level)>=4 || (out.ty1>>level)-(out.ty0>>level)>=4)) ++level;
        out.level=static_cast<uint32_t>(level);
        out.occluder=MaxOver(level,out.tx0>>level,out.ty0>>level,out.tx1>>level,out.ty1>>level);
        if(!(out.occluder<depth_.a) || out.occluder>=1.f) { out.why="far or unknown depth in the rectangle"; return out; }
        out.occluderView=depth_.ViewDepth(out.occluder);
        out.hidden=wmin>out.occluderView*1.001f+1.f;
        out.why=out.hidden ? "every texel nearer than the sphere" : "a texel behind the sphere's nearest point";
        return out;
    }

    namespace {
        uint64_t Mix(const void* object) {
            uint64_t h=reinterpret_cast<uintptr_t>(object);
            h^=h>>33; h*=0xff51afd7ed558ccdull; h^=h>>33; h*=0xc4ceb9fe1a85ec53ull; h^=h>>33;
            return h;
        }
    }
    uint64_t VisibleCache::Hash(const void* object) { return Mix(object); }
    VisibleCache::VisibleCache(uint32_t slotsLog2) : slots_(new std::atomic<uint64_t>[size_t(1)<<slotsLog2]()),shift_(64-slotsLog2) {}
    bool VisibleCache::Skip(const void* object,uint32_t frame) const {
        const uint64_t h=Hash(object);
        const uint64_t entry=slots_[h>>shift_].load(std::memory_order_relaxed);
        return static_cast<uint32_t>(entry>>32)==(static_cast<uint32_t>(h)|1u) && static_cast<int32_t>(static_cast<uint32_t>(entry)-frame)>0;
    }
    void VisibleCache::Visible(const void* object,uint32_t frame,uint32_t interval) {
        if(interval<2) return;
        const uint64_t h=Hash(object);
        const uint32_t until=frame+1u+static_cast<uint32_t>((h>>40)%interval);
        slots_[h>>shift_].store(uint64_t(static_cast<uint32_t>(h)|1u)<<32|until,std::memory_order_relaxed);
    }

    VerdictCache::VerdictCache(uint32_t slotsLog2) : slots_(new std::atomic<uint64_t>[size_t(1)<<slotsLog2]()),shift_(64-slotsLog2) {}
    VerdictCache::Cached VerdictCache::Look(const void* object,const void* bound,uint32_t frame,uint32_t epoch) const {
        const uint64_t h=Mix(object);
        const size_t first=static_cast<size_t>(h>>shift_);
        bool matchedHidden=false;
        for(const size_t index:{first,first^1u}) {
            const uint64_t entry=slots_[index].load(std::memory_order_relaxed);
            if(Remaining(entry,frame)<=0) continue;
            const auto key=static_cast<uint32_t>(entry>>32);
            const uint32_t kind=static_cast<uint32_t>(entry)&3u;
            if(kind==kKindHidden) {
                if(key==HiddenKey(h,bound,epoch)) matchedHidden=true;
                continue;
            }
            if(kind==kKindNone) continue;
            if(key==PlainKey(h)) return kind==kKindVisible ? Cached::Visible : Cached::NotCandidate;
            if(kind==kKindNotCandidate && key==SettledKey(h)) return Cached::Settled;
        }
        return matchedHidden ? Cached::Hidden : Cached::None;
    }
    void VerdictCache::Settled(const void* object,uint32_t frame,uint32_t interval) {
        if(interval<2) return;
        const uint64_t h=Mix(object);
        const uint32_t key=SettledKey(h);
        Place(h,frame,key,uint64_t(key)<<32|UntilOf(h,frame,interval)<<2|kKindNotCandidate);
    }
    void VerdictCache::Hidden(const void* object,const void* bound,uint32_t frame,uint32_t interval,uint32_t epoch) {
        if(interval<2) return;
        const uint64_t h=Mix(object);
        const uint32_t key=HiddenKey(h,bound,epoch);
        Place(h,frame,key,uint64_t(key)<<32|UntilOf(h,frame,interval)<<2|kKindHidden);
    }
    void VerdictCache::Plain(const void* object,uint32_t frame,uint32_t interval,uint32_t kind) {
        if(interval<2) return;
        const uint64_t h=Mix(object);
        Place(h,frame,PlainKey(h),uint64_t(PlainKey(h))<<32|UntilOf(h,frame,interval)<<2|kind);
    }
    // The object's own slot first (its plain key or the key being stored), then a free one, then the one running out sooner.
    void VerdictCache::Place(uint64_t h,uint32_t frame,uint32_t key,uint64_t value) {
        const size_t first=static_cast<size_t>(h>>shift_),second=first^1u;
        const uint64_t a=slots_[first].load(std::memory_order_relaxed),b=slots_[second].load(std::memory_order_relaxed);
        const auto owns=[&](uint64_t entry) {
            const auto stored=static_cast<uint32_t>(entry>>32);
            return (static_cast<uint32_t>(entry)&3u)!=kKindNone && (stored==key || stored==PlainKey(h) || stored==SettledKey(h));
        };
        size_t target;
        if(owns(a)) target=first;
        else if(owns(b)) target=second;
        else if(Remaining(a,frame)<=0) target=first;
        else if(Remaining(b,frame)<=0) target=second;
        else target=Remaining(a,frame)<=Remaining(b,frame) ? first : second;
        slots_[target].store(value,std::memory_order_relaxed);
    }
    uint32_t VerdictCache::UntilOf(uint64_t h,uint32_t frame,uint32_t interval) {
        const auto phase=static_cast<uint32_t>((h>>40)%interval);
        return (frame+(interval-(frame+phase)%interval))&0x3FFFFFFFu;
    }
    uint32_t VerdictCache::Until(const void* object,uint32_t frame,uint32_t interval) { return UntilOf(Mix(object),frame,interval); }
    uint32_t VerdictCache::HiddenKey(uint64_t h,const void* bound,uint32_t epoch) {
        uint32_t v[4];
        std::memcpy(v,bound,sizeof v);
        const uint64_t mixed=h^(uint64_t(v[0])*0x9E3779B97F4A7C15ull)^(uint64_t(v[1])*0xC2B2AE3D27D4EB4Full)^(uint64_t(v[2])*0x165667B19E3779F9ull)^
                             (uint64_t(v[3])*0xFF51AFD7ED558CCDull)^(uint64_t(epoch)*0xC4CEB9FE1A85EC53ull);
        return static_cast<uint32_t>(mixed>>32)|1u;
    }

    bool MakePlanes(const Mat4d& worldToClip,const std::array<float,3>& eye,Planes& out) {
        out=Planes{};
        out.eye=eye;
        const auto& m=worldToClip.m;
        // Rows of clip = m * p: inside when w + x >= 0, w - x >= 0, w + y >= 0, w - y >= 0, z >= 0, w - z >= 0.
        const double rows[6][4]={
            {m[3][0]+m[0][0],m[3][1]+m[0][1],m[3][2]+m[0][2],m[3][3]+m[0][3]},
            {m[3][0]-m[0][0],m[3][1]-m[0][1],m[3][2]-m[0][2],m[3][3]-m[0][3]},
            {m[3][0]+m[1][0],m[3][1]+m[1][1],m[3][2]+m[1][2],m[3][3]+m[1][3]},
            {m[3][0]-m[1][0],m[3][1]-m[1][1],m[3][2]-m[1][2],m[3][3]-m[1][3]},
            {m[2][0],m[2][1],m[2][2],m[2][3]},
            {m[3][0]-m[2][0],m[3][1]-m[2][1],m[3][2]-m[2][2],m[3][3]-m[2][3]},
        };
        for(int k=0;k<6;++k) {
            const double length=std::sqrt(rows[k][0]*rows[k][0]+rows[k][1]*rows[k][1]+rows[k][2]*rows[k][2]);
            if(!(length>0.0) || !std::isfinite(length) || !std::isfinite(rows[k][3])) {
                out=Planes{};
                out.eye=eye;
                out.all=true;
                return false;
            }
            // In world space n . p + d; relative to the eye n . (p - eye) + (d + n . eye), in double so a far-out eye keeps
            // its precision.
            const double nx=rows[k][0]/length,ny=rows[k][1]/length,nz=rows[k][2]/length,d=rows[k][3]/length;
            out.nx[k]=static_cast<float>(nx); out.ny[k]=static_cast<float>(ny); out.nz[k]=static_cast<float>(nz);
            out.d[k]=static_cast<float>(d+nx*eye[0]+ny*eye[1]+nz*eye[2]);
        }
        return true;
    }

    Planes Widened(const Planes& planes,float by) {
        Planes out=planes;
        for(int k=0;k<6;++k) out.d[k]+=by;
        return out;
    }

    Planes ShadowPlanes(const Planes& view,float side,float farDistance) {
        Planes out=Widened(view,side);
        // Relative to the eye the far plane is n . p + d with n against the view direction and d its distance.
        if(!out.all && std::isfinite(farDistance) && farDistance+side<out.d[kFarPlane]) out.d[kFarPlane]=farDistance+side;
        return out;
    }

    bool MakeSweep(const float light[3],Sweep& out) {
        if(!light || !std::isfinite(light[0]) || !std::isfinite(light[1]) || !std::isfinite(light[2])) return false;
        const float length=std::sqrt(light[0]*light[0]+light[1]*light[1]+light[2]*light[2]);
        if(!(length>0.5f && length<2.f)) return false;
        const float sign=light[2]>0.f ? -1.f : 1.f;
        for(int k=0;k<3;++k) out.dir[k]=light[k]/length*sign;
        out.sinElevation=-out.dir[2];
        out.oneWay=out.sinElevation>=kFlatSun;
        return true;
    }

    float SweepLength(const Sweep& sweep,float height,float relief,float maxLength) {
        const float rise=std::max(sweep.sinElevation,kFlatSun);
        const float length=(std::max(height,0.f)+relief)/rise;
        return std::isfinite(length) ? std::min(length,maxLength) : maxLength;
    }

    bool SphereSweepTouches(const Planes& planes,const float center[3],float radius,const Sweep& sweep,float length,float slack) {
        if(planes.all || !(radius>=0.f) || !(length>=0.f) || !(slack>=0.f)) return true;
        const float px=center[0]-planes.eye[0],py=center[1]-planes.eye[1],pz=center[2]-planes.eye[2],reach=-(radius+slack);
        for(int k=0;k<6;++k) {
            // How far the sweep moves the centre along this plane's normal at most: down the light max(0, n . dir), both ways |n . dir|.
            const float dot=planes.nx[k]*sweep.dir[0]+planes.ny[k]*sweep.dir[1]+planes.nz[k]*sweep.dir[2];
            const float along=(sweep.oneWay ? std::max(0.f,dot) : std::abs(dot))*length;
            if(planes.nx[k]*px+planes.ny[k]*py+planes.nz[k]*pz+planes.d[k]+along<reach) return false;
        }
        return true;
    }

    float ViewShiftPixels(const Mat4d& from,const Mat4d& to,const DepthModel& model,float viewDepth,uint32_t width,uint32_t height) {
        constexpr float kNever=std::numeric_limits<float>::infinity();
        Mat4d inverse;
        if(!Invert(from,inverse)) return kNever;
        const double z=model.Ndc(viewDepth);
        if(!std::isfinite(z)) return kNever;
        constexpr double kPoints[5][2]={{0.0,0.0},{-0.9,-0.9},{0.9,-0.9},{-0.9,0.9},{0.9,0.9}};
        double worst=0.0;
        for(const auto& point:kPoints) {
            const double in[4]={point[0],point[1],z,1.0};
            double world[4],clip[4];
            for(int i=0;i<4;++i) world[i]=inverse.m[i][0]*in[0]+inverse.m[i][1]*in[1]+inverse.m[i][2]*in[2]+inverse.m[i][3]*in[3];
            if(world[3]==0.0) return kNever;
            for(int i=0;i<3;++i) world[i]/=world[3];
            for(int i=0;i<4;++i) clip[i]=to.m[i][0]*world[0]+to.m[i][1]*world[1]+to.m[i][2]*world[2]+to.m[i][3];
            if(!(clip[3]>0.0)) return kNever;
            const double dx=std::abs(clip[0]/clip[3]-point[0])*0.5*width;
            const double dy=std::abs(clip[1]/clip[3]-point[1])*0.5*height;
            if(!std::isfinite(dx) || !std::isfinite(dy)) return kNever;
            worst=std::max(worst,std::max(dx,dy));
        }
        return std::isfinite(worst) ? static_cast<float>(worst) : kNever;
    }

    ShownFrames::ShownFrames(uint32_t slotsLog2) : slots_(new std::atomic<uint64_t>[size_t(1)<<slotsLog2]()),shift_(64-slotsLog2) {}
    void ShownFrames::Shown(const void* object,uint32_t frame) {
        const uint64_t h=Mix(object);
        slots_[h>>shift_].store(uint64_t(static_cast<uint32_t>(h)|1u)<<32|frame,std::memory_order_relaxed);
    }
    uint32_t ShownFrames::Last(const void* object) const {
        const uint64_t h=Mix(object);
        const uint64_t entry=slots_[h>>shift_].load(std::memory_order_relaxed);
        return static_cast<uint32_t>(entry>>32)==(static_cast<uint32_t>(h)|1u) ? static_cast<uint32_t>(entry) : 0u;
    }

    bool YieldGate::Step(uint32_t tested,uint32_t culled) {
        if(!(minYield>0.f) || interval<2 || burst<1) return true;
        if(tested>=minTests) {
            const bool poor=static_cast<float>(culled)<minYield*static_cast<float>(tested);
            if(!probing) {
                low=poor ? low+1 : 0;
                if(low>=lowFrames) { probing=true; frame=0; }
            } else if(!poor) {
                probing=false; low=0;
            }
        }
        if(!probing) return true;
        return (frame++%interval)<burst;
    }

    uint32_t YieldGate::FramesToNextTest() const {
        if(!(minYield>0.f) || interval<2 || burst<1 || !probing) return 0;
        const uint32_t at=frame%interval;
        return at<burst ? 0u : interval-at;
    }
}
