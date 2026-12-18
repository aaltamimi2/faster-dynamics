// Scalar, auditable CUDA oracle for the native engine and L5/L6 ablations.
// Use one thread per i atom or bonded interaction. All energy and atomic
// pressure sums are in double precision. The particle update is float32.
#ifndef GMX5X_ASTRA_REF_KERNELS_CUH
#define GMX5X_ASTRA_REF_KERNELS_CUH
#include "astra_step.cuh"
#include "astra_pbc.cuh"
#include <cfloat>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace gmx5x::ref
{
__device__ __forceinline__ float3 image(const float4& a,const float4& b,const double* box)
{
    float3 d = make_float3(a.x-b.x,a.y-b.y,a.z-b.z);
    d.x -= rintf(d.x/static_cast<float>(box[0]))*static_cast<float>(box[0]);
    d.y -= rintf(d.y/static_cast<float>(box[1]))*static_cast<float>(box[1]);
    d.z -= rintf(d.z/static_cast<float>(box[2]))*static_cast<float>(box[2]);
    return d;
}
__device__ __forceinline__ float dot3(float3 a,float3 b)
{
    return a.x*b.x+a.y*b.y+a.z*b.z;
}
__device__ __forceinline__ float3 scale(float a,float3 x)
{
    return make_float3(a*x.x,a*x.y,a*x.z);
}
__device__ __forceinline__ float3 plus3(float3 x,float3 y)
{
    return make_float3(x.x+y.x,x.y+y.y,x.z+y.z);
}
__device__ __forceinline__ float3 cross3(float3 a,float3 b)
{
    return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
}
__device__ __forceinline__ void addForce(const CgStep& s,int i,float3 f)
{
    if (!(isfinite(f.x)&&isfinite(f.y)&&isfinite(f.z))) atomicOr(s.failure,2);
    atomicAdd(&s.slots.f[i].x,f.x);
    atomicAdd(&s.slots.f[i].y,f.y);
    atomicAdd(&s.slots.f[i].z,f.z);
}
__device__ __forceinline__ void moment(double (&v)[6],float3 x,float3 f)
{
    v[0]+=double(x.x)*f.x; v[1]+=double(x.y)*f.y; v[2]+=double(x.z)*f.z;
    v[3]+=double(x.x)*f.y; v[4]+=double(x.x)*f.z; v[5]+=double(x.y)*f.z;
}
__device__ __forceinline__ void addVir(const CgStep& s,const double (&v)[6],double weight=1.)
{
    for (int k=0;k<6;++k) atomicAdd(s.forceVir6+k,-0.5*weight*v[k]);
}

template<bool Vir,bool Energy>
__global__ void scalarLJ(CgStep s)
{
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=s.nAtoms) return;
    const int row=i/s.ci;
    const int bit=i%s.ci;
    const float4 xi=s.slots.x[i];
    const int base=__float_as_int(xi.w)*s.nTypes;
    const float3 box=make_float3(s.box[0],s.box[1],s.box[2]);
    const float3 inv=make_float3(1.f/box.x,1.f/box.y,1.f/box.z);
    float3 fi=make_float3(0,0,0);
    double energy=0,vir[6]={};
    const int end=pairEnd(*s.list,row);
    for (int p=s.list->rowStart[row];p<end;++p)
    {
        const unsigned packed=s.list->entries[p];
        if ((pairMask(packed)&(1U<<bit))==0) continue;
        const int j=pairJ(packed);
        const float4 xj=s.slots.x[j];
        const float3 d=pairCentral(packed)?make_float3(xi.x-xj.x,xi.y-xj.y,xi.z-xj.z):
                                                 nbnxmDisplacement(xi,xj,box,inv);
        const float r2=dot3(d,d);
        if (r2>=s.cutoff2) continue;
        if (!(r2>0)) { atomicOr(s.failure,2); continue; }
        const float2 lj=s.lj[base+__float_as_int(xj.w)];
        const float inv1=rsqrtf(r2);
        const float inv2=inv1*inv1;
        const float inv6=inv2*inv2*inv2;
        const float3 fij=scale((lj.y*inv6-lj.x)*inv6*inv2,d);
        fi=plus3(fi,fij);
        if (!s.fullList) addForce(s,j,scale(-1,fij));
        if constexpr (Energy)
            energy+=double(lj.y)*(double(inv6)*inv6+s.repShift)/12.
                          -double(lj.x)*(double(inv6)+s.dispShift)/6.;
        if constexpr (Vir) moment(vir,d,fij);
    }
    addForce(s,i,fi);
    const double weight=s.fullList?0.5:1.;
    if constexpr (Energy) atomicAdd(s.potTerms6,weight*energy);
    if constexpr (Vir) addVir(s,vir,weight);
}

inline void launchNonbonded(const CgStep& s,const StepFlags& f,cudaStream_t stream)
{
    const int blocks=(s.nAtoms+127)/128;
    if (f.bCalcEner) scalarLJ<true,true><<<blocks,128,0,stream>>>(s);
    else if (f.bCalcVir) scalarLJ<true,false><<<blocks,128,0,stream>>>(s);
    else scalarLJ<false,false><<<blocks,128,0,stream>>>(s);
}

enum class Interaction { Bond, Angle, G96Angle, Dihedral, Improper, Constraint, Vsite3Out };
struct Term
{
    Interaction kind;
    int atom[4];
    float p[3];
};
struct CgBondedTopology
{
    Term* terms=nullptr;
    int count=0;
    int vsiteStart=0, nSites=0;
};

// Original indices are deliberately retained in the oracle. Resolve at use.
inline void remapBondedToSlots(CgBondedTopology*,const int*,cudaStream_t) {}

template<bool Vir,bool Energy>
__global__ void harmonicKernel(CgStep s,const Term* terms,int n)
{
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    if(tid>=n) return;
    const auto& t=terms[tid];
    int i=s.slots.slotOfOrig[t.atom[0]], j=s.slots.slotOfOrig[t.atom[1]];
    const float3 a=image(s.slots.x[i],s.slots.x[j],s.box);
    const float aa=dot3(a,a);
    double vir[6]={};
    if (t.kind==Interaction::Bond)
    {
        const float r=sqrtf(aa);
        const float dr=r-t.p[0], k=t.p[1];
        const float3 force=scale(r>0 ? (-k*dr/r):0.0f,a);
        addForce(s,i,force);
        addForce(s,j,scale(-1,force));
        if constexpr (Energy) atomicAdd(s.potTerms6+2,0.5*double(k)*dr*dr);
        if constexpr (Vir) moment(vir,a,force);
    }
    else if (t.kind==Interaction::Angle || t.kind==Interaction::G96Angle)
    {
        const int k=s.slots.slotOfOrig[t.atom[2]];
        const float3 b=image(s.slots.x[k],s.slots.x[j],s.box);
        const float bb=dot3(b,b);
        const float inv=rsqrtf(aa*bb);
        const float c=fmaxf(-1.0f,fminf(1.0f,dot3(a,b)*inv));
        const bool cosine=t.kind==Interaction::G96Angle;
        const float da=cosine ? c-t.p[0] : acosf(c)-t.p[0]*0.017453292519943295f;
        const float factor=cosine ? -t.p[1]*da :
                           (fabsf(c)<1 ? t.p[1]*da*rsqrtf(1-c*c) : 0);
        const float3 fi=plus3(scale(factor*inv,b),scale(-factor*c/aa,a));
        const float3 fk=plus3(scale(factor*inv,a),scale(-factor*c/bb,b));
        addForce(s,i,fi); addForce(s,k,fk);
        addForce(s,j,scale(-1,plus3(fi,fk)));
        if constexpr (Energy) atomicAdd(s.potTerms6+3,0.5*double(t.p[1])*da*da);
        if constexpr (Vir) { moment(vir,a,fi); moment(vir,b,fk); }
    }
    else if (t.kind==Interaction::Improper)
    {
        // Independent scalar version of dih_angle, idihs and do_dih_f.
        // The displacement origin is j for all four moment contributions.
        const int k=s.slots.slotOfOrig[t.atom[2]], l=s.slots.slotOfOrig[t.atom[3]];
        const float3 b=image(s.slots.x[k],s.slots.x[j],s.box);
        const float3 c=image(s.slots.x[k],s.slots.x[l],s.box);
        const float3 m=cross3(a,b), h=cross3(b,c);
        const float3 sine=cross3(m,h);
        const float phi=atan2f(sqrtf(dot3(sine,sine)),dot3(m,h))*(dot3(a,h)<0 ? -1.f : 1.f);
        const float delta=remainderf(phi-t.p[0]*0.017453292519943295f,6.283185307179586f);
        if constexpr (Energy) atomicAdd(s.potTerms6+5,0.5*double(t.p[1])*delta*delta);
        const float bb=dot3(b,b), mm=dot3(m,m), hh=dot3(h,h);
        if (mm>FLT_EPSILON*bb && hh>FLT_EPSILON*bb)
        {
            const float d=t.p[1]*delta*sqrtf(bb);
            const float3 fi=scale(-d/mm,m), fl=scale(d/hh,h);
            const float3 q=scale(1.f/bb,plus3(scale(dot3(a,b),fi),scale(-dot3(c,b),fl)));
            const float3 fj=plus3(q,scale(-1,fi)), fk=scale(-1,plus3(fl,q));
            addForce(s,i,fi); addForce(s,j,fj); addForce(s,k,fk); addForce(s,l,fl);
            if constexpr (Vir)
            {
                moment(vir,a,fi); moment(vir,b,fk); moment(vir,plus3(b,scale(-1,c)),fl);
            }
        }
    }
    else { atomicOr(s.failure,4); return; }
    if constexpr (Vir) addVir(s,vir);
}

// The benchmark sites are single-level VSITE3OUT, with real construction
// atoms. They may share bases but each site has exactly one definition.
template<bool Construct,bool Vir>
__global__ void outOfPlane(CgStep s,const Term* terms,int n)
{
    const int tid=blockIdx.x*blockDim.x+threadIdx.x;
    if(tid>=n) return;
    const auto& t=terms[tid];
    const int site=s.slots.slotOfOrig[t.atom[0]], i=s.slots.slotOfOrig[t.atom[1]];
    const int j=s.slots.slotOfOrig[t.atom[2]], k=s.slots.slotOfOrig[t.atom[3]];
    const float4 xi=s.slots.x[i], old=s.slots.x[site];
    const float3 u=image(s.slots.x[j],xi,s.box), v=image(s.slots.x[k],xi,s.box);
    if constexpr(Construct)
    {
        const float3 d=plus3(plus3(scale(t.p[0],u),scale(t.p[1],v)),scale(t.p[2],cross3(u,v)));
        float4 y=make_float4(xi.x+d.x,xi.y+d.y,xi.z+d.z,old.w);
        // Place in the image closest to the previous position. Avoid
        // roundoff from adding the displacement back if no shift is needed.
        y.x-=rintf((y.x-old.x)/float(s.box[0]))*float(s.box[0]);
        y.y-=rintf((y.y-old.y)/float(s.box[1]))*float(s.box[1]);
        y.z-=rintf((y.z-old.z)/float(s.box[2]))*float(s.box[2]);
        s.slots.x[site]=y;
    }
    else
    {
        const float4 force=s.slots.f[site];
        const float3 fv=make_float3(force.x,force.y,force.z), cf=scale(t.p[2],fv);
        const float3 fj=plus3(scale(t.p[0],fv),cross3(v,cf));
        const float3 fk=plus3(scale(t.p[1],fv),cross3(cf,u));
        addForce(s,i,plus3(fv,scale(-1,plus3(fj,fk))));
        addForce(s,j,fj); addForce(s,k,fk);
        s.slots.f[site]=make_float4(0,0,0,0);
        if constexpr(Vir)
        {
            // Convert the pair virial on sites to the atom virial after
            // force spreading, including the nonlinear dxdf correction.
            double dxdf[6]={};
            moment(dxdf,image(old,xi,s.box),scale(-1,fv));
            moment(dxdf,u,fj); moment(dxdf,v,fk);
            addVir(s,dxdf);
        }
    }
}

inline void gpuCheck(cudaError_t status)
{
    if (status!=cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

inline void destroyBondedTopology(CgBondedTopology* top)
{
    if (top) { if (top->terms) (void)cudaFree(top->terms); delete top; }
}

inline CgBondedTopology* createBondedTopology(const HostSystem& h,cudaStream_t stream)
{
    if (!h.qAllZero) throw std::invalid_argument("Nonzero charge in LJ-only oracle");
    std::vector<Term> terms,sites;
    std::vector<bool> seen(h.size(),false);
    for (const auto& b : h.bonded)
    {
        Term term{};
        if (std::strcmp(b.name,"CONSTR")==0) continue; // handled by LINCS during update
        if (std::strcmp(b.name,"BONDS")==0) term.kind=Interaction::Bond;
        else if (std::strcmp(b.name,"ANGLES")==0) term.kind=Interaction::Angle;
        else if (std::strcmp(b.name,"G96ANGLES")==0) term.kind=Interaction::G96Angle;
        else if (std::strcmp(b.name,"IDIHS")==0) term.kind=Interaction::Improper;
        else if (std::strcmp(b.name,"VSITE3OUT")==0)
        {
            if (b.nAtoms!=4 || b.nParams!=3 || seen.at(b.atoms[0]) || h.mass.at(b.atoms[0])!=0
                || h.mass.at(b.atoms[1])<=0 || h.mass.at(b.atoms[2])<=0 || h.mass.at(b.atoms[3])<=0)
                throw std::invalid_argument("Unsupported VSITE3OUT bases");
            seen[b.atoms[0]]=true;
            term.kind=Interaction::Vsite3Out;
        }
        else throw std::invalid_argument(std::string("Missing scalar interaction: ")+b.name);
        for (int j=0;j<4;++j) term.atom[j]=b.atoms[j];
        for (int j=0;j<3;++j) term.p[j]=b.p[j];
        (term.kind==Interaction::Vsite3Out ? sites : terms).push_back(term);
    }
    const int count=static_cast<int>(terms.size());
    terms.insert(terms.end(),sites.begin(),sites.end());
    auto* t=new CgBondedTopology;
    t->count=t->vsiteStart=count;
    t->nSites=static_cast<int>(sites.size());
    try
    {
        if (!terms.empty())
        {
            gpuCheck(cudaMalloc(&t->terms,sizeof(Term)*terms.size()));
            gpuCheck(cudaMemcpyAsync(t->terms,terms.data(),sizeof(Term)*terms.size(),
                                     cudaMemcpyHostToDevice,stream));
            gpuCheck(cudaStreamSynchronize(stream));
        }
        return t;
    }
    catch (...) { destroyBondedTopology(t); throw; }
}

inline void launchConstructVsitesA(const CgStep& s,const CgBondedTopology* t,cudaStream_t stream)
{
    if (t->nSites)
        outOfPlane<true,false><<<(t->nSites+127)/128,128,0,stream>>>
                                               (s,t->terms+t->vsiteStart,t->nSites);
}

inline void launchBonded(const CgStep& s,const StepFlags& f,const CgBondedTopology* t,cudaStream_t stream)
{
    const int blocks=(t->count+127)/128;
    if (blocks && f.bCalcEner)
        harmonicKernel<true,true><<<blocks,128,0,stream>>>(s,t->terms,t->count);
    else if (blocks && f.bCalcVir)
        harmonicKernel<true,false><<<blocks,128,0,stream>>>(s,t->terms,t->count);
    else if (blocks)
        harmonicKernel<false,false><<<blocks,128,0,stream>>>(s,t->terms,t->count);
    if (t->nSites)
    {
        if (f.bCalcVir)
            outOfPlane<false,true><<<(t->nSites+127)/128,128,0,stream>>>
                                              (s,t->terms+t->vsiteStart,t->nSites);
        else
            outOfPlane<false,false><<<(t->nSites+127)/128,128,0,stream>>>
                                              (s,t->terms+t->vsiteStart,t->nSites);
    }
}
} // namespace gmx5x::ref
#endif
