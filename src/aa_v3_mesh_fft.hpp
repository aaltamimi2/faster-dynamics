// AA-v3: the transforms of PME as phases of three or five kernels (SOLIS). Host C++17 and nvcc.
//
// Planes (3 launches), if a plane of the mesh fits in the shared memory of a block:
//   planes forward    charges -> mesh -> spectrum along z and y, one block per x plane
//   lines             x forward, influence function, x backward, a few neighboring lines per block
//   planes backward   spectrum -> potential along y and z -> forces on the charges of the plane
// Beams (5 launches), for larger meshes: a beam is beamX x beamY rows with the full length along z.
//   beams forward     charges -> mesh -> spectrum along z, one block per beam
//   lines along y, lines along x with the influence function, lines along y
//   beams backward    spectrum -> potential along z -> forces on the charges that start in the beam. The block also has the three planes and rows
//                     behind its beam, so that it can read all points of such a charge.
//
// Everything stays in shared memory from the first to the last pass of a kernel. A pass replaces the points of each butterfly in place. The
// forward passes thus leave the frequencies in digit-reversed order and the backward passes start from it: nothing is ever reordered. The sums
// are those of an unnormalized R2C and C2R. Every mesh with even nz whose sizes have no factors but 2, 3, 5, 7 and one 13 works.
//
// Each kernel is a list of phases with a barrier in between. Within a phase no thread touches a point of another one. The phases are plain
// functions, so a CPU can run them thread by thread.
#ifndef GMX5X_AA_V3_MESH_FFT_HPP
#define GMX5X_AA_V3_MESH_FFT_HPP

#include "aa_types.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#ifdef __CUDA_ARCH__ // a host compiler would warn
#  define AA_FFT_UNROLL _Pragma("unroll")
#else
#  define AA_FFT_UNROLL
#endif

namespace gmx5x::aa::v3::fft
{
constexpr int planeThreads=512; // at most, see Plan
constexpr int lineThreads=256;
constexpr int maxPasses=6;

// The block of a plane or beam first adds up the charges on it, as integers in the rows which the transforms then work on, one thread per
// charge. A row has room for points beyond its end, which belong to its beginning.
//   planes  Every charge stands in one list, that of the first of its 'width' planes. The block of a plane goes through 'width' lists, and in the
//           same way backward.
//   beams   Every charge stands in the lists of all beams it touches, one to four. The block of a beam goes through its own list. Backward it takes
//           only the charges whose first point it has.
// The order in a list doesn't matter: sums of integers are the same in any order.
constexpr int width=4;               // points of a charge along each axis: the order of the splines
constexpr int spill=width/2;         // room behind a row, in pairs of points
constexpr float chargeUnit=0x1p-27F; // e. A point holds 16 e; water has less than 1 e there
// Sums from 8 to 24 e stop the run. Even larger ones may wrap around unnoticed, but that takes 80 unit charges of one sign in one cell.
constexpr unsigned chargeLimit=1U<<30;
// The k-th charge on a plane: entry 'at' in the list of the plane 'back' planes before. back==width: there is none.
struct Turn { int back,at; };
AA_HD Turn turnOf(int k,const int (&count)[width])
{
    Turn t{0,k};
    AA_FFT_UNROLL
    for(int j=0;j<width;++j) if(t.back==j && t.at>=count[j]) { t.at-=count[j]; ++t.back; }
    return t;
}

// Quotients k/n with k*n < 2^32, by a reciprocal rounded up. 0 stands for n=1.
inline unsigned reciprocalOf(int n) { return n>1 ? unsigned(((std::uint64_t(1)<<32)+unsigned(n)-1)/unsigned(n)) : 0U; }
AA_HD int quotient(int k,unsigned per)
{
#ifdef __CUDA_ARCH__
    return per ? int(__umulhi(unsigned(k),per)) : k;
#else
    return per ? int((std::uint64_t(unsigned(k))*per)>>32) : k;
#endif
}

// The largest butterflies that fit into 64 registers on all architectures: of the first pass along x, y and z, of all
// others, and of a pass that has two of them at once.
constexpr int mostX=16,mostY=13,mostZ=13,mostLast=10,mostJoint=5;

struct Pass
{
    int radix;
    int part;         // distance between the points of a butterfly
    int count;        // butterflies per line
    int step;         // entries of the table of turns per unit of (output number)*(offset in the part)
    unsigned perPart;
};
struct Axis
{
    int n,passes;
    Pass pass[maxPasses];
};
struct Plan
{
    bool joint;           // the last pass along z and the separation of the two real transforms share a step, also backward
    int threads;          // of the block of a plane or beam: planeThreads, or half of it so that more blocks fit on an SM
    int nx,ny,half;       // half=nz/2: real numbers are transformed in pairs
    int columns;          // distance of two rows of the spectrum in memory: half+1 frequencies, with beams rounded up to a multiple of 4 (32 bytes)
    int row;              // length of a row in shared memory, with 'spill': odd, so that a warp hits all banks
    int rows;             // of a block: ny of a plane, beamX*beamY of a beam
    int beamX,beamY;      // 0: planes
    int stride;           // distance of two x planes of the spectrum in memory: whole blocks of 2*lines lines
    int lines,shift;      // lines along x (with beams also along y) in one block, 2^shift
    int edgeX,edgeY;      // positions of the highest frequencies nx/2 and ny/2
    unsigned perRows,perHalf,perColumns,perUsed,perBeamX,perBeamY; // reciprocals of rows, half, columns, half+1, beamX and beamY
    Axis x,y,z;           // z: of length half
};
AA_HD bool beams(const Plan& f) { return f.beamX>0; }

// ------------------------------------------------------------------------------------------------ planning on the host
// Frequency found at a position after the forward passes.
inline int frequencyAt(const Axis& a,int position)
{
    int k=0,weight=1;
    for(int i=0;i<a.passes;++i)
    {
        k+=position/a.pass[i].part*weight;
        position%=a.pass[i].part;
        weight*=a.pass[i].radix;
    }
    return k;
}
inline int positionOf(const Axis& a,int frequency)
{
    int p=0;
    for(int i=0;i<a.passes;++i)
    {
        p+=frequency%a.pass[i].radix*a.pass[i].part;
        frequency/=a.pass[i].radix;
    }
    return p;
}

// All ways to write 'left' as a product of falling radices. Every pass costs a barrier and moves all points twice,
// every round of the threads costs a latency, which grows with the radix. Clock cycles by estimate, not by measurement.
inline void search(int left,int most,int lines,int n,int threads,double cost,int depth,int (&trial)[maxPasses],
                   int (&best)[maxPasses],int& passes,double& least)
{
    if(cost>=least) return;
    if(left==1)
    {
        if(depth==1 && trial[0]>mostLast) return;
        least=cost; passes=depth;
        std::copy(trial,trial+depth,best);
        return;
    }
    if(depth==maxPasses) return;
    for(int r:{16,13,12,10,9,8,7,6,5,4,3,2})
    {
        if(r>most || left%r || (depth && r>mostLast)) continue;
        trial[depth]=r;
        const int rounds=(lines*(n/r)+threads-1)/threads;
        search(left/r,r,lines,n,threads,cost+150+(40.0+8.0*r)*rounds+lines*n/8.0,depth+1,trial,best,passes,least);
    }
}
// 'table' is the length of the table of turns: a multiple of n.
inline bool planAxis(Axis& a,int n,int table,int lines,int threads,int most)
{
    int trial[maxPasses]{},best[maxPasses]{},passes=0;
    double least=1e30;
    search(n,most,lines,n,threads,0,0,trial,best,passes,least);
    a=Axis{};
    a.n=n; a.passes=passes;
    int left=n;
    for(int i=0;i<passes;++i)
    {
        const int r=best[i];
        a.pass[i]={r,left/r,n/r,table/left,reciprocalOf(left/r)};
        left/=r;
    }
    return passes>0;
}

// Shared memory of a block in units of float2: the points, then the tables.
AA_HD int planePoints(const Plan& f) { return f.row*f.rows; }
AA_HD int planeTable(const Plan& f) { return 2*f.half+(beams(f) ? 0 : f.ny)+f.half/2+1; }
inline std::size_t planeBytes(const Plan& f) { return sizeof(float2)*std::size_t(planePoints(f)+planeTable(f)); }
inline std::size_t lineBytes(const Plan& f,int n,int tables) { return sizeof(float2)*std::size_t(n*f.lines+tables*n); }

// The beam with the least work: a charge touches (1+3/x)*(1+3/y) beams on average, and the way back has as many rows per row of the mesh.
inline bool chooseBeam(Plan& f,std::size_t limit)
{
    double least=1e30;
    for(int a=width;a<=16;++a) for(int b=width;b<=16;++b)
    {
        const std::size_t bytes=sizeof(float2)*std::size_t((a+width-1)*(b+width-1)*f.row+2*f.half+f.half/2+1);
        const double cost=(1+3.0/a)*(1+3.0/b);
        if(f.nx%a || f.ny%b || f.nx<2*a || f.ny<2*b || bytes>limit || cost>=least) continue;
        least=cost; f.beamX=a; f.beamY=b;
    }
    f.rows=f.beamX*f.beamY;
    return beams(f);
}
// The plan of the way back with beams: the same transform, but with the planes and rows behind the beam.
inline Plan planBack(const Plan& f)
{
    Plan b=f;
    if(!beams(f)) return b;
    b.beamX=f.beamX+width-1; b.beamY=f.beamY+width-1; b.rows=b.beamX*b.beamY;
    b.perRows=reciprocalOf(b.rows); b.perBeamX=reciprocalOf(b.beamX); b.perBeamY=reciprocalOf(b.beamY);
    return b;
}
// 'limit': shared memory a block may use. Returns false if this mesh is not possible in this way.
inline bool plan(Plan& f,int nx,int ny,int nz,std::size_t limit,bool withBeams=false,int threads=planeThreads)
{
    f=Plan{};
    f.threads=threads;
    if(nx<16 || ny<16 || nz<16 || nz%2) return false;
    f.nx=nx; f.ny=ny; f.half=nz/2;
    f.columns=withBeams ? (f.half+4)/4*4 : f.half+1;
    f.row=(f.half+spill)|1;
    f.stride=(ny*f.columns+31)/32*32;
    f.shift=std::max(nx,ny)<=256 ? 4 : 3;
    f.lines=1<<f.shift;
    f.rows=ny;
    if(withBeams && !chooseBeam(f,limit)) return false;
    f.perRows=reciprocalOf(f.rows); f.perHalf=reciprocalOf(f.half); f.perColumns=reciprocalOf(f.columns); f.perUsed=reciprocalOf(f.half+1);
    if(withBeams) { f.perBeamX=reciprocalOf(f.beamX); f.perBeamY=reciprocalOf(f.beamY); }
    if(!planAxis(f.x,nx,nx,f.lines,lineThreads,mostX) || !planAxis(f.z,f.half,nz,f.rows,threads,mostZ) || f.x.passes<2
       || !(withBeams ? planAxis(f.y,ny,ny,f.lines,lineThreads,mostX) && f.y.passes>1 : planAxis(f.y,ny,ny,f.columns,threads,mostY)))
        return false;
    f.joint=f.z.passes>1 && f.z.pass[f.z.passes-1].radix<=mostJoint;
    f.edgeX=nx%2 ? -1 : positionOf(f.x,nx/2);
    f.edgeY=ny%2 ? -1 : positionOf(f.y,ny/2);
    return planeBytes(f)<=limit && lineBytes(f,nx,2)<=limit && lineBytes(f,ny,1)<=limit;
}
inline void turns(std::vector<float2>& to,int n)
{
    // Reduce the angle to one eighth of a turn: the entries at 0, 1/8, 1/4 ... are then exact to the last bit.
    for(int k=0;k<n;++k)
    {
        const int octant=int((8LL*k+n/2)/n);
        const double rest=2*3.1415926535897932384626433832795*(double(8LL*k-(long long)octant*n)/(8.0*n));
        const double c=std::cos(rest),s=std::sin(rest),h=0.70710678118654752440;
        double x=c,y=s; // of exp(i*angle)
        switch(octant&7)
        {
            case 1: x=h*(c-s); y=h*(c+s); break;
            case 2: x=-s; y=c; break;
            case 3: x=-h*(c+s); y=h*(c-s); break;
            case 4: x=-c; y=-s; break;
            case 5: x=-h*(c-s); y=-h*(c+s); break;
            case 6: x=s; y=-c; break;
            case 7: x=h*(c+s); y=-h*(c-s); break;
            default: break;
        }
        to.push_back(make_float2(float(x),float(-y)));
    }
}
// Turns exp(-2 pi i k/n) for z and y, then the positions of the frequencies k and half-k, which belong together. Or, if the
// last pass along z has the separation with it, of its butterflies: the one with frequency k, and the one with count-k.
inline std::vector<float2> planeTables(const Plan& f)
{
    std::vector<float2> t;
    turns(t,2*f.half);
    if(!beams(f)) turns(t,f.ny);
    const int all=f.joint ? f.z.pass[f.z.passes-1].count : f.half;
    for(int k=0;k<=all/2;++k)
        t.push_back(make_float2(float(positionOf(f.z,k)),k ? float(positionOf(f.z,all-k)) : float(f.half)));
    t.resize(planeTable(f),make_float2(0.0F,0.0F));
    return t;
}
inline std::vector<float2> lineTables(const Axis& a)
{
    std::vector<float2> t;
    turns(t,a.n);
    return t;
}

// --------------------------------------------------------------------------------------------------------- butterflies
AA_HD float2 add(float2 a,float2 b) { return make_float2(a.x+b.x,a.y+b.y); }
AA_HD float2 sub(float2 a,float2 b) { return make_float2(a.x-b.x,a.y-b.y); }
AA_HD float2 along(float2 a,float s,float2 b) { return make_float2(fmaf(s,b.x,a.x),fmaf(s,b.y,a.y)); } // a+s*b
AA_HD float2 times(float2 a,float2 w) { return make_float2(fmaf(a.x,w.x,-a.y*w.y),fmaf(a.x,w.y,a.y*w.x)); }
AA_HD float2 timesConj(float2 a,float2 w) { return make_float2(fmaf(a.x,w.x,a.y*w.y),fmaf(a.y,w.x,-a.x*w.y)); }
// Sign*i*a
template<int Sign> AA_HD float2 quarter(float2 a) { return Sign>0 ? make_float2(-a.y,a.x) : make_float2(a.y,-a.x); }

template<int Sign> AA_HD void dft3(float2& a,float2& b,float2& c)
{
    const float2 s=add(b,c),d=quarter<Sign>(sub(b,c)),t=along(a,-0.5F,s);
    a=add(a,s);
    b=along(t,0.866025403784438647F,d);
    c=along(t,-0.866025403784438647F,d);
}
template<int Sign> AA_HD void dft4(float2& a,float2& b,float2& c,float2& d)
{
    const float2 p=add(a,c),m=sub(a,c),q=add(b,d),r=quarter<Sign>(sub(b,d));
    a=add(p,q); c=sub(p,q); b=add(m,r); d=sub(m,r);
}
// Outputs in natural order: v[q] = sum over j of v[j] exp(Sign 2 pi i j q/R).
template<int R,int Sign> AA_HD void dft(float2 (&v)[R])
{
    if constexpr(R==2)
    {
        const float2 a=v[0];
        v[0]=add(a,v[1]); v[1]=sub(a,v[1]);
    }
    else if constexpr(R==3) dft3<Sign>(v[0],v[1],v[2]);
    else if constexpr(R==4) dft4<Sign>(v[0],v[1],v[2],v[3]);
    else if constexpr(R==6)
    {
        // Point 3a+2b, frequency 3c+4d (mod 6): no turns in between.
        float2 p[3]={add(v[0],v[3]),add(v[2],v[5]),add(v[4],v[1])};
        float2 m[3]={sub(v[0],v[3]),sub(v[2],v[5]),sub(v[4],v[1])};
        dft3<Sign>(p[0],p[1],p[2]);
        dft3<Sign>(m[0],m[1],m[2]);
        v[0]=p[0]; v[4]=p[1]; v[2]=p[2]; v[3]=m[0]; v[1]=m[1]; v[5]=m[2];
    }
    else if constexpr(R==8)
    {
        constexpr float h=0.707106781186547524F;
        float2 p[4],m[4];
        AA_FFT_UNROLL
        for(int j=0;j<4;++j) { p[j]=add(v[j],v[j+4]); m[j]=sub(v[j],v[j+4]); }
        const float2 a=quarter<Sign>(m[1]),b=quarter<Sign>(m[3]);
        m[1]=make_float2(h*(m[1].x+a.x),h*(m[1].y+a.y));
        m[3]=make_float2(h*(b.x-m[3].x),h*(b.y-m[3].y));
        m[2]=quarter<Sign>(m[2]);
        dft4<Sign>(p[0],p[1],p[2],p[3]);
        dft4<Sign>(m[0],m[1],m[2],m[3]);
        AA_FFT_UNROLL
        for(int q=0;q<4;++q) { v[2*q]=p[q]; v[2*q+1]=m[q]; }
    }
    else if constexpr(R==9)
    {
        // Point a+3b, frequency c+3d: threes, turns by 40 degrees times a*c, threes.
        constexpr float x[5]={1.0F,0.766044443118978035F,0.173648177666930349F,0.0F,-0.939692620785908384F};
        constexpr float y[5]={0.0F,0.642787609686539326F,0.984807753012208059F,0.0F,0.342020143325668733F};
        AA_FFT_UNROLL
        for(int a=0;a<3;++a) dft3<Sign>(v[a],v[a+3],v[a+6]);
        AA_FFT_UNROLL
        for(int k=4;k<9;++k)
        {
            const int turn=(k%3)*(k/3);
            if(!turn) continue;
            const float2 w=make_float2(x[turn],y[turn]);
            v[k]=Sign>0 ? times(v[k],w) : timesConj(v[k],w);
        }
        AA_FFT_UNROLL
        for(int c=0;c<3;++c) dft3<Sign>(v[3*c],v[3*c+1],v[3*c+2]);
        const float2 u[9]={v[0],v[3],v[6],v[1],v[4],v[7],v[2],v[5],v[8]};
        AA_FFT_UNROLL
        for(int k=0;k<9;++k) v[k]=u[k];
    }
    else if constexpr(R==10)
    {
        // Point 5a+2b, frequency 5c+6d (mod 10): no turns in between.
        float2 p[5],m[5];
        AA_FFT_UNROLL
        for(int b=0;b<5;++b) { p[b]=add(v[2*b],v[(5+2*b)%10]); m[b]=sub(v[2*b],v[(5+2*b)%10]); }
        dft<5,Sign>(p);
        dft<5,Sign>(m);
        AA_FFT_UNROLL
        for(int d=0;d<5;++d) { v[6*d%10]=p[d]; v[(5+6*d)%10]=m[d]; }
    }
    else
    {
        static_assert(R==5 || R==7);
        // cos and sin of 2 pi k/R for k up to R/2
        constexpr float c[4]={1.0F,R==5 ? 0.309016994374947424F : 0.623489801858733531F,
                                   R==5 ? -0.809016994374947424F : -0.222520933956314404F,-0.900968867902419126F};
        constexpr float s[4]={0.0F,R==5 ? 0.951056516295153572F : 0.781831482468029809F,
                                   R==5 ? 0.587785252292473129F : 0.974927912181823607F,0.433883739117558120F};
        constexpr int half=R/2;
        float2 p[half],m[half],sum=v[0],r[half],i[half];
        AA_FFT_UNROLL
        for(int j=0;j<half;++j) { p[j]=add(v[j+1],v[R-1-j]); m[j]=sub(v[j+1],v[R-1-j]); sum=add(sum,p[j]); }
        AA_FFT_UNROLL
        for(int q=0;q<half;++q)
        {
            r[q]=v[0]; i[q]=make_float2(0.0F,0.0F);
            AA_FFT_UNROLL
            for(int j=0;j<half;++j)
            {
                const int k=(j+1)*(q+1)%R;
                const bool far=k>half;
                r[q]=along(r[q],c[far ? R-k : k],p[j]);
                const float w=far ? -s[R-k] : s[k];
                i[q]=j ? along(i[q],w,m[j]) : make_float2(w*m[0].x,w*m[0].y);
            }
        }
        v[0]=sum;
        AA_FFT_UNROLL
        for(int q=0;q<half;++q)
        {
            const float2 t=quarter<Sign>(i[q]);
            v[q+1]=add(r[q],t); v[R-1-q]=sub(r[q],t);
        }
    }
}
// The same number, but the compiler no longer knows that. What follows from it is computed where it is needed, not kept in registers.
AA_HD int again(int v)
{
#ifdef __CUDA_ARCH__
    asm volatile("" : "+r"(v));
#endif
    return v;
}
// The same, but every result goes to 'out(q,value)' as soon as it is known: more than ten of them, with their turns, would
// not fit into the registers at once. 'row()' gives 'out' for the next few results.
template<int R,int Sign,class Row> AA_HD void dftTo(float2 (&v)[R],Row&& row)
{
    if constexpr(R==12)
    {
        // Point 4a+3b, frequency 4c+9d (mod 12): no turns in between.
        AA_FFT_UNROLL
        for(int a=0;a<3;++a) dft4<Sign>(v[4*a],v[(4*a+3)%12],v[(4*a+6)%12],v[(4*a+9)%12]);
        AA_FFT_UNROLL
        for(int d=0;d<4;++d)
        {
            dft3<Sign>(v[3*d],v[(4+3*d)%12],v[(8+3*d)%12]);
            const auto out=row();
            AA_FFT_UNROLL
            for(int c=0;c<3;++c) out((4*c+9*d)%12,v[(4*c+3*d)%12]);
        }
    }
    else if constexpr(R==13)
    {
        // Pairs of points j and 13-j give the pairs of frequencies q and 13-q.
        constexpr float c[7]={1.0F,0.885456025653209896F,0.568064746731155781F,0.120536680255323012F,-0.354604887042535629F,
                              -0.748510748171101093F,-0.970941817426052027F};
        constexpr float s[7]={0.0F,0.464723172043768546F,0.822983865893656393F,0.992708874098054004F,0.935016242685414804F,
                              0.663122658240795286F,0.239315664287557683F};
        float2 sum=v[0];
        AA_FFT_UNROLL
        for(int j=1;j<7;++j)
        {
            const float2 p=add(v[j],v[13-j]),m=sub(v[j],v[13-j]);
            v[j]=p; v[13-j]=m;
            sum=add(sum,p);
        }
        const auto out=row();
        out(0,sum);
        AA_FFT_UNROLL
        for(int q=1;q<7;++q)
        {
            float2 r=v[0],i=make_float2(0.0F,0.0F);
            AA_FFT_UNROLL
            for(int j=1;j<7;++j)
            {
                const int k=j*q%13;
                const bool far=k>6;
                r=along(r,c[far ? 13-k : k],v[j]);
                const float w=far ? -s[13-k] : s[k];
                i=j>1 ? along(i,w,v[13-j]) : make_float2(w*v[12].x,w*v[12].y);
            }
            const float2 t=quarter<Sign>(i);
            out(q,add(r,t));
            out(13-q,sub(r,t));
        }
    }
    else
    {
        static_assert(R==16);
        // Point a+4b, frequency c+4d: fours, turns by 22.5 degrees times a*c, fours.
        constexpr float x[10]={1.0F,0.923879532511286756F,0.707106781186547524F,0.382683432365089772F,0.0F,0.0F,
                               -0.707106781186547524F,0.0F,0.0F,-0.923879532511286756F};
        constexpr float y[10]={0.0F,0.382683432365089772F,0.707106781186547524F,0.923879532511286756F,1.0F,0.0F,
                               0.707106781186547524F,0.0F,0.0F,-0.382683432365089772F};
        AA_FFT_UNROLL
        for(int a=0;a<4;++a) dft4<Sign>(v[a],v[a+4],v[a+8],v[a+12]);
        AA_FFT_UNROLL
        for(int c=0;c<4;++c)
        {
            AA_FFT_UNROLL
            for(int a=1;a<4;++a)
            {
                if(a*c==0) continue;
                float2& u=v[a+4*c];
                const float2 w=make_float2(x[a*c],y[a*c]);
                u=a*c==4 ? quarter<Sign>(u) : Sign>0 ? times(u,w) : timesConj(u,w);
            }
            dft4<Sign>(v[4*c],v[4*c+1],v[4*c+2],v[4*c+3]);
            const auto out=row();
            AA_FFT_UNROLL
            for(int d=0;d<4;++d) out(c+4*d,v[4*c+d]);
        }
    }
}
// Forward the turns follow the butterfly, backward they come first. In the last forward pass all of them are 1.
template<int R,int Sign> AA_HD void rotate(float2 (&v)[R],const float2* table,int unit)
{
    AA_FFT_UNROLL
    for(int q=1;q<R;++q) v[q]=Sign<0 ? times(v[q],table[q*unit]) : timesConj(v[q],table[q*unit]);
}

template<int Most,class Work> AA_HD void withRadix(int radix,Work&& work)
{
    switch(radix)
    {
        case 2: work(std::integral_constant<int,2>{}); break;
        case 3: work(std::integral_constant<int,3>{}); break;
        case 4: work(std::integral_constant<int,4>{}); break;
        case 5: work(std::integral_constant<int,5>{}); break;
        case 6: work(std::integral_constant<int,6>{}); break;
        case 7: work(std::integral_constant<int,7>{}); break;
        case 8: work(std::integral_constant<int,8>{}); break;
        case 9: if constexpr(Most>=9) work(std::integral_constant<int,9>{}); break;
        case 10: if constexpr(Most>=10) work(std::integral_constant<int,10>{}); break;
        case 12: if constexpr(Most>=12) work(std::integral_constant<int,12>{}); break;
        case 13: if constexpr(Most>=13) work(std::integral_constant<int,13>{}); break;
        default: if constexpr(Most>=16) work(std::integral_constant<int,16>{}); break;
    }
}

AA_HD int bitsOf(float a)
{
#ifdef __CUDA_ARCH__
    return __float_as_int(a);
#else
    int i; std::memcpy(&i,&a,sizeof i); return i;
#endif
}

// Lines side by side in shared memory: point 'position' of line 'line' is at line*lineStep+position*pointStep.
struct Layout
{
    int lines;
    unsigned perLines;
    int lineStep,pointStep;
    int used; // lines from this one on do not exist in memory
};
// One pass over all lines. Neighboring threads work on neighboring lines, which avoids bank conflicts, and in memory
// ('in' and 'out', if used instead of shared memory) neighboring lines are neighbors as well.
// From the sums of charges: the first pass along z. The highest bit of 'high' is set if a sum is too large.
// To 'spilled': the last pass along z, which repeats the beginning of each row behind its end.
enum Place { shared,memory,sums,spilled };
// 'Most': the largest radix. The passes between a plane and the spectrum are the last ones forward, the first ones backward,
// those between a line and the spectrum the other way round.
template<int Sign,Place From,Place To>
constexpr int largest=From==sums || To==spilled ? mostZ : From==shared && To==shared ? mostY : (Sign<0 ? From==memory : To==memory) ? mostX : mostLast;
// At the ends of an axis: the first pass forward has a single part, the parts of the last one have a single point.
template<int Sign,Place From,Place To>
constexpr bool onePart=From==sums || To==spilled || (Sign<0 ? From==memory : To==memory);
template<int Sign,Place From,Place To>
constexpr bool onePoint=Sign<0 ? To==memory : From==memory;
// 'Tight': no register to spare around the transform. The limit of the loop and the addresses for the results are found again behind it,
// the turns in front of it: they lie behind the points. Not on sm_75, where that is what would need too many (12 bytes went to the stack).
template<int Sign,Place From,Place To,int Most=largest<Sign,From,To>,bool Tight=false>
AA_HD void pass(const Pass p,const Layout l,float2* s,const float2* in,float2* out,int memoryStep,
                           const float2* table,int thread,int threads,[[maybe_unused]] unsigned* high=nullptr)
{
    withRadix<Most>(p.radix,[&](auto radix) {
        constexpr int R=decltype(radix)::value;
        constexpr bool late=Tight && R>mostLast && To==memory;
        static_assert(Sign>0 || !late); // on the way back no turns follow the transform
        const int total=l.lines*p.count,part=onePoint<Sign,From,To> ? 1 : p.part;
        for(int b=thread;b<(late ? again(l.lines)*p.count : total);b+=threads)
        {
            const int i=quotient(b,l.perLines),line=b-i*l.lines;
            if constexpr(From==memory || To==memory) if(line>=l.used) continue;
            const int group=onePart<Sign,From,To> ? 0 : onePoint<Sign,From,To> ? i : quotient(i,p.perPart),offset=i-group*part;
            const int first=i+group*(R-1)*part;
            float2* at=s+line*l.lineStep+first*l.pointStep;
            const int step=part*l.pointStep,far=part*memoryStep;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__==750
            [[maybe_unused]] const float2* turns=table;
#else
            [[maybe_unused]] const float2* turns=late ? s+again(l.lines)*p.count*R : table;
#endif
            float2 v[R];
            AA_FFT_UNROLL
            for(int j=0;j<R;++j)
            {
                if constexpr(From==memory) v[j]=in[line+first*memoryStep+j*far];
                else v[j]=at[j*step];
                if constexpr(From==sums)
                {
                    unsigned even=unsigned(bitsOf(v[j].x)),odd=unsigned(bitsOf(v[j].y));
                    if(first+j*part<spill)
                    {
                        const float2 beyond=at[j*step+R*step];
                        even+=unsigned(bitsOf(beyond.x)); odd+=unsigned(bitsOf(beyond.y));
                    }
                    *high|=(even+chargeLimit)|(odd+chargeLimit);
                    v[j]=make_float2(float(int(even))*chargeUnit,float(int(odd))*chargeUnit);
                }
                // never the last pass, so that the turns are needed, and one by one: see dftTo()
                if constexpr(Sign>0 && R>mostLast) if(j) v[j]=timesConj(v[j],turns[j*offset*p.step]);
            }
            const auto put=[&](int j,float2 a) {
                if constexpr(To==memory) out[line+first*memoryStep+j*far]=a;
                else at[j*step]=a;
                if constexpr(To==spilled) if(first+j*part<spill) at[j*step+R*step]=a;
            };
            if constexpr(R>mostLast)
                dftTo<R,Sign>(v,[&] {
                    if constexpr(late)
                    {
                        const int n=again(b),k=quotient(n,l.perLines),from=n-k*l.lines+k*(onePart<Sign,From,To> ? 1 : R)*memoryStep,way=again(part)*memoryStep;
                        return [=](int q,float2 a) { out[from+q*way]=a; };
                    }
                    else return [&](int q,float2 a) { put(q,Sign<0 && q ? times(a,table[q*offset*p.step]) : a); };
                });
            else
            {
                if(Sign>0 && part>1) rotate<R,Sign>(v,table,offset*p.step);
                dft<R,Sign>(v);
                if(Sign<0 && part>1) rotate<R,Sign>(v,table,offset*p.step);
                AA_FFT_UNROLL
                for(int j=0;j<R;++j) put(j,v[j]);
            }
        }
    });
}

// -------------------------------------------------------------------------------------------------------------- planes
// The transform of z(m)=x(2m)+i x(2m+1) gives that of the 2*half real numbers x: frequencies k and half-k come from
// the same two values. Position 'half' of the row takes the highest frequency.
AA_HD void separate(const Plan& f,float2* s,const float2* table,const float2* pairs,int thread,int threads)
{
    const int total=f.rows*(f.half/2+1);
    for(int b=thread;b<total;b+=threads)
    {
        const int k=quotient(b,f.perRows);
        float2* row=s+(b-k*f.rows)*f.row;
        const float2 pair=pairs[k];
        float2 &first=row[int(pair.x)],&second=row[int(pair.y)];
        const float2 a=first,c=second;
        if(k==0)
        {
            first=make_float2(a.x+a.y,0.0F);
            second=make_float2(a.x-a.y,0.0F);
            continue;
        }
        const float2 even=make_float2(0.5F*(a.x+c.x),0.5F*(a.y-c.y));
        const float2 odd=times(make_float2(0.5F*(a.y+c.y),0.5F*(c.x-a.x)),table[k]);
        first=add(even,odd);
        second=make_float2(even.x-odd.x,odd.y-even.y);
    }
}
AA_HD void combine(const Plan& f,float2* s,const float2* table,const float2* pairs,int thread,int threads)
{
    const int total=f.rows*(f.half/2+1);
    for(int b=thread;b<total;b+=threads)
    {
        const int k=quotient(b,f.perRows);
        float2* row=s+(b-k*f.rows)*f.row;
        const float2 pair=pairs[k];
        float2 &first=row[int(pair.x)],&second=row[int(pair.y)];
        const float2 a=first,c=second;
        if(k==0)
        {
            first=make_float2(a.x+c.x,a.x-c.x);
            continue;
        }
        const float2 even=make_float2(a.x+c.x,a.y-c.y);
        const float2 odd=timesConj(make_float2(a.x-c.x,a.y+c.y),table[k]);
        first=make_float2(even.x-odd.y,even.y+odd.x);
        second=make_float2(even.x+odd.y,odd.x-even.y);
    }
}

// The transform of the real numbers from those at the frequencies k (a) and half-k (c), and back.
AA_HD void apart(float2 a,float2 c,float2 turn,float2& first,float2& second)
{
    const float2 even=make_float2(0.5F*(a.x+c.x),0.5F*(a.y-c.y));
    const float2 odd=times(make_float2(0.5F*(a.y+c.y),0.5F*(c.x-a.x)),turn);
    first=add(even,odd);
    second=make_float2(even.x-odd.x,odd.y-even.y);
}
AA_HD void together(float2 a,float2 c,float2 turn,float2& first,float2& second)
{
    const float2 even=make_float2(a.x+c.x,a.y-c.y);
    const float2 odd=timesConj(make_float2(a.x-c.x,a.y+c.y),turn);
    first=make_float2(even.x-odd.y,even.y+odd.x);
    second=make_float2(even.x+odd.y,odd.x-even.y);
}
// The last pass along z forward (or the first one backward) with 'separate' (or 'combine'). Its butterfly number k holds the
// frequencies k+q*count, their partners half-k-q*count are in butterfly count-k: a thread computes both. If that is the same
// one, it computes it twice.
template<int Sign>
AA_HD void jointPass(const Plan& f,float2* s,const float2* table,const float2* pairs,int thread,int threads)
{
    const Pass p=f.z.pass[f.z.passes-1];
    withRadix<mostJoint>(p.radix,[&](auto radix) {
        constexpr int R=decltype(radix)::value;
        const int total=f.rows*(p.count/2+1);
        for(int b=thread;b<total;b+=threads)
        {
            const int k=quotient(b,f.perRows);
            float2* row=s+(b-k*f.rows)*f.row;
            const float2 pair=pairs[k];
            float2* first=row+int(pair.x);
            float2 v[R],w[R];
            AA_FFT_UNROLL
            for(int q=0;q<R;++q) v[q]=first[q];
            if(k==0)
            {
                // Partners are q and R-q. The value 0 has the highest frequency with it, behind the row.
                if constexpr(Sign<0) dft<R,Sign>(v);
                const float2 a=v[0],c=Sign<0 ? a : row[f.half];
                w[0]=Sign<0 ? make_float2(a.x+a.y,0.0F) : make_float2(a.x+c.x,a.x-c.x);
                if constexpr(Sign<0) row[f.half]=make_float2(a.x-a.y,0.0F);
                float2 none;
                AA_FFT_UNROLL
                for(int q=1;q<R;++q)
                    if constexpr(Sign<0) apart(v[q],v[R-q],table[q*p.count],w[q],none);
                    else together(v[q],v[R-q],table[q*p.count],w[q],none);
                if constexpr(Sign>0) dft<R,Sign>(w);
                AA_FFT_UNROLL
                for(int q=0;q<R;++q) first[q]=w[q];
                continue;
            }
            float2* second=row+int(pair.y);
            AA_FFT_UNROLL
            for(int q=0;q<R;++q) w[q]=second[q];
            if constexpr(Sign<0) { dft<R,Sign>(v); dft<R,Sign>(w); }
            AA_FFT_UNROLL
            for(int q=0;q<R;++q)
            {
                const float2 a=v[q],c=w[R-1-q],turn=table[k+q*p.count];
                if constexpr(Sign<0) apart(a,c,turn,v[q],w[R-1-q]);
                else together(a,c,turn,v[q],w[R-1-q]);
            }
            if constexpr(Sign>0) { dft<R,Sign>(v); dft<R,Sign>(w); }
            AA_FFT_UNROLL
            for(int q=0;q<R;++q) { first[q]=v[q]; second[q]=w[q]; }
        }
    });
}

// Tables from memory to shared memory, the first entries by the last threads: a pass from memory has nothing for them.
AA_HD void fetch(const float2* table,float2* to,int entries,int thread,int threads)
{
    for(int i=threads-1-thread;i<entries;i+=threads) to[i]=table[i];
}

AA_HD Layout rows(const Plan& f) { return {f.rows,f.perRows,f.row,1,f.rows}; }
AA_HD Layout columns(const Plan& f) { return {f.columns,f.perColumns,1,f.row,f.columns}; }

// The work of a block on its plane or beam, in steps with barriers between them. Forward: clear, the charges, sums, forward from 1
// to steps-2, leave. Backward: enter, backward from 1 to steps-2, fill, the charges.
template<bool Beams>
struct Work
{
    const Plan& f;
    int thread;
    float2* s;
    AA_HD float2* turnZ() const { return s+planePoints(f); }
    AA_HD float2* turnY() const { return turnZ()+2*f.half; }
    AA_HD float2* pairs() const { return turnY()+(Beams ? 0 : f.ny); }
    AA_HD int alongZ() const { return f.z.passes+(f.joint ? 0 : 1); }
    AA_HD int steps() const { return alongZ()+(Beams ? 1 : f.y.passes); }
    AA_HD void clear(const float2* tables) const
    {
        for(int i=thread;i<planePoints(f);i+=f.threads) s[i]=make_float2(0.0F,0.0F);
        fetch(tables,turnZ(),planeTable(f),thread,f.threads);
    }
    // The highest bit of 'high' is set if a sum of charges is too large.
    AA_HD void sums(unsigned& high) const { pass<-1,Place::sums,shared>(f.z.pass[0],rows(f),s,nullptr,nullptr,0,turnZ(),thread,f.threads,&high); }
    AA_HD void forward(int step) const
    {
        const int middle=alongZ()-1;
        if(step==middle)
        {
            if(f.joint) jointPass<-1>(f,s,turnZ(),pairs(),thread,f.threads);
            else separate(f,s,turnZ(),pairs(),thread,f.threads);
            return;
        }
        const bool z=Beams || step<middle;
        pass<-1,shared,shared>(z ? f.z.pass[step] : f.y.pass[step-middle-1],z ? rows(f) : columns(f),s,nullptr,nullptr,0,
                               z ? turnZ() : turnY(),thread,f.threads);
    }
    // 'spectrum': where the plane of this block or the first row of its beam begins. The turns of the passes to and from it are all 1.
    AA_HD void leave(float2* spectrum) const
    {
        if constexpr(Beams) copyRows([&](int x,int y,int z,int point) { spectrum[std::size_t(x)*f.stride+y*f.columns+z]=s[point]; });
        else pass<-1,shared,memory>(f.y.pass[f.y.passes-1],columns(f),s,nullptr,spectrum,f.columns,turnY(),thread,f.threads);
    }
    // With beams 'spectrum' is that of the whole mesh, and the block begins at the plane firstX and the row firstY.
    AA_HD void enter(const float2* spectrum,const float2* tables,[[maybe_unused]] int firstX=0,[[maybe_unused]] int firstY=0) const
    {
        if constexpr(Beams) copyRows([&](int x,int y,int z,int point) {
            x+=firstX; y+=firstY;
            s[point]=spectrum[std::size_t(x<f.nx ? x : x-f.nx)*f.stride+(y<f.ny ? y : y-f.ny)*f.columns+z];
        });
        else pass<1,memory,shared>(f.y.pass[f.y.passes-1],columns(f),s,spectrum,nullptr,f.columns,turnY(),thread,f.threads);
        fetch(tables,turnZ(),planeTable(f),thread,f.threads);
    }
    AA_HD void backward(int step) const
    {
        const int middle=Beams ? 1 : f.y.passes;
        if(step==middle)
        {
            if(f.joint) jointPass<1>(f,s,turnZ(),pairs(),thread,f.threads);
            else combine(f,s,turnZ(),pairs(),thread,f.threads);
            return;
        }
        const bool y=!Beams && step<middle;
        pass<1,shared,shared>(y ? f.y.pass[f.y.passes-1-step] : f.z.pass[steps()-1-step],y ? columns(f) : rows(f),s,nullptr,nullptr,0,
                              y ? turnY() : turnZ(),thread,f.threads);
    }
    AA_HD void fill() const { pass<1,shared,spilled>(f.z.pass[0],rows(f),s,nullptr,nullptr,0,turnZ(),thread,f.threads); }
    // The frequencies of all rows of a beam
    template<class Copy> AA_HD void copyRows(Copy&& copy) const
    {
        for(int i=thread;i<f.rows*(f.half+1);i+=f.threads)
        {
            const int r=quotient(i,f.perUsed),x=quotient(r,f.perBeamY),z=i-r*(f.half+1);
            copy(x,r-x*f.beamY,z,r*f.row+z);
        }
    }
};
// Adds one charge to the plane. 'weight': the charge in units of the sums times its weight along x. y and z: the weights from row 'firstY' and
// point 'firstZ' on. 'add' adds to one of the integers in the plane.
template<class Add>
AA_HD void sumOnPlane(const Plan& f,float weight,int firstY,int firstZ,const float (&y)[width],const float (&z)[width],Add&& add)
{
    AA_FFT_UNROLL
    for(int row=0;row<width;++row)
    {
        const float side=weight*y[row];
        int line=firstY+row;
        if(line>=f.ny) line-=f.ny;
        const int point=2*f.row*line+firstZ;
        AA_FFT_UNROLL
        for(int k=0;k<width;++k) add(point+k,side*z[k]);
    }
}
// The same for a beam. firstX and firstY count from the first plane and row of the beam and may be negative; points outside belong to others.
template<class Add>
AA_HD void sumOnBeam(const Plan& f,float charge,int firstX,int firstY,int firstZ,const float (&x)[width],const float (&y)[width],
                     const float (&z)[width],Add&& add)
{
    for(int i=0;i<width;++i)
    {
        const int plane=firstX+i;
        if(unsigned(plane)>=unsigned(f.beamX)) continue;
        const float along=charge*x[i];
        for(int row=0;row<width;++row)
        {
            const int line=firstY+row;
            if(unsigned(line)>=unsigned(f.beamY)) continue;
            const float side=along*y[row];
            const int point=2*f.row*(plane*f.beamY+line)+firstZ;
            AA_FFT_UNROLL
            for(int k=0;k<width;++k) add(point+k,side*z[k]);
        }
    }
}
// Sums of the potential over the points of a charge: with the weights, with their derivatives along x, y and z. The derivatives are per
// distance of two points.
struct Reading { float value,alongX,alongY,alongZ; };
// The same on one plane, without the factor of the x axis. 'line': the number of the row in the block. 'get' reads the potential.
struct PlaneReading { float value,alongY,alongZ; };
template<class Line,class Get>
AA_HD PlaneReading readRows(const Plan& f,Line&& line,int firstZ,const float (&y)[width],const float (&slopeY)[width],const float (&z)[width],
                            const float (&slopeZ)[width],Get&& get)
{
    PlaneReading r{0,0,0};
    AA_FFT_UNROLL
    for(int row=0;row<width;++row)
    {
        const int point=2*f.row*line(row)+firstZ;
        float sum=0,along=0;
        AA_FFT_UNROLL
        for(int k=0;k<width;++k)
        {
            const float v=get(point+k);
            sum=k ? fmaf(v,z[k],sum) : v*z[k];
            along=k ? fmaf(v,slopeZ[k],along) : v*slopeZ[k];
        }
        r.value=fmaf(y[row],sum,r.value);
        r.alongY=fmaf(slopeY[row],sum,r.alongY);
        r.alongZ=fmaf(y[row],along,r.alongZ);
    }
    return r;
}
// The part of the sums that lies on one plane, where the charge has the weight x and the derivative slopeX
template<class Get>
AA_HD Reading readOnPlane(const Plan& f,int firstY,int firstZ,float x,float slopeX,const float (&y)[width],const float (&slopeY)[width],
                          const float (&z)[width],const float (&slopeZ)[width],Get&& get)
{
    const PlaneReading r=readRows(f,[&](int row) { const int line=firstY+row; return line>=f.ny ? line-f.ny : line; },firstZ,y,slopeY,z,slopeZ,get);
    return {x*r.value,slopeX*r.value,x*r.alongY,x*r.alongZ};
}
// All points of a charge that starts in the beam, in the block that has the planes and rows behind the beam too ('f' from planBack). firstX and
// firstY count from the first plane and row of the beam.
template<class Get>
AA_HD Reading readInBeam(const Plan& f,int firstX,int firstY,int firstZ,const float (&x)[width],const float (&slopeX)[width],
                         const float (&y)[width],const float (&slopeY)[width],const float (&z)[width],const float (&slopeZ)[width],Get&& get)
{
    Reading r{0,0,0,0};
    AA_FFT_UNROLL
    for(int i=0;i<width;++i)
    {
        const PlaneReading t=readRows(f,[&](int row) { return (firstX+i)*f.beamY+firstY+row; },firstZ,y,slopeY,z,slopeZ,get);
        r.value=fmaf(x[i],t.value,r.value);
        r.alongX=fmaf(slopeX[i],t.value,r.alongX);
        r.alongY=fmaf(x[i],t.alongY,r.alongY);
        r.alongZ=fmaf(x[i],t.alongZ,r.alongZ);
    }
    return r;
}

// --------------------------------------------------------------------------------------------------------------- lines
// f.lines neighboring lines along x, or along y with beams. Shared memory: the points, the turns, then for the solver one entry of 'axis' (wave
// number and influence) for every position on x. 'step': distance of the points of a line in the spectrum.
// Steps of a block, separated by barriers:
//   along x  begin, forward from 1 to n, middle, backward from n to 1, end; n=a.passes-2. With 'Apart' n=a.passes-1, and the influence
//            function has the middle for itself: 'solve' is then called once per point and may add up energies. Otherwise it is applied
//            between the last pass forward and the first one backward, without a barrier.
//   along y  begin, forward from 1 to a.passes-2, leave / enter, backward from a.passes-2 to 1, end
template<int Threads=lineThreads> struct Line
{
    const Plan& f;
    const Axis& a;
    int step,used; // used: the lines of this block that exist
    int thread;
    float2* s;
    AA_HD int points() const { return a.n*f.lines; }
    AA_HD Layout all() const { return {f.lines,1U<<(32-f.shift),1,f.lines,used}; }
    AA_HD float2* turn() const { return s+points(); }
    AA_HD void begin(const float2* spectrum,const float2* tables,const float2* axis) const
    {
        pass<-1,memory,shared>(a.pass[0],all(),s,spectrum,nullptr,step,tables,thread,Threads);
        fetch(tables,turn(),a.n,thread,Threads);
        if(axis) fetch(axis,turn()+a.n,a.n,thread,Threads);
    }
    AA_HD void leave(float2* spectrum) const { pass<-1,shared,memory>(a.pass[a.passes-1],all(),s,nullptr,spectrum,step,turn(),thread,Threads); }
    AA_HD void enter(const float2* spectrum,const float2* tables) const
    {
        pass<1,memory,shared>(a.pass[a.passes-1],all(),s,spectrum,nullptr,step,tables,thread,Threads);
        fetch(tables,turn(),a.n,thread,Threads);
    }
    AA_HD void forward(int i) const { pass<-1,shared,shared,mostLast>(a.pass[i],all(),s,nullptr,nullptr,0,turn(),thread,Threads); }
    template<bool Apart,class Solve> AA_HD void middle(Solve&& solve) const
    {
        const float2* wave=turn()+a.n;
        const int line=thread&(f.lines-1);
        if constexpr(Apart)
        {
            for(int i=thread;i<points();i+=Threads) solve(i>>f.shift,line,wave[i>>f.shift],s[i]);
        }
        else withRadix<mostLast>(a.pass[a.passes-1].radix,[&](auto radix) {
            constexpr int R=decltype(radix)::value;
            const int total=f.lines*a.pass[a.passes-1].count;
            for(int b=thread;b<total;b+=Threads)
            {
                const int first=(b>>f.shift)*R;
                float2* at=s+first*f.lines+line;
                float2 v[R];
                AA_FFT_UNROLL
                for(int j=0;j<R;++j) v[j]=at[j*f.lines];
                dft<R,-1>(v);
                AA_FFT_UNROLL
                for(int j=0;j<R;++j) solve(first+j,line,wave[first+j],v[j]);
                dft<R,1>(v);
                AA_FFT_UNROLL
                for(int j=0;j<R;++j) at[j*f.lines]=v[j];
            }
        });
    }
    AA_HD void backward(int i) const { pass<1,shared,shared,mostLast>(a.pass[i],all(),s,nullptr,nullptr,0,turn(),thread,Threads); }
    // Tight: with 512 threads it is a part of the launch of the pair forces, see AaPmePhases
    AA_HD void end(float2* spectrum) const { pass<1,shared,memory,mostX,(Threads>lineThreads)>(a.pass[0],all(),s,nullptr,spectrum,step,turn(),thread,Threads); }
};
} // namespace gmx5x::aa::v3::fft
#undef AA_FFT_UNROLL
#endif // GMX5X_AA_V3_MESH_FFT_HPP
