// Independent step-0 LJ and listed-force audit. Serial double precision, unordered
// pairs visited once through a simple linked-cell grid (no GPU list input).
// Uses unmodified TPR-derived .cgl, including parameters and exclusions.
// Emits both a continuous-coordinate result and single precision GROMACS
// image placement followed by double arithmetic, to isolate PBC roundoff.
#include "astra_system.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace
{
using V=std::array<double,3>;
using Mat=std::array<V,3>;
V mul(double a,V x) { for(double& c:x) c*=a; return x; }
V add(V x,V y) { for(int d=0;d<3;++d) x[d]+=y[d]; return x; }
double dot(V x,V y) { return x[0]*y[0]+x[1]*y[1]+x[2]*y[2]; }
void moment(Mat& m,V x,V f)
{
    for(int a=0;a<3;++a) for(int b=0;b<3;++b) m[a][b]-=.5*x[a]*f[b];
}
void audit(const gmx5x::HostSystem& h,bool roundPbc,const std::string& file)
{
    const int n=h.size();
    if(n<=0 || h.bonded.empty()) throw std::runtime_error("Expected a molecular system");
    if(!h.qAllZero) (void)h.compactCharges(); // electrostatics evaluated separately
    std::vector<V> x(n),f(n,V{});
    const V box=h.box;
    const double cutoff=h.rvdw, cutoff2=cutoff*cutoff;
    int g[3];
    for(int d=0;d<3;++d)
    {
        g[d]=static_cast<int>(std::floor(box[d]/cutoff));
        if(g[d]<3) throw std::runtime_error("Reference cell grid too small");
    }
    const auto bin=[&](int a,int b,int c){
        return ((g[2]+c)%g[2]*g[1]+(g[1]+b)%g[1])*g[0]+(g[0]+a)%g[0]; };
    std::vector<int> head(g[0]*g[1]*g[2],-1),next(n);
    std::vector<std::array<int,3>> cell(n);
    for(int i=0;i<n;++i)
    {
        const auto p=h.x[i];
        x[i]={p.x,p.y,p.z};
        for(int d=0;d<3;++d)
        {
            double& u=x[i][d];
            u-=box[d]*std::floor(u/box[d]);
            if(roundPbc) u=static_cast<float>(u);
            if(u>=box[d]) u-=box[d];
            cell[i][d]=int(u*g[d]/box[d]);
        }
        const int k=bin(cell[i][0],cell[i][1],cell[i][2]);
        next[i]=head[k]; head[k]=i;
    }
    auto dx=[&](int i,int j,bool nb){
        V r{},s{};
        int sign=0;
        for(int d=0;d<3;++d)
        {
            r[d]=x[i][d]-x[j][d];
            const int k=static_cast<int>(std::round(r[d]/box[d]));
            s[d]=k*box[d];
            if(k) sign=k;
        }
        for(int d=0;d<3;++d)
        {
            if(!roundPbc) r[d]-=s[d];
            else if(!nb) r[d]=float(float(r[d])-s[d]);
            else if(sign>=0) r[d]=float(float(x[i][d]-s[d])-x[j][d]);
            else r[d]=float(x[i][d]-float(x[j][d]+s[d]));
        }
        return r;
    };
    double lj=0,bonds=0,angles=0;
    int pairs=0,atEdge=0;
    std::ofstream edges(file+".edges.tsv");
    edges.exceptions(std::ios::badbit|std::ios::failbit);
    edges.precision(17);
    edges<<"i\tj\td2_minus_rc2\tdx\tdy\tdz\tfx\tfy\tfz\n";
    Mat vir{};
    for(int i=0;i<n;++i)
    {
        const auto loc=cell[i];
        const auto begin=h.exclAtoms.begin()+h.exclStart[i],end=h.exclAtoms.begin()+h.exclStart[i+1];
        for(int a=-1;a<=1;++a) for(int b=-1;b<=1;++b) for(int c=-1;c<=1;++c)
        for(int j=head[bin(loc[0]+a,loc[1]+b,loc[2]+c)];j>=0;j=next[j])
        {
            if(j>=i) continue;
            const V r=dx(i,j,true);
            const double rr=dot(r,r);
            const bool edge=std::abs(rr-cutoff2)<5e-7;
            if(edge) ++atEdge;
            if((rr>=cutoff2 && !edge) || std::binary_search(begin,end,j)) continue;
            if(!(rr>0)) throw std::runtime_error("Zero pair separation");
            const auto pars=h.lj[h.x[i].type*h.nTypes+h.x[j].type];
            const double six=1.0/(rr*rr*rr);
            const V force=mul((pars.c12x12*six-pars.c6x6)*six/rr,r);
            if(edge)
            {
                edges<<i<<'\t'<<j<<'\t'<<rr-cutoff2;
                for(double v:r) edges<<'\t'<<v;
                for(double v:force) edges<<'\t'<<v;
                edges<<'\n';
            }
            if(rr>=cutoff2) continue;
            ++pairs;
            lj+=pars.c12x12*(six*six+h.repShift)/12.-pars.c6x6*(six+h.dispShift)/6.;
            f[i]=add(f[i],force); f[j]=add(f[j],mul(-1,force));
            moment(vir,r,force);
        }
    }
    for(const auto& t:h.bonded)
    {
        const int i=t.atoms[0],j=t.atoms[1],k=t.atoms[2];
        const double stiffness=t.p[1];
        const V a=dx(i,j,false);
        const double aa=dot(a,a);
        if(std::strcmp(t.name,"BONDS")==0)
        {
            const double delta=std::sqrt(aa)-t.p[0];
            const V fi=mul(-stiffness*delta/std::sqrt(aa),a);
            bonds+=.5*stiffness*delta*delta;
            f[i]=add(f[i],fi); f[j]=add(f[j],mul(-1,fi));
            moment(vir,a,fi);
        }
        else if(std::strcmp(t.name,"ANGLES")==0)
        {
            const V b=dx(k,j,false);
            const double bb=dot(b,b),d=std::sqrt(aa*bb);
            const double cs=std::clamp(dot(a,b)/d,-1.,1.);
            const double delta=std::acos(cs)-t.p[0]*std::acos(-1.)/180.;
            const double u=std::abs(cs)<1 ? stiffness*delta/std::sqrt(1-cs*cs) : 0.;
            angles+=.5*stiffness*delta*delta;
            const V fi=mul(u,add(mul(1./d,b),mul(-cs/aa,a)));
            const V fk=mul(u,add(mul(1./d,a),mul(-cs/bb,b)));
            f[i]=add(f[i],fi); f[k]=add(f[k],fk);
            f[j]=add(f[j],mul(-1,add(fi,fk)));
            moment(vir,a,fi); moment(vir,b,fk);
        }
        else throw std::runtime_error("Unexpected listed interaction");
    }
    V total{};
    edges.close();
    for(V force:f) total=add(total,force);
    if(!(std::sqrt(dot(total,total))<1e-6)) throw std::runtime_error("Nonconserved net force");
    std::ofstream out(file,std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out.write(reinterpret_cast<const char*>(f.data()),n*sizeof(V));
    out.close();
    std::printf("%s\t%d\t%d\t%.14g\t%.14g\t%.14g",roundPbc?"float_images":"double",pairs,atEdge,lj,bonds,angles);
    for(const auto& row:vir) for(double val:row) std::printf("\t%.14g",val);
    std::printf("\n");
}
}
int main(int argc,char** argv)
{
    if(argc!=3) return 1;
    const auto h=gmx5x::HostSystem::load(argv[1]);
    std::puts("mode\tpairs\tnear_rc2\tlj\tbond\tangle\tVir-XX\tVir-XY\tVir-XZ\tVir-YX\tVir-YY\tVir-YZ\tVir-ZX\tVir-ZY\tVir-ZZ");
    audit(h,false,std::string(argv[2])+".double");
    audit(h,true,std::string(argv[2])+".float_images");
}
