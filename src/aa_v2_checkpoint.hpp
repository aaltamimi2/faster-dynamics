// AA-V2 binary checkpoint. Single-writer transaction: flush+sync output prefixes,
// sync private temporary state, atomic rename, sync directory. CPU-only testable.
// This is an engine-specific format, not a GROMACS XDR checkpoint.
#ifndef GMX5X_AA_V2_CHECKPOINT_HPP
#define GMX5X_AA_V2_CHECKPOINT_HPP
#include "aa_gro_top_loader.hpp"
#include "neon_coupling_kernels.cuh"
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <type_traits>

namespace gmx5x { namespace aa { namespace checkpoint {
using aa_input::require;
namespace fs=std::filesystem;
using Digest=std::array<unsigned char,32>;

// Portable SHA-256 for non-secret file integrity. Incremental over append-only
// output so periodic checkpoints cost O(new bytes), not O(run length).
class Sha256
{
    uint32_t h_[8]={0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,
                    0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U};
    uint64_t bytes_=0;
    unsigned char buf_[64]={};
    static uint32_t rotr(uint32_t x,int k) {return (x>>k)|(x<<(32-k));}
    void block(const unsigned char* p)
    {
        static constexpr uint32_t k[64]={
            0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
            0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
            0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
            0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
            0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
            0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
            0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
            0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U};
        uint32_t w[64];
        for (int i=0;i<16;++i,p+=4)
            w[i]=(uint32_t(p[0])<<24)|(uint32_t(p[1])<<16)|(uint32_t(p[2])<<8)|uint32_t(p[3]);
        for (int i=16;i<64;++i)
        {
            const auto x=w[i-15], y=w[i-2];
            w[i]=w[i-16]+(rotr(x,7)^rotr(x,18)^(x>>3))+w[i-7]+(rotr(y,17)^rotr(y,19)^(y>>10));
        }
        auto a=h_[0],b=h_[1],c=h_[2],d=h_[3],e=h_[4],f=h_[5],g=h_[6],h=h_[7];
        for (int i=0;i<64;++i)
        {
            const auto u=h+(rotr(e,6)^rotr(e,11)^rotr(e,25))+((e&f)^(~e&g))+k[i]+w[i];
            const auto v=(rotr(a,2)^rotr(a,13)^rotr(a,22))+((a&b)^(b&c)^(a&c));
            h=g;g=f;f=e;e=d+u;d=c;c=b;b=a;a=u+v;
        }
        h_[0]+=a;h_[1]+=b;h_[2]+=c;h_[3]+=d;h_[4]+=e;h_[5]+=f;h_[6]+=g;h_[7]+=h;
    }
public:
    void update(const void* data,size_t len)
    {
        const auto* p=static_cast<const unsigned char*>(data);
        while (len)
        {
            const size_t used=size_t(bytes_%64), n=std::min(len,64-used);
            std::memcpy(buf_+used,p,n);bytes_+=n;p+=n;len-=n;
            if (used+n==64) block(buf_);
        }
    }
    template<class T> void value(const T& x)
    {
        static_assert(std::is_trivially_copyable<T>::value,"POD required");
        update(&x,sizeof x);
    }
    template<class T> void array(const std::vector<T>& a)
    {
        static_assert(std::is_trivially_copyable<T>::value,"POD required");
        value(uint64_t(a.size()));update(a.data(),a.size()*sizeof(T));
    }
    void string(const std::string& s) {value(uint64_t(s.size()));update(s.data(),s.size());}
    uint64_t size() const {return bytes_;}
    Digest digest() const
    {
        Sha256 tail=*this;
        unsigned char pad[72]={0x80};
        const size_t n=64-((bytes_+8)%64);
        for (int j=0;j<8;++j) pad[n+j]=static_cast<unsigned char>((bytes_*8)>>(56-8*j));
        tail.update(pad,n+8);
        Digest d;
        for (size_t i=0;i<d.size();++i) d[i]=static_cast<unsigned char>(tail.h_[i/4]>>(24-8*(i%4)));
        return d;
    }
};
inline std::string hex(const Digest& d)
{
    std::ostringstream s;
    for (auto c:d) s<<std::hex<<std::setfill('0')<<std::setw(2)<<int(c);
    return s.str();
}
struct Fd
{
    int fd;
    explicit Fd(int f):fd(f) {require(f>=0,std::string("checkpoint I/O: ")+std::strerror(errno));}
    Fd(const Fd&)=delete;
    Fd& operator=(const Fd&)=delete;
    ~Fd(){if (fd>=0) ::close(fd);}
    void sync() const
    {
        int rc;
        do { rc=::fsync(fd); } while (rc!=0 && errno==EINTR);
        require(rc==0,"checkpoint fsync failed");
    }
    void close()
    {
        const int f=fd;fd=-1;
        require(::close(f)==0,"checkpoint close failed");
    }
};
// Use a persistent descriptor for flock. Some parallel mounts return ENOSYS
// instead. Never bypass a busy lock, ENOLCK, permission error or I/O failure.
// Reserve the same transient name on both paths to exclude mixed mounts:
// a directory while fenced by flock, an O_EXCL file otherwise. Only the
// directory can be reused after a crash, and only under an acquired flock.
class WriterLock
{
    Fd file_;
    const std::string marker_;
    const pid_t owner_=::getpid();
    int exclusive_=-1;
    bool madeDir_=false;

    [[noreturn]] void failure(const char* op,int err) const
    {
        throw std::runtime_error(std::string("writer ")+op+" failed for "+marker_+
                                 ": errno "+std::to_string(err)+" ("+std::strerror(err)+")");
    }
    [[noreturn]] void conflict() const
    {
        throw std::runtime_error("writer marker already in use or stale: "+marker_+
                                 ". Check all jobs before removing any stale marker");
    }
public:
    explicit WriterLock(const std::string& path,int (*tryLock)(int,int)=::flock)
        : file_(::open(path.c_str(),O_CREAT|O_RDWR|O_CLOEXEC|O_NOFOLLOW,0600)),
          marker_(path+".exclusive")
    {
        int rc;
        do {rc=tryLock(file_.fd,LOCK_EX|LOCK_NB);} while (rc<0 && errno==EINTR);
        const int err=errno;
        if (rc==0)
        {
            if (::mkdir(marker_.c_str(),0700)==0) {madeDir_=true;return;}
            const int cause=errno;
            if (cause!=EEXIST) failure("mkdir",cause);
            struct stat st{};
            if (::lstat(marker_.c_str(),&st)!=0) failure("lstat",errno);
            if (!S_ISDIR(st.st_mode)) conflict();
            return;
        }
        if (err==EWOULDBLOCK || err==EAGAIN)
            throw std::runtime_error("checkpoint or output directory already in use: "+path);
        if (err!=ENOSYS && err!=EOPNOTSUPP && err!=ENOTSUP) failure("flock",err);
        do {exclusive_=::open(marker_.c_str(),O_CREAT|O_EXCL|O_WRONLY|O_CLOEXEC|O_NOFOLLOW,0600);}
        while (exclusive_<0 && errno==EINTR);
        if (exclusive_<0)
        {
            const int cause=errno;
            if (cause==EEXIST || cause==EISDIR) conflict();
            failure("O_EXCL",cause);
        }
        std::fprintf(stderr,"AA-V2: flock unsupported (errno %d), using O_EXCL writer marker %s\n",
                     err,marker_.c_str());
    }
    WriterLock(const WriterLock&)=delete;
    WriterLock& operator=(const WriterLock&)=delete;
    ~WriterLock()
    {
        if (owner_==::getpid())
        {
            if (exclusive_>=0)
            {
                struct stat own{},live{};
                if (::fstat(exclusive_,&own)!=0 || ::lstat(marker_.c_str(),&live)!=0 ||
                    own.st_dev!=live.st_dev || own.st_ino!=live.st_ino || ::unlink(marker_.c_str())!=0)
                    std::fprintf(stderr,"AA-V2: verify writer marker after release: %s\n",marker_.c_str());
            }
            else if (madeDir_ && ::rmdir(marker_.c_str())!=0)
                std::fprintf(stderr,"AA-V2: unable to retire writer directory: %s\n",marker_.c_str());
        }
        if (exclusive_>=0) ::close(exclusive_);
    }
};
// Call with the destination writer lock held, before output rollback.
// A separate --cpo must be new. Canonical paths allow ./ and parent
// aliases, but a second directory entry (even a hard link) stays protected.
inline void checkDestination(const std::string& input,const std::string& output)
{
    const auto status=fs::symlink_status(output);
    if (status.type()==fs::file_type::not_found) return;
    require(!input.empty(),"checkpoint exists, use --resume or --auto-resume");
    require(fs::is_regular_file(status) && fs::canonical(input)==fs::canonical(output),
            "refusing to replace existing checkpoint destination, resume it or use a new path: "+output);
}
inline void syncParent(const std::string& path)
{
    auto parent=fs::path(path).parent_path();
    if (parent.empty()) parent=".";
    Fd d(::open(parent.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC));
    d.sync();
}
struct OutputStamp { uint64_t size; Digest digest; };
// fixed order: CSV, full TRR, solute TRR, solute XTC, full XTC
using Stamps=std::array<OutputStamp,5>;
struct Output
{
    std::string path;
    Sha256 sha;
    OutputStamp snapshot(uint64_t limit=UINT64_MAX,bool exact=false)
    {
        if (path.empty()) return {};
        Fd f(::open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW));
        struct stat s{};
        require(::fstat(f.fd,&s)==0 && S_ISREG(s.st_mode) && s.st_size>=0, "invalid output "+path);
        if (limit==UINT64_MAX) {f.sync();limit=uint64_t(s.st_size);}
        require(limit<=uint64_t(s.st_size) && limit>=sha.size(), "output truncated: "+path);
        if (exact) require(limit==uint64_t(s.st_size),"uncommitted data after completed output: "+path);
        unsigned char buf[32768];
        while (sha.size()<limit)
        {
            const auto n=::pread(f.fd,buf,std::min<uint64_t>(sizeof buf,limit-sha.size()),off_t(sha.size()));
            if (n<0 && errno==EINTR) continue;
            require(n>0,"readback failed: "+path);
            sha.update(buf,size_t(n));
        }
        return {sha.size(),sha.digest()};
    }
};
struct Outputs
{
    std::array<Output,5> files;
    Stamps save()
    {
        Stamps out{};
        for (size_t i=0;i<files.size();++i) out[i]=files[i].snapshot();
        return out;
    }
    void verify(const Stamps& stamps,bool exact=false)
    {
        for (size_t i=0;i<files.size();++i)
        {
            auto& f=files[i];
            const auto prefix=f.snapshot(stamps[i].size,exact);
            require(prefix.size==stamps[i].size && prefix.digest==stamps[i].digest,
                    "checkpoint output prefix mismatch: "+f.path);
        }
    }
    void rollback(const Stamps& stamps)
    {
        // Only after verifying every output. Discard any uncommitted suffix
        // left by SIGKILL, never a byte of the authenticated prefix.
        for (size_t i=0;i<files.size();++i)
        {
            auto& f=files[i];
            if (f.path.empty()) continue;
            Fd file(::open(f.path.c_str(),O_WRONLY|O_CLOEXEC|O_NOFOLLOW));
            require(::ftruncate(file.fd,off_t(stamps[i].size))==0,"output rollback failed: "+f.path);
        }
    }
};

struct Header
{
    char magic[8]={'A','A','V','2','C','P','T',0};
    uint32_t version=1, endian=0x01020304U, headerBytes=sizeof(Header), stateBytes=sizeof(gmx5x::CouplingState);
    int32_t sm=0, nSolute=0, nWaters=0, complete=0;
    int64_t step=0, target=0, ldSeed=0;
    double dt=0;
    int32_t npme=1, hmr=0;
    float box[3]{};
    int32_t grid[3]{};
    Digest signature{};
    Stamps outputs{};
};
struct Snapshot
{
    Header header{};
    Digest summaryDigest{}; // serialized only in v2, after the coordinates and velocities
    gmx5x::CouplingState state{};
    std::vector<float> x,v; // critical: canonical solute-first xyz, v(t-dt/2) before update
};
static_assert(std::is_trivially_copyable<Header>::value && std::is_trivially_copyable<gmx5x::CouplingState>::value,
              "checkpoint only contains pointer-free value types");

inline size_t coordCount(const Header& h)
{
    require(h.nSolute>=0 && h.nWaters>0 && int64_t(h.nSolute)+3LL*h.nWaters<=INT32_MAX/3,
            "invalid checkpoint atom count");
    return (size_t(h.nSolute)+3*size_t(h.nWaters))*3;
}
inline void validate(const Snapshot& a)
{
    const auto& h=a.header;
    const auto& st=a.state;
    const size_t n=coordCount(h);
    require(a.x.size()==n && a.v.size()==n && h.step>=0 && h.step<=h.target && st.currentStep==h.step &&
            (h.complete==0 || (h.complete==1 && h.step==h.target)), "invalid checkpoint step or lengths");
    require(h.version==1 || (h.version==2 && h.complete==1 && a.summaryDigest!=Digest{}),
            "invalid checkpoint summary version or digest");
    require(h.sm>0 && h.dt>0 && std::isfinite(h.dt) && (h.npme==1 || h.npme==2),"invalid checkpoint parameters");
    for (int i=0;i<3;++i)
        require(h.grid[i]>=4 && std::isfinite(h.box[i]) && h.box[i]>0 && std::isfinite(st.box[i]) && st.box[i]>0 &&
                std::isfinite(st.lastBox[i]) && std::isfinite(st.vcm[i]) && std::isfinite(st.mu[i]) &&
                std::isfinite(st.invMu[i]),"invalid checkpoint box or pressure coupling");
    for (int i=0;i<3;++i)
        require(double(h.box[i])==st.box[i],"checkpoint box and coupling state disagree");
    for (int i=0;i<6;++i)
        require(std::isfinite(st.ekinh[0][i]) && std::isfinite(st.ekinhOld[0][i]) && std::isfinite(st.ekinf[0][i]) &&
                std::isfinite(st.pres[i]),"nonfinite checkpoint kinetic or pressure tensor");
    require(std::isfinite(st.thermIntegral[0]) && std::isfinite(st.barosIntegral) &&
            std::isfinite(st.lambda[0]),"invalid thermostat or barostat state");
    for (size_t i=0;i<n;++i) if (!std::isfinite(a.x[i]) || !std::isfinite(a.v[i]))
        throw std::runtime_error("nonfinite checkpoint coordinates or velocities");
}
// Only completed checkpoints carry a summary digest. Periodic saves and
// preemption stay byte-compatible with v1. A failed later extension can
// replace the summary before it publishes its state, so check it only
// when returning success without integrating any more steps.
inline void bindSummary(Snapshot& s,const std::string& text)
{
    require(!text.empty() && s.header.step==s.header.target,"invalid final summary or step");
    Sha256 hash;
    hash.update(text.data(),text.size());
    s.summaryDigest=hash.digest();
    s.header.version=2;
    s.header.complete=1;
}
inline void verifySummary(const Snapshot& s,const std::string& path,const std::string& mode)
{
    require(s.header.complete==1,"summary check requires a complete checkpoint");
    const auto n=fs::file_size(path);
    require(n>0,"empty final summary");
    if (s.header.version==2)
    {
        Output file{path,{}};
        require(file.snapshot(n,true).digest==s.summaryDigest,"completed run summary checksum mismatch");
        return;
    }
    // Legacy v1 has no summary hash. Validate the canonical metadata emitted
    // by its writer without claiming byte identity.
    // The fixed v1 writer emits fewer than 4 KiB, even with all counters.
    require(s.header.version==1 && n<=65536 && !fs::is_symlink(path),"invalid legacy run summary");
    std::ifstream in(path,std::ios::binary);
    std::string text(std::istreambuf_iterator<char>(in),{});
    const auto field=[&](const std::string& token){return text.find(token)!=std::string::npos;};
    require(text.size()==n && text.size()>=2 && text.compare(text.size()-2,2,"}\n")==0 &&
            text.rfind("{\n  \"GMX5X_AA_TRACK\": \"A\",\n  \"status\": \"OK\",\n  \"mode\": \""+mode+"\",\n",0)==0 &&
            field("\"nsteps\": "+std::to_string(s.header.step)+",") &&
            field("\"sm\": "+std::to_string(s.header.sm)+",") && field("\"checkpoint\": true,") &&
            field("\"overflow_flags\": 0, \"constraint_warnings\": 0,"),
            "legacy completed run summary mismatch");
}
// Prepare a synced private file on the destination filesystem. Publish a
// complete state only after the summary and trajectory prefixes are durable.
template<class Emit>
inline void atomicReplace(const std::string& path, Emit emit)
{
    std::string tmp=path+".tmp.XXXXXX";
    Fd f(::mkstemp(tmp.data()));
    try
    {
        emit([&](const void* data,size_t len)
        {
            auto* p=static_cast<const unsigned char*>(data);
            while (len)
            {
                const auto written=::write(f.fd,p,len);
                if (written<0 && errno==EINTR) continue;
                require(written>0,"write failed: "+path);
                p+=written;len-=size_t(written);
            }
        });
        f.sync(); f.close();
        require(::rename(tmp.c_str(),path.c_str())==0,"cannot publish "+path);
        syncParent(path);
    }
    catch (...) {::unlink(tmp.c_str());throw;}
}
inline void write(const std::string& path,const Snapshot& s)
{
    validate(s);
    atomicReplace(path,[&](auto put)
    {
        Sha256 sha;
        auto emit=[&](const void* data,size_t len){sha.update(data,len);put(data,len);};
        emit(&s.header,sizeof(s.header));emit(&s.state,sizeof(s.state));
        emit(s.x.data(),s.x.size()*sizeof(float));emit(s.v.data(),s.v.size()*sizeof(float));
        if (s.header.version==2) emit(s.summaryDigest.data(),s.summaryDigest.size());
        const auto digest=sha.digest();
        put(digest.data(),digest.size());
    });
}
inline Snapshot read(const std::string& path,const Header& expected)
{
    Fd f(::open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW));
    Snapshot s;
    struct stat info{};
    const size_t n=coordCount(expected);
    const uint64_t baseBytes=sizeof(s.header)+sizeof(s.state)+2*n*sizeof(float)+sizeof(Digest);
    require(::fstat(f.fd,&info)==0 && S_ISREG(info.st_mode) &&
            (uint64_t(info.st_size)==baseBytes || uint64_t(info.st_size)==baseBytes+sizeof(Digest)),
            "checkpoint length/atom count mismatch");
    Sha256 sha;
    auto receive=[&](void* data,size_t len)
    {
        auto* p=static_cast<unsigned char*>(data);
        while (len)
        {
            const auto got=::read(f.fd,p,len);
            if (got<0 && errno==EINTR) continue;
            require(got>0,"checkpoint truncated");
            sha.update(p,size_t(got)); p+=got; len-=size_t(got);
        }
    };
    auto& h=s.header;
    receive(&h,sizeof(h));receive(&s.state,sizeof(s.state));
    s.x.resize(n);s.v.resize(n);receive(s.x.data(),n*sizeof(float));receive(s.v.data(),n*sizeof(float));
    const bool hasSummary=uint64_t(info.st_size)>baseBytes;
    if (hasSummary) receive(s.summaryDigest.data(),s.summaryDigest.size());
    Digest stored{};
    const auto computed=sha.digest();receive(stored.data(),stored.size());
    require(stored==computed,"checkpoint checksum mismatch");
    require(std::memcmp(h.magic,expected.magic,sizeof(h.magic))==0 && h.version==(hasSummary ? 2U : 1U) &&
            h.endian==expected.endian && h.headerBytes==sizeof(h) && h.stateBytes==sizeof(s.state),
            "incompatible AA-V2 checkpoint format");
    require(h.sm==expected.sm,"checkpoint SM mismatch: sm_"+std::to_string(h.sm)+" vs sm_"+std::to_string(expected.sm));
    require(h.signature==expected.signature && h.nSolute==expected.nSolute && h.nWaters==expected.nWaters &&
            h.npme==expected.npme && h.hmr==expected.hmr && h.dt==expected.dt && h.ldSeed==expected.ldSeed &&
            std::equal(h.grid,h.grid+3,expected.grid), "checkpoint physics, topology or output schedule mismatch");
    require(expected.target>=h.step,"requested target precedes the checkpoint");
    validate(s);
    return s;
}
inline void bindTopology(Sha256& h,const AaLoadedSystem& sys)
{
    h.value(sys.nWaters);h.value(sys.nSolute);
    h.array(sys.solMass);h.array(sys.solType);h.array(sys.inputAtom);
    for (const auto& atom:sys.solXQ) h.value(atom.w);
    h.array(sys.c6Table);h.array(sys.c12Table);h.array(sys.solExclMask);
    h.array(sys.bonds);h.array(sys.constraints);h.array(sys.angles);h.array(sys.dihedrals);h.array(sys.pairs14);
#if defined(GMX5X_AA_HAS_HARM_IMPROPER) && GMX5X_AA_HAS_HARM_IMPROPER
    h.array(sys.harmImps);
#endif
    const auto& p=sys.params;
    for (const auto c:{p.dt,p.rc,p.rvdwSwitch,p.ewaldBeta,p.fc,p.qO,p.qH,p.mO,p.mH,p.dOH,p.dHH,p.c6OO,p.c12OO,
                       p.fudgeLJ,p.fudgeQQ}) h.value(c);
    h.value(p.ewaldSelfEnergy);h.value(p.owTypeIdx);
}

}}} // namespace gmx5x::aa::checkpoint
#endif
