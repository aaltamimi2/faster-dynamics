"""Prepares the text of stock GROMACS that aa_v3_coupling_test.cu is compared with: aa_v3_stock_text.py GROMACS_SOURCE OUT_FOLDER
Cuts C-rescale and V-rescale out of src/gromacs/mdlib/coupling.cpp and copies the random number headers, all unchanged. Only the few helper
headers that those include are replaced by small stand-ins."""
import pathlib, re, shutil, sys

src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]) / "gromacs"
for folder in ("math", "random", "utility"):
    (out / folder).mkdir(parents=True, exist_ok=True)
for name in ("exponentialdistribution", "gammadistribution", "seed", "threefry", "normaldistribution", "uniformrealdistribution"):
    shutil.copyfile(src / f"src/gromacs/random/{name}.h", out / f"random/{name}.h")
shutil.copyfile(src / "api/legacy/include/gromacs/math/units.h", out / "math/units.h")

text = (src / "src/gromacs/mdlib/coupling.cpp").read_text()
def cut(start):
    a = text.index(start)
    return text[a:text.index("\n}\n", a) + 3]
template = "template<PressureCoupling pressureCouplingType>\n"
(out / "coupling_text.inc").write_text("\n".join([
    cut("static inline real compressibilityFactor("),
    "template<PressureCoupling>\nstatic void calculateScalingMatrixImplDetail(const PressureCouplingOptions&, int64_t, real, Matrix3x3*, real, "
    "const matrix, const matrix, real, real, int64_t);\n",
    cut(template + "static void calculateScalingMatrixImpl("),
    cut("template<>\nvoid calculateScalingMatrixImplDetail<PressureCoupling::CRescale>("),
    cut(template + "void pressureCouplingCalculateScalingMatrix("),
    cut("static real vrescale_sumnoises("), cut("real vrescale_resamplekin("), cut("void vrescale_tcoupl(")]))

stand_ins = {
    "math/functions.h": """#include <cmath>
#include <cstdint>
namespace gmx {
constexpr int highestBit(std::uint64_t n) { int bit = -1; while (n != 0) ++bit, n >>= 1; return bit; }
template<std::uint64_t n> struct StaticLog2 { static constexpr int value = highestBit(n); };
static inline float invsqrt(float x) { return 1.0F / std::sqrt(x); }
static inline double invsqrt(double x) { return 1.0 / std::sqrt(x); }
static inline int roundToInt(float x) { return int(std::rint(x)); }
static inline int roundToInt(double x) { return int(std::rint(x)); }
}
""",
    "utility/basedefinitions.h": "#include <cstdint>\n#define gmx_unused __attribute__((unused))\n",
    "utility/classhelpers.h": "#define GMX_DISALLOW_COPY_AND_ASSIGN(T) T& operator=(const T&) = delete; T(const T&) = delete\n",
    "utility/exceptions.h": """#include <stdexcept>
#include <string>
namespace gmx {
struct InternalError : std::runtime_error { using std::runtime_error::runtime_error; };
struct InvalidInputError : std::runtime_error { using std::runtime_error::runtime_error; };
}
#define GMX_THROW(e) throw e
""",
    "utility/gmxassert.h": "#include <stdexcept>\n#define GMX_ASSERT(c, m)\n#define GMX_RELEASE_ASSERT(c, m) do { if (!(c)) throw std::runtime_error(m); } while (0)\n",
    "utility/real.h": "using real = float;\nconstexpr float operator\"\" _real(long double x) { return float(x); }\n#define GMX_FLOAT_MIN 1.17549435e-38f\n#define GMX_REAL_MIN GMX_FLOAT_MIN\n",
}
for name, body in stand_ins.items():
    (out / name).write_text("#pragma once\n" + body)
version = re.search(r"set\(GMX_VERSION_MAJOR (\d+)\)", (src / "cmake/gmxVersionInfo.cmake").read_text()) if (src / "cmake/gmxVersionInfo.cmake").exists() else None
print("text of stock GROMACS", version.group(1) if version else "(version file missing)", "from", src)
