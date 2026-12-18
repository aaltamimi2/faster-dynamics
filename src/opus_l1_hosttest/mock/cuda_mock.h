#pragma once
#include <cmath>
struct float3 { float x, y, z; };
inline float3 operator+(float3 a, float3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
inline float3 operator-(float3 a, float3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
inline float3 operator*(float s, float3 a) { return { s * a.x, s * a.y, s * a.z }; }
inline void   atomicAdd(float* p, float v) { *p += v; }
struct PbcAiuc { float invBoxDiagZ, boxZX, boxZY, boxZZ, invBoxDiagY, boxYX, boxYY, invBoxDiagX, boxXX; };
// same operation order as pbcDxAiuc() in pbc_aiuc_cuda.cuh
inline float3 pbcDxAiuc(const PbcAiuc& p, const float3 r1, const float3 r2)
{
    float3 dr  = r1 - r2;
    float  shz = rintf(dr.z * p.invBoxDiagZ);
    dr.x -= shz * p.boxZX; dr.y -= shz * p.boxZY; dr.z -= shz * p.boxZZ;
    float shy = rintf(dr.y * p.invBoxDiagY);
    dr.x -= shy * p.boxYX; dr.y -= shy * p.boxYY;
    float shx = rintf(dr.x * p.invBoxDiagX);
    dr.x -= shx * p.boxXX;
    return dr;
}
