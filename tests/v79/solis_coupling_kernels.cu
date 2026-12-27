// The kernels of solis_v79_coupling.cuh as the loop launches them, for solis_spills.sh.
#include "solis_v79_coupling.cuh"

using namespace gmx5x::v79;

struct WholeRecord // every field of a record, so at least as large as the loop's writer
{
    const CouplingSettings* p;
    const Accumulators*     a;
    const CouplingState*    cs;
    const int64_t*          epochStart;
    int                     offset;
    Record*                 to;

    __device__ void operator()(int t, const CouplingShared& s) const
    {
        if (t == 0) to->step = *epochStart + offset, to->barostatWork = s.barostatWork;
        if (t < kEnergies) to->energy[t] = a->energy[t];
        if (t < 2) to->constraintSum[t] = a->constraintSum[t];
        if (t < 3) to->box[t] = s.box[t], to->boxVelocity[t] = s.boxVelocity[t];
        if (t < 6) to->virialConstraints[t] = a->sums.virialConstraints[t];
        if (t < kMaxTcGroups) to->thermostatWork[t] = s.thermostatWork[t], to->lambda[t] = double(s.lambda[t]);
        if (t < 9) to->virial[t] = s.virial[t], to->pressure[t] = s.pressure[t];
        for (int i = t; i < kMaxTcGroups * 6; i += 32) to->kinetic[i / 6][i % 6] = 0.5 * (s.half[i] + s.halfOld[i]);
    }
};

// `settings`: on the host, an argument of the kernel; `p`: the same on the card
void launchCoupling(cudaStream_t stream, const Step& now, const CouplingSettings& settings, const CouplingSettings* p, const State& st, CouplingState* cs, Move* move, Record* record, CouplingNumbers& numbers)
{
    numbers.reach(stream, p, 0);
    couplingKernel<NoRecord><<<1, coupling::kThreads, 0, stream>>>(now, settings, st, cs, move, numbers.table(), NoRecord{});
    couplingKernel<WholeRecord><<<1, coupling::kThreads, 0, stream>>>(now, settings, st, cs, move, numbers.table(), WholeRecord{ p, st.acc, cs, st.epochStart, now.offset, record });
    moveKernel<false><<<(st.n + 255) / 256, 256, 0, stream>>>(now, st, move);
    moveKernel<true><<<(st.n + 255) / 256, 256, 0, stream>>>(now, st, move);
}
