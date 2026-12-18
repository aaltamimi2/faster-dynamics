// Rolling refresh uses coordinates of step s for force evaluations from
// s+1 through s+stride. The estimator already uses listLifetime=stride.
// A bit denotes the active memory bank of each 8-row stripe class.
#ifndef GMX5X_ASTRA_ROLL_SCHEDULE_HPP
#define GMX5X_ASTRA_ROLL_SCHEDULE_HPP
namespace gmx5x
{
struct RollSchedule
{
    int stride;
    int parts;
    int length;

    constexpr bool valid() const
    {
        if(parts<=0 || parts>=stride || parts>8 || (parts&(parts-1)) || length<=stride)
            return false;
        // Last step uses the oldest stripe from the last complete sweep.
        return (length-1)%stride+parts<=stride;
    }

    constexpr int nextPart(int offset) const
    {
        if(!valid() || offset<=0 || offset>=length) return -1;
        const int due=(offset/stride+1)*stride;
        const int index=offset+parts-due;
        return due<length && index>=0 ? index : -1;
    }
};
}
#endif
