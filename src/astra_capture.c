/*
 * Diagnostic only. Observe the existing step-0 XTC callback, after force
 * spreading and before leapfrog update. No nstfout or TPR edits. Neither
 * the observer nor -pforce is used for throughput or ensemble runs.
 *
 * ABI: Linux x86-64 mixed-precision shared GROMACS, one rank. The two
 * iterators in gmx::ArrayRef<const RVec> are the begin and end pointers.
 * Keep all arguments intact and forward to the original writer. The host
 * span is valid on this virial step. verify_equiv.py also checks its size
 * and all magnitudes against mdrun -pforce 0 for the locked systems.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#if !defined(__linux__) || !defined(__x86_64__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "Step-0 capture requires little-endian Linux x86-64."
#endif

#define WRITER "_Z32mdoutf_write_to_trajectory_filesP8_IO_FILEPK9t_commrecP10gmx_mdoutfiildP7t_stateS7_P18ObservablesHistoryN3gmx8ArrayRefIKNSA_11BasicVectorIfEEEEPNSA_25WriteCheckpointDataHolderE"

typedef struct { const float *begin, *end; } ForceSpan;
typedef void Writer(FILE *, const void *, void *, int, int, int64_t, double,
                    void *, void *, void *, ForceSpan, void *);
extern Writer observe __asm__(WRITER);

static void die(const char *why)
{
    fprintf(stderr, "gmx5x observer: %s\n", why);
    _exit(74);
}

void observe(FILE *log, const void *cr, void *out, int flags, int natoms,
             int64_t step, double time, void *local, void *global,
             void *history, ForceSpan forces, void *checkpoint)
{
    Writer *writer = (Writer *)dlsym(RTLD_NEXT, WRITER);
    if (!writer) die("original trajectory writer unavailable");
    if (step == 0) {
        const char *count = getenv("GMX5X_CAPTURE_ATOMS");
        char *end = NULL;
        if (!count || natoms <= 0 || strtol(count, &end, 10) != natoms || *end != '\0' ||
            time != 0 || !forces.begin ||
            (uintptr_t)forces.end - (uintptr_t)forces.begin != (size_t)natoms * 3 * sizeof(float))
            die("invalid step-0 force buffer, atom count or start time");
        FILE *file = fopen("forces.f32", "wbx");
        if (!file) die("cannot exclusively create forces.f32");
        if (fwrite(forces.begin, 3 * sizeof(float), natoms, file) != (size_t)natoms ||
            fclose(file) != 0)
            die("failed writing step-0 forces");
    }
    writer(log, cr, out, flags, natoms, step, time, local, global, history, forces, checkpoint);
}
