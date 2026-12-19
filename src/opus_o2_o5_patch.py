#!/usr/bin/env python3
"""opus_o2_o5_patch.py (S3-3-OPUS-06, OPUS): additive O2 / O5 edits for an extracted gmx5x tree (V71.4 or C04-D).

    apply TREE [--header PATH]   edit TREE/src/gromacs/gmx5x in place (run it on a copy) and install the header
    diff BASE PATCHED            unified diff of the gmx5x directories, labelled a/<file> b/<file> (path-clean)

O2: Cap 256 / 320 / 384 cases in launchShortPrune, launchRollingPrune (launchFastPrune) and launchInitialShortPrune;
    DeviceList keeps the V71.4 rule capacity for path selection and takes the capacity from o2::chooseSplitCap
    (setup probe, margin 1.5, GMX5X_SPLIT_CAP / GMX5X_SPLIT_CAP_PROBE); the packed-row and fast-prune gates test the
    rule capacity and that the chosen capacity is compiled; the contact audit stays gated at rowCapacity <= 192.
O5: the list error buffer holds two sticky words, error[0] for the outer producers (makeKeys, search) and error[1]
    for the inner producers (every prune launch); collectStatus is unchanged (outer word), the host downloads the
    inner word next to the Status, "list flags" stays outer | inner and a failing epoch appends o2::listFailureSuffix.
Every anchor must occur exactly once; nothing is written unless all edits of a file apply.
"""
import argparse
import difflib
import shutil
import sys
from pathlib import Path

HEADER = "opus_o2_o5_split_cap.hpp"
SUB = Path("src/gromacs/gmx5x")
CAPS = (256, 320, 384)


def edits():
    """(file, old, new) in application order."""
    e = []
    # ---- astra_device_list.cuh ----------------------------------------------------------------------------------
    f = "astra_device_list.cuh"
    e.append((f, '#include "astra_pairlist.cuh"\n', '#include "astra_pairlist.cuh"\n#include "opus_o2_o5_split_cap.hpp"\n'))
    e.append((f, "    RowOverflow = 4,\n    DeltaOverflow = 8,\n};\n",
              "    RowOverflow = 4,\n    DeltaOverflow = 8,\n"
              "    // O5 (S3-3-OPUS-06): which producer raised RowOverflow, decoded on the host from the outer word (makeKeys,\n"
              "    // search) and the inner word (prunes) by o2::listDetail. No device code sets these bits.\n"
              "    OuterRowOverflow = o2::kOuterRowOverflow,\n"
              "    InnerRowOverflow = o2::kInnerRowOverflow,\n};\n"
              "static_assert(BadBox == o2::kBadBox && BadCoordinate == o2::kBadCoordinate && RowOverflow == o2::kRowOverflow\n"
              "                      && DeltaOverflow == o2::kDeltaOverflow,\n"
              "              \"o2 decoder mirrors the device list failure bits\");\n"))
    e.append((f, "    DeviceList(CgListConfig config, int rowCapacity);\n",
              "    DeviceList(CgListConfig config, int rowCapacity, o2::Policy splitPolicy = o2::Policy{});\n"))
    e.append((f, "    int* errorBuffer();\n    const int* error() const;\n",
              "    int* errorBuffer();\n    const int* error() const;\n"
              "    int* innerErrorBuffer();       // O5: the inner producers' sticky word, error() + 1\n"
              "    const int* innerError() const;\n"
              "    int ruleSplitCapacity() const; // O2: V71.4 rule capacity (0: no split rows); selects the list path\n"
              "    const o2::Choice& splitCapChoice() const;\n"))
    # ---- astra_device_list.cu -----------------------------------------------------------------------------------
    f = "astra_device_list.cu"
    e.append((f, "    int nGroups{}, blocks{}, splitCap=0;\n",
              "    int nGroups{}, blocks{}, splitCap=0;\n"
              "    int ruleCap=0;            // O2: V71.4 rule capacity, selects the list path\n"
              "    o2::Choice splitChoice{}; // O2: rule, setup probe and chosen capacity\n"))
    e.append((f, "    void init(CgListConfig c, int rowCapacity)\n",
              "    void init(CgListConfig c, int rowCapacity, const o2::Policy& splitPolicy)\n"))
    e.append((f, "        rows = Rows{allocate<unsigned>(capacity), allocate<int>(nGroups+1), rowCapacity, allocate<int>(1)};\n"
                 "        check(cudaMemset(rows.error, 0, sizeof(int)));\n",
              "        // O5: error[0] is the outer producers' word (makeKeys, search), error[1] the inner producers' (prunes).\n"
              "        rows = Rows{allocate<unsigned>(capacity), allocate<int>(nGroups+1), rowCapacity, allocate<int>(2)};\n"
              "        check(cudaMemset(rows.error, 0, 2*sizeof(int)));\n"))
    e.append((f, "            if(n>std::numeric_limits<int>::max()/splitCap)\n"
                 "                throw std::overflow_error(\"Inner row capacity exceeds addressable list\");\n",
              "            // O2 (S3-3-OPUS-06): the rule capacity keeps selecting the path; the setup probe may only raise it.\n"
              "            ruleCap=splitCap;\n"
              "            splitChoice=o2::chooseSplitCap(ruleCap,splitPolicy);\n"
              "            splitCap=splitChoice.chosen;\n"
              "            if(n>std::numeric_limits<int>::max()/splitCap)\n"
              "                throw std::overflow_error(\"Inner row capacity exceeds addressable list\");\n"))
    e.append((f, "               && (splitCap==144 || splitCap==192))\n",
              "               && (ruleCap==144 || ruleCap==192) && o2::isCompiledCap(splitCap))\n"))
    e.append((f, "                                splitCap,rows.error,stream);\n",
              "                                splitCap,rows.error+1,stream);\n"))
    for t in ("splitInner<Ci,4>", "splitInner<Ci,8>", "splitInner<Ci>"):
        e.append((f, t + "<<<blocks,kBlock,0,stream>>>(x,box,cfg,outer.list,inner,splitCap,rows.error);\n",
                  t + "<<<blocks,kBlock,0,stream>>>(x,box,cfg,outer.list,inner,splitCap,rows.error+1);\n"))
    e.append((f, "DeviceList::DeviceList(CgListConfig config, int rowCapacity)\n",
              "DeviceList::DeviceList(CgListConfig config, int rowCapacity, o2::Policy splitPolicy)\n"))
    e.append((f, "    p->init(config, rowCapacity);\n", "    p->init(config, rowCapacity, splitPolicy);\n"))
    e.append((f, "const int* DeviceList::error() const { return impl_->rows.error; }\n",
              "const int* DeviceList::error() const { return impl_->rows.error; }\n"
              "int* DeviceList::innerErrorBuffer() { return impl_->rows.error + 1; }\n"
              "const int* DeviceList::innerError() const { return impl_->rows.error + 1; }\n"
              "int DeviceList::ruleSplitCapacity() const { return impl_->ruleCap; }\n"
              "const o2::Choice& DeviceList::splitCapChoice() const { return impl_->splitChoice; }\n"))
    e.append((f, "    int result = 0;\n"
                 "    check(cudaMemcpyAsync(&result, error(), sizeof(int), cudaMemcpyDeviceToHost, stream));\n"
                 "    check(cudaStreamSynchronize(stream));\n"
                 "    return result;\n",
              "    int result[2] = {0, 0}; // O5: outer and inner words\n"
              "    check(cudaMemcpyAsync(result, error(), 2 * sizeof(int), cudaMemcpyDeviceToHost, stream));\n"
              "    check(cudaStreamSynchronize(stream));\n"
              "    return result[0] | result[1];\n"))
    e.append((f, "                       impl_->rows.error,part,parts,stream);\n",
              "                       impl_->rows.error+1,part,parts,stream);\n"))
    # ---- prune launchers (new Cap instances only) ---------------------------------------------------------------
    f = "opus_short_prune.cuh"
    e.append((f, '        default: throw std::invalid_argument("gmx5x::launchShortPrune: cap must be 144 or 192");\n',
              "".join("        case %d: // O2\n"
                      "            opus_short::launchShortPruneT<%d>(x, box, cfg, outer, target, failure, pad, waterType, "
                      "pureWater, stream);\n            break;\n" % (c, c) for c in CAPS)
              + '        default: throw std::invalid_argument("gmx5x::launchShortPrune: cap must be 144, 192, 256, 320 or 384");\n'))
    f = "opus_fast_prune.cuh"
    e.append((f, "//! Needs Ci 4, full, AtomExact and 32768 <= nAtoms <= kMaxListAtoms (stripe layout, V10 j); cap 128, 144 or 192.\n",
              "//! Needs Ci 4, full, AtomExact and 32768 <= nAtoms <= kMaxListAtoms (stripe layout, V10 j); cap 128, 144, 192,\n"
              "//! or (O2) 256, 320, 384.\n"))
    e.append((f, '        default: throw std::invalid_argument("gmx5x::launchRollingPrune: cap must be 128, 144 or 192");\n',
              "".join("        case %d: opus_prune::launchFastPruneT<%d, 1>(x, box, cfg, outer, inner, failure, stream, part, "
                      "parts); break; // O2\n" % (c, c) for c in CAPS)
              + '        default: throw std::invalid_argument("gmx5x::launchRollingPrune: cap must be 128, 144, 192, 256, 320 or 384");\n'))
    f = "opus_initial_prune.cuh"
    e.append((f, '        default: throw std::invalid_argument("gmx5x::launchInitialShortPrune: cap must be 144 or 192");\n',
              "".join("        case %d: // O2\n"
                      "            opus_initial::launchInitialShortPruneT<%d>(x, cfg, outer, target, failure, pad, waterType, "
                      "pureWater, stream);\n            break;\n" % (c, c) for c in CAPS)
              + '        default: throw std::invalid_argument("gmx5x::launchInitialShortPrune: cap must be 144, 192, 256, 320 or 384");\n'))
    # ---- astra_md_gpu.cu (identical anchors in V71.4 and C04-D) -------------------------------------------------
    f = "astra_md_gpu.cu"
    e.append((f, "    Frame *dev=nullptr,*host=nullptr;\n",
              "    Frame *dev=nullptr,*host=nullptr;\n"
              "    int* listInnerHost=nullptr; // O5: pinned copy of the inner producers' list word\n"))
    e.append((f, "        :opt(options),stream(owner.s),list(opt.list,opt.capacity)\n    {\n        const int n=h.size();\n",
              "        :opt(options),stream(owner.s),list(opt.list,opt.capacity,o2::policyFor(h,opt.list))\n    {\n"
              "        const int n=h.size();\n"
              "        if(list.splitCapChoice().rule>0)\n"
              "            std::fprintf(stderr,\"%s\\n\",o2::describeChoice(list.splitCapChoice()).c_str());\n"))
    e.append((f, "        host=mem.host<Frame>(1);\n",
              "        host=mem.host<Frame>(1);\n        listInnerHost=mem.host<int>(1);\n        *listInnerHost=0;\n"))
    e.append((f, "               && (k.rowCapacity==144 || k.rowCapacity==192))\n",
              "               && (list.ruleSplitCapacity()==144 || list.ruleSplitCapacity()==192)\n"
              "               && o2::isCompiledCap(k.rowCapacity))\n"))
    e.append((f, '                 "Contact audit requires the B short-row path");\n',
              '                 "Contact audit requires the B short-row path with rowCapacity <= 192 (256-slot hash);"\n'
              '                 " with GMX5X_LIST_AUDIT=1 force GMX5X_SPLIT_CAP=192");\n'))
    for ind in (44, 37):
        e.append((f, "\n" + " " * ind + "k.rowCapacity,list.errorBuffer(),ghostSpan,k.waterType,pureWater,stream);\n",
                  "\n" + " " * ind + "k.rowCapacity,list.innerErrorBuffer(),ghostSpan,k.waterType,pureWater,stream);\n"))
    e.append((f, "        download(&host->status,&dev->status,sizeof(Status));\n",
              "        download(&host->status,&dev->status,sizeof(Status));\n"
              "        download(listInnerHost,list.innerError(),sizeof(int));\n"))
    e.append((f, "        if(status.listFailure || status.forceFailure || status.muWarnings || status.rngMiss)\n",
              "        const int listInner=*listInnerHost; // O5: inner producers' word (collectStatus copies the outer one)\n"
              "#ifdef GMX5X_EWALD\n"
              "        static_assert(((o2::kOuterRowOverflow|o2::kInnerRowOverflow)\n"
              "                       &(c04::kFailEwaldMask|c04::kFailEngineOther|c04::kFailNonFinite))==0,\n"
              "                      \"O5 bits collide with the C04 failure bits\");\n"
              "#endif\n"
              "        if(status.listFailure || listInner || status.forceFailure || status.muWarnings || status.rngMiss)\n"))
    e.append((f, '                     +" list flags "+std::to_string(status.listFailure)\n',
              '                     +" list flags "+std::to_string(status.listFailure|listInner)\n'))
    e.append((f, '                     +" RNG misses "+std::to_string(status.rngMiss));\n',
              '                     +" RNG misses "+std::to_string(status.rngMiss)\n'
              "                     +o2::listFailureSuffix(status.listFailure,listInner,list.splitCapChoice(),opt.capacity,\n"
              "                                            ghostSpan));\n"))
    return e


def apply(tree, header):
    d = Path(tree) / SUB
    if not d.is_dir():
        sys.exit("no %s under %s" % (SUB, tree))
    if (d / HEADER).exists():
        sys.exit("%s already present: tree already patched?" % HEADER)
    texts = {}
    for name, old, new in edits():
        if name not in texts:
            texts[name] = (d / name).read_text()
        k = texts[name].count(old)
        if k != 1:
            sys.exit("anchor in %s found %d times:\n%s" % (name, k, old))
        texts[name] = texts[name].replace(old, new)
    for name, s in texts.items():
        (d / name).write_text(s)
    shutil.copyfile(header, d / HEADER)
    counts = {}
    for name, _, _ in edits():
        counts[name] = counts.get(name, 0) + 1
    for name in sorted(counts):
        print("edited %-24s %2d anchors" % (name, counts[name]))
    print("installed %s" % HEADER)


def diff(base, patched):
    a, b = Path(base) / SUB, Path(patched) / SUB
    names = sorted({p.name for p in a.iterdir()} | {p.name for p in b.iterdir()})
    out = []
    for n in names:
        x = (a / n).read_text().splitlines(keepends=True) if (a / n).exists() else []
        y = (b / n).read_text().splitlines(keepends=True) if (b / n).exists() else []
        if x != y:
            out.extend(difflib.unified_diff(x, y, "a/%s/%s" % (SUB, n) if x else "/dev/null",
                                            "b/%s/%s" % (SUB, n), n=3))
    sys.stdout.write("".join(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("apply")
    p.add_argument("tree")
    p.add_argument("--header", default=str(Path(__file__).resolve().parent / HEADER))
    q = sp.add_parser("diff")
    q.add_argument("base")
    q.add_argument("patched")
    a = ap.parse_args()
    if a.cmd == "apply":
        apply(a.tree, a.header)
    else:
        diff(a.base, a.patched)


if __name__ == "__main__":
    main()
