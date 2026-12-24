#!/usr/bin/env python3
"""gpu_roofline_scorecard.py: how much of each GPU does the engine use? (SPEC-08, section 5)

  gpu_roofline_scorecard.py --bench bench_*.json --work work_atlas.csv work_solis.csv work_kira.csv
                            [--steps local_4080=bench_local_4080_steps.txt] [--lists lists_atlas.csv]
                            [--telemetry telemetry.json] [--engine v77] [--out-md FILE] [--out-json FILE]
  gpu_roofline_scorecard.py --selftest

Reads files only, starts nothing, needs only the Python standard library (3.6 or newer).

--bench      files of v77_paired_bench.py or v78_paired_bench.py. A new card (e.g. a Vast RTX 4070 Ti SUPER) is one more file.
--work       useful work per MD step (rules: inputs/COUNTING_RULES.txt). If two files count the same thing, the first one wins and the
             second one is used as a check.
--steps      SITE=FILE, times of the steps alone for benchmark files that do not hold them (old format).
--lists      memory that the pair kernels touch per step (column sum_MB), for the question whether a box fits into the L2 cache.
--telemetry  {"SITE": {"BOX or *": {"f_sust_mhz": 1, "p_sust_w": 1, "source": "text"}}}, wins over the clocks in the benchmark file.
"""
import argparse, csv, json, os, re, statistics, sys, tempfile

# cores: FP32 units. bw: GB/s of the DRAM. l2: MB. tdp: W. launch: us, the shortest kernel plus the pause before the next one, from traces
# (RTX 4080: V77; Ada, A4500, V100: V76.1b; 4070 Ti cards: same generation as the RTX 4080, not measured). usd: per hour, Vast, December 2026.
GPUS = {
    'RTX 4000 SFF Ada': dict(match=r'RTX 4000 SFF Ada', sm=48, cores=6144, bw=280.0, l2=48.0, tdp=70, launch=1.2, usd=None),
    'RTX A4500': dict(match=r'RTX A4500', sm=56, cores=7168, bw=640.0, l2=6.0, tdp=200, launch=1.2, usd=None),
    'RTX 4070 Ti': dict(match=r'RTX 4070 Ti(?! SUPER)', sm=60, cores=7680, bw=504.0, l2=48.0, tdp=285, launch=1.1, usd=0.185),
    'RTX 4070 Ti SUPER': dict(match=r'RTX 4070 Ti SUPER', sm=66, cores=8448, bw=672.0, l2=48.0, tdp=285, launch=1.1, usd=0.19),
    'RTX 4080': dict(match=r'RTX 4080(?! SUPER)', sm=76, cores=9728, bw=716.8, l2=64.0, tdp=320, launch=1.1, usd=0.22),    # price of an RTX 4080 SUPER
    'V100 SXM2': dict(match=r'V100-SXM2', sm=80, cores=5120, bw=900.0, l2=6.0, tdp=300, launch=2.9, usd=None),
}
REF = 'RTX 4080'
MARK = '<!-- tables written by gpu_roofline_scorecard.py, do not edit below -->'
CLEAN = 0.10            # stock counts as clean if its rounds are positive and differ by at most 10 %


def card_of(text):
    hit = [k for k, g in GPUS.items() if re.search(g['match'], text)]
    if len(hit) != 1: sys.exit('unknown GPU "%s": please add it to the table GPUS' % text)
    return hit[0]


def group(item):
    for k in ('lj', 'charge', 'mesh', 'direct', 'bonded'):
        if item.startswith(k): return k
    return item


def read_work(files):
    """{box: {'flops', 'bytes', 'stages', 'parts': {group: flops}}} and a list of (box, group, second count / first count).
    Stages: LJ, charge pairs and mesh can run side by side, so the longest chain counts. Pairs are compared by their number, the rest by FLOPs."""
    work, checks = {}, []
    for f in files:
        mine = {}
        for r in csv.DictReader(open(f)):
            g = mine.setdefault((r['system'], group(r['item'])), [0.0, 0.0, 0, 0.0]); g[3] += float(r['units_per_step'] or 0)
            g[0] += float(r['units_per_step'] or 0) * float(r['flops_per_unit'] or 0); g[1] += float(r['bytes_per_step'] or 0); g[2] += int(r['stages'] or 0)
        for (box, g), v in sorted(mine.items()):
            w = work.setdefault(box, {})
            k = 3 if g in ('lj', 'charge') else 0
            if g in w: checks.append((box, g, v[k] / w[g][k] if w[g][k] else float('nan')))
            else: w[g] = v
    return {b: {'flops': sum(v[0] for v in w.values()), 'bytes': sum(v[1] for v in w.values()), 'stages': max(v[2] for v in w.values()),
                'parts': {g: v[0] for g, v in w.items()}} for b, w in work.items()}, checks


def stock_of(v):
    """(us per step, clean?) of a stock entry"""
    legs = [x for x in (v or {}).get('us_per_step_legs', []) if x is not None]
    t = (v or {}).get('us_per_step_med')
    ok = bool(legs) and min(legs) > 0 and max(legs) <= (1 + CLEAN) * min(legs)
    return (t if t and t > 0 else None), ok


def metrics(card, t_step, f_mhz, watt, dt_ps, w, l2_mb=None):
    """all numbers of section 5 that need only this card; t_step in us"""
    g = GPUS[card]; rate = 86400e6 / t_step * dt_ps / 1000                                    # ns/day
    tflops = 2 * g['cores'] * f_mhz * 1e6 / 1e12
    limit = {'FP32': w['flops'] / (tflops * 1e12) * 1e6, 'DRAM': w['bytes'] / (g['bw'] * 1e9) * 1e6, 'launch': w['stages'] * g['launch']}
    top = max(limit, key=limit.get); roof = limit[top]
    fits = None if l2_mb is None else l2_mb <= g['l2']
    soft = {k: v for k, v in limit.items() if not (k == 'DRAM' and fits)}; top2 = max(soft, key=soft.get)
    return {'t_step_us': t_step, 'ns_per_day': rate, 'f_sust_mhz': f_mhz, 'p_sust_w': watt, 'tflops_sust': tflops, 'nsd_per_tflops': rate / tflops,
            'pct_fp32': 100 * limit['FP32'] / t_step, 'nsd_per_tbs': rate / (g['bw'] / 1000), 'pct_dram': 100 * limit['DRAM'] / t_step,
            'limits_us': limit, 't_roof_us': roof, 'roof_by': top, 'eta_roof': roof / t_step, 'fits_l2': fits,
            'lists_mb': l2_mb, 'pct_lists': None if fits is not False else 100 * l2_mb * 1e6 / (g['bw'] * 1e9) * 1e6 / t_step, 't_roof_l2_us': soft[top2], 'roof_l2_by': top2, 'eta_l2': soft[top2] / t_step,
            'nsd_per_w': rate / watt if watt else None, 'nsd_per_w_tdp': rate / g['tdp'], 'nsd_per_usd_h': rate / g['usd'] if g['usd'] else None}


def score(bench, work, steps=None, lists=None, telemetry=None, engine=None):
    """bench: list of dicts (content of the benchmark files). Returns rows, one per card and box."""
    rows, stock_ref = [], {}
    for d in bench:
        site, card = d['site'], card_of(d['gpu'])
        for r in d['rows']:
            V = r['variants']; e = engine or next(k for k in ('v78', 'v77') if k in V); v = V.get(e)
            if not v: continue
            if r['id'] not in work: sys.exit('no work count for box %s: add it to a --work file (count_work.py)' % r['id'])
            t, src = v.get('md_graph_us_per_step_med'), 'steps alone'
            if t is None: t = (steps or {}).get(site, {}).get(r['id'])
            if t is None: t, src = v['us_per_step_med'], 'whole run'
            tel = (telemetry or {}).get(site, {}); tel = tel.get(r['id'], tel.get('*', {}))
            f, fs = tel.get('f_sust_mhz'), tel.get('source', 'telemetry file')
            if f is None: f, fs = v.get('sm_mhz_sust'), 'under load'
            if f is None: f, fs = v.get('sm_mhz_med'), 'whole short run'
            p = tel.get('p_sust_w') or v.get('power_w_sust')
            if not t or t <= 0 or not f: sys.exit('no usable time or clock: %s %s' % (site, r['id']))
            m = metrics(card, t, f, p, r['dt_ps'], work[r['id']], (lists or {}).get(r['id']))
            st, ok = stock_of(V.get('stock')); m.update(site=site, card=card, box=r['id'], engine=e, time_source=src, clock_source=fs, dt_ps=r['dt_ps'])
            m['stock_us'] = st; m['stock_clean'] = ok; m['s_raw'] = st / t if ok else None
            if card == REF and st: stock_ref[r['id']] = (86400e6 / st * r['dt_ps'] / 1000, ok)
            rows.append(m)
    ref = {m['box']: m for m in rows if m['card'] == REF}
    for m in rows:
        o = ref.get(m['box']); s = stock_ref.get(m['box'])
        for k, roof in (('', 't_roof_us'), ('_l2', 't_roof_l2_us')):
            m['c_hw' + k] = o[roof] / m[roof] if o else None                                   # R_roof(card) / R_roof(RTX 4080)
            m['s_norm' + k] = m['ns_per_day'] / s[0] / m['c_hw' + k] if o and s else None
            m['vs_ref' + k] = m['ns_per_day'] / o['ns_per_day'] / m['c_hw' + k] if o else None  # same ranking, without any stock run
        m['tflops_vs_ref'] = m['nsd_per_tflops'] / o['nsd_per_tflops'] if o else None
        m['stock_ref_clean'] = s[1] if s else None
    return rows


def num(x, d=1, unit=''): return 'n/a' if x is None else '{:,.{}f}{}'.format(x, d, unit)


def table(head, lines):
    return '\n'.join(['| ' + ' | '.join(head) + ' |', '|---|' + '---:|' * (len(head) - 1)] + ['| ' + ' | '.join(l) + ' |' for l in lines])


def markdown(rows, work):
    cards = [c for c in GPUS if any(m['card'] == c for m in rows)]; boxes = []
    for m in rows:
        if m['box'] not in boxes: boxes.append(m['box'])
    at = {(m['card'], m['box']): m for m in rows}; med = lambda c, k: statistics.median([m[k] for m in rows if m['card'] == c and m[k] is not None] or [float('nan')])

    def span(c, k, d=0):
        v = ['{:,.{}f}'.format(f([m[k] for m in rows if m['card'] == c]), d) for f in (min, max)]; return v[0] if v[0] == v[1] else ' to '.join(v)

    engines = sorted({m['engine'] for m in rows}); src = sorted({(m['card'], m['time_source'], m['clock_source']) for m in rows}, key=lambda s: cards.index(s[0]))
    out = ['Engine: %s, %d rows. Where the numbers come from:' % (' and '.join(engines), len(rows)), ''] + ['- %s: time from the %s; clock: %s' % s for s in src] + ['']
    out += ['### Table 1. Cards, medians over the %d boxes' % len(boxes), '',
           table(['Card', 'Clock (MHz)', 'TFLOPS', '% of FP32 peak', 'ns/day per TFLOPS, RTX 4080 = 1', '% of DRAM peak', 'η_roof', 'S_norm, RTX 4080 = 1', 'η with L2', 'S_norm with L2, RTX 4080 = 1'],
                 [[c, span(c, 'f_sust_mhz'), span(c, 'tflops_sust', 1), num(med(c, 'pct_fp32'), 1), num(med(c, 'tflops_vs_ref'), 2), num(med(c, 'pct_dram'), 1),
                   num(100 * med(c, 'eta_roof'), 1, ' %'), num(med(c, 'vs_ref'), 2), num(100 * med(c, 'eta_l2'), 1, ' %'), num(med(c, 'vs_ref_l2'), 2)] for c in cards]), '']
    out += ['### Table 2. All numbers of section 5, by box and card', '']
    lines = []
    for b in boxes:
        for c in cards:
            m = at.get((c, b))
            if not m: continue
            lines.append([b, c, num(m['t_step_us']), num(m['ns_per_day'], 0), num(m['f_sust_mhz'], 0), num(m['tflops_sust']), num(m['nsd_per_tflops'], 0), num(m['pct_fp32']), num(m['nsd_per_tbs'], 0),
                          num(m['pct_dram']), '%s %s' % (num(m['t_roof_us']), m['roof_by']), num(100 * m['eta_roof'], 0, ' %'), num(m['s_raw'], 1), num(m['s_norm'], 1) + ('' if m['stock_ref_clean'] else ' ~')])
    out += [table(['Box', 'Card', 't_step (µs)', 'ns/day', 'f_sust', 'TFLOPS', 'ns/d/TFLOPS', '% FP32', 'ns/d/(TB/s)', '% DRAM', 't_roof (µs), limit', 'η_roof', 'S_raw', 'S_norm'], lines), '']
    out += ['### Table 3. η with the L2 cache taken into account', '',
            'The DRAM limit is left out where the lists and coordinates of the pair kernels fit into the L2 cache. In brackets: share of the step that these data need',
            'at the peak of the DRAM where they do not fit.', '',
            table(['Box', 'MB per step'] + cards, [[b, num(next(m['lists_mb'] for m in rows if m['box'] == b))] + ['n/a' if (c, b) not in at else '%s %s%s' % (
                num(100 * at[c, b]['eta_l2'], 0, ' %'), at[c, b]['roof_l2_by'], '' if at[c, b]['pct_lists'] is None else ' (%.0f %%)' % at[c, b]['pct_lists']) for c in cards] for b in boxes]), '']
    out += ['### Table 4. Energy and cost', '', 'Per watt under load where it was measured; otherwise a lower bound (≥) with the power limit of the card.', '',
            table(['Box'] + [c + s for c in cards for s in ([' (ns/day per W)'] + ([' (ns/day per $/h)'] if GPUS[c]['usd'] else []))],
                  [[b] + [x for c in cards for x in (['n/a'] * (2 if GPUS[c]['usd'] else 1) if (c, b) not in at else
                                                     ['%s at %.0f W' % (num(at[c, b]['nsd_per_w'], 0), at[c, b]['p_sust_w']) if at[c, b]['nsd_per_w'] else '≥ ' + num(at[c, b]['nsd_per_w_tdp'], 0)] + ([num(at[c, b]['nsd_per_usd_h'], 0)] if GPUS[c]['usd'] else []))] for b in boxes]), '']
    out += ['### Table 5. Useful work per MD step', '',
            table(['Box', 'MFLOP', 'LJ', 'charge pairs', 'mesh or direct sum', 'rest', 'MB', 'stages'],
                  [[b, num(work[b]['flops'] / 1e6), num(work[b]['parts'].get('lj', 0) / 1e6), num(work[b]['parts'].get('charge', 0) / 1e6), num((work[b]['parts'].get('mesh', 0) + work[b]['parts'].get('direct', 0)) / 1e6),
                    num(sum(v for k, v in work[b]['parts'].items() if k not in ('lj', 'charge', 'mesh', 'direct')) / 1e6), num(work[b]['bytes'] / 1e6), str(work[b]['stages'])] for b in boxes]), '']
    return '\n'.join(out)


def read_steps(path, engine):
    """first number of the engine's column in the table of bench_steps.py"""
    head, t = None, {}
    for l in open(path):
        c = [x.strip() for x in l.strip().strip('|').split('|')]
        if len(c) > 2 and head is None and not c[0].startswith('W'): head = c
        elif len(c) > 2 and c[0].startswith('W'):
            i = next(k for k, h in enumerate(head) if k and engine.replace('_', '.') in h.lower().replace('_', '.')); t[c[0]] = float(re.match(r'[0-9.]+', c[i]).group(0))
    if not t: sys.exit('no step times in ' + path)
    return t


def selftest():
    """numbers worked out by hand: 1 TFLOP-second style values, so every formula shows"""
    w = {'X': {'flops': 48.6400e6, 'bytes': 7.168e6, 'stages': 3, 'parts': {'lj': 48.64e6}}}
    d4080 = dict(site='a', gpu='NVIDIA GeForce RTX 4080, 1', rows=[dict(id='X', dt_ps=0.02, variants=dict(
        v77=dict(us_per_step_med=50.0, sm_mhz_med=2500.0, power_w_med=45), stock=dict(us_per_step_med=500.0, us_per_step_legs=[490.0, 510.0])))])
    ada = dict(site='b', gpu='NVIDIA RTX 4000 SFF Ada Generation, 1', rows=[dict(id='X', dt_ps=0.02, variants=dict(
        v77=dict(us_per_step_med=99.0, md_graph_us_per_step_med=100.0, sm_mhz_med=1500.0, sm_mhz_sust=2000.0, power_w_sust=64.0), stock=dict(us_per_step_med=300.0, us_per_step_legs=[-1.0, 601.0])))])
    a, b = score([d4080, ada], w, lists={'X': 20.0})
    n = [0, 0]
    def is_(name, got, want):
        ok = got == want if want is None or isinstance(want, (str, bool)) else got is not None and abs(got - want) <= 1e-9 * abs(want); n[ok] += 1
        if not ok: print('FAIL %s: %r, expected %r' % (name, got, want))
    is_('rate', a['ns_per_day'], 34560.0); is_('TFLOPS', a['tflops_sust'], 48.64); is_('ns/day per TFLOPS', a['nsd_per_tflops'], 34560 / 48.64); is_('% FP32', a['pct_fp32'], 2.0)
    is_('% DRAM', a['pct_dram'], 20.0); is_('t_roof', a['t_roof_us'], 10.0); is_('limit', a['roof_by'], 'DRAM'); is_('eta', a['eta_roof'], 0.2); is_('ns/day per TB/s', a['nsd_per_tbs'], 34560 / 0.7168)
    is_('L2 limit', a['roof_l2_by'], 'launch'); is_('eta with L2', a['eta_l2'], 3.3 / 50); is_('S_raw', a['s_raw'], 10.0); is_('S_norm of the reference', a['s_norm'], 10.0)
    is_('old power is not used', a['nsd_per_w'], None); is_('power limit', a['nsd_per_w_tdp'], 108.0)
    is_('time of the steps wins', b['t_step_us'], 100.0); is_('clock under load wins', b['f_sust_mhz'], 2000.0); is_('power under load', b['nsd_per_w'], 17280 / 64.0); is_('unclean stock', b['s_raw'], None)
    is_('Ada t_roof', b['t_roof_us'], 25.6); is_('C_hw', b['c_hw'], 10 / 25.6); is_('S_norm', b['s_norm'], 17280 / 3456 * 2.56); is_('S_norm ratio = eta ratio', b['s_norm'] / a['s_norm'], b['eta_roof'] / a['eta_roof'])
    is_('same with L2', b['s_norm_l2'] / a['s_norm_l2'], b['eta_l2'] / a['eta_l2'])
    x = score([d4080], w, steps={'a': {'X': 40.0}}, telemetry={'a': {'*': {'f_sust_mhz': 2800, 'p_sust_w': 100, 'source': 't'}}})[0]
    is_('steps file', x['t_step_us'], 40.0); is_('telemetry file, clock', x['f_sust_mhz'], 2800); is_('telemetry file, power', x['nsd_per_w'], 432.0); is_('no list file', x['fits_l2'], None)
    is_('card names', ' '.join(card_of(t) for t in ('NVIDIA GeForce RTX 4070 Ti SUPER', 'NVIDIA GeForce RTX 4070 Ti', 'Tesla V100-SXM2-32GB')), 'RTX 4070 Ti SUPER RTX 4070 Ti V100 SXM2')
    with tempfile.TemporaryDirectory() as t:
        for k, (u, i) in enumerate(((10, 'lj_rf_pairs'), (11, 'lj_rf_pairs'))):
            open(os.path.join(t, '%d.csv' % k), 'w').write('system,item,units_per_step,flops_per_unit,bytes_per_step,stages,note\nX,%s,%d,2,5,1,"a, b"\n' % (i, u))
        W, C = read_work([os.path.join(t, '0.csv'), os.path.join(t, '1.csv')]); is_('first count wins', W['X']['flops'], 20.0); is_('second count is a check', C[0][2], 1.1)
    markdown([a, b], w)
    print('self-test: %d of %d OK' % (n[1], sum(n))); return n[0] == 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--bench', nargs='+'); p.add_argument('--work', nargs='+'); p.add_argument('--steps', nargs='*', default=[]); p.add_argument('--lists'); p.add_argument('--telemetry')
    p.add_argument('--engine'); p.add_argument('--out-md'); p.add_argument('--out-json'); p.add_argument('--selftest', action='store_true'); a = p.parse_args()
    if a.selftest: sys.exit(0 if selftest() else 1)
    if not a.bench or not a.work: p.error('--bench and --work are needed')
    bench = [json.load(open(f)) for f in a.bench]; work, checks = read_work(a.work)
    steps = {s.split('=', 1)[0]: read_steps(s.split('=', 1)[1], a.engine or 'v77') for s in a.steps}
    lists = {r['system']: float(r['sum_MB']) for r in csv.DictReader(open(a.lists))} if a.lists else None
    rows = score(bench, work, steps, lists, json.load(open(a.telemetry)) if a.telemetry else None, a.engine)
    text = markdown(rows, work); bad = [c for c in checks if not 0.8 <= c[2] <= 1.25]
    if a.out_json: json.dump({'gpus': GPUS, 'reference': REF, 'work': work, 'second_counts': checks, 'rows': rows}, open(a.out_json, 'w'), indent=1)
    if a.out_md:                                                                            # text above the marker line is kept
        old = open(a.out_md).read() if os.path.exists(a.out_md) else ''; open(a.out_md, 'w').write((old.split(MARK)[0] + MARK + '\n\n' if MARK in old else '') + text)
    else: print(text)
    print('%d rows, %d cards, %d boxes; %d work items counted twice, %d differ by more than 25 %%%s' % (
        len(rows), len({m['card'] for m in rows}), len({m['box'] for m in rows}), len(checks), len(bad), ''.join('\n  %s %s: %.2f' % c for c in bad)), file=sys.stderr)


main()
