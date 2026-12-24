#!/usr/bin/env python3
"""gpu_roofline_scorecard.py: how much of each GPU does the engine use? (SPEC-08, section 5)

  gpu_roofline_scorecard.py --bench bench_*.json --work work_atlas.csv work_solis.csv work_kira.csv
                            [--steps local_4080=bench_local_4080_steps.txt] [--lists lists_atlas.csv]
                            [--telemetry telemetry.json] [--engine v78] [--before v77] [--stock SITE] [--out-md FILE] [--out-json FILE]
  gpu_roofline_scorecard.py --selftest

Reads files only, starts nothing, needs only the Python standard library (3.6 or newer).

--bench      files of v77_paired_bench.py or v78_paired_bench.py. A new card (e.g. a Vast RTX 4070 Ti SUPER) is one more file. A site may have
             several files, for example V78 and V77 in one and stock in another; of two runs of the same thing the newer one counts.
             Runs whose path_status is not OK (fallback, flags) are left out and named under the tables. If the rounds of a run (steps alone)
             differ by more than 10 %, the faster round counts, because a disturbance only makes a run slower. Such rows are marked.
--engine     what to score: V78 if a file contains it, otherwise V77.
--before     engine to compare with. Without this option V77, if V78 is scored and V77 is there. It is taken from the same file as V78 if possible.
--stock      site whose stock runs are the reference of S_norm, on any card (default: the RTX 4080). A file with stock alone is enough.
             S_raw compares with stock on the same kind of card: from the same site, or from a site of that card that ran stock alone.
--work       useful work per MD step (rules: inputs/COUNTING_RULES.txt). If two files count the same thing, the first one wins and the
             second one is used as a check. t_roof belongs to card and box (SPEC-08), so V77 and V78 are measured with the same work.
--steps      SITE=FILE, times of the steps alone for benchmark files that do not hold them (old format).
--lists      memory that the pair kernels touch per step (column sum_MB), for the question whether a box fits into the L2 cache.
--telemetry  {"SITE": {"BOX or *": {"f_sust_mhz": 1, "p_sust_w": 1, "source": "text"}}}, used where the benchmark file has no values under load.
"""
import argparse, csv, json, math, os, re, statistics, sys, tempfile

# cores: FP32 units. bw: GB/s of the DRAM. l2: MB. tdp: W. launch: us, the shortest kernel plus the pause before the next one, from traces
# (RTX 4080: V77; Ada, A4500, V100, A100 40 GB, H100 SXM: V76.1b; the cards in NO_TRACE: value of a card of the same generation, not measured).
# usd: per hour, Vast, December 2026.
GPUS = {
    'RTX 4000 SFF Ada': dict(match=r'RTX 4000 SFF Ada', sm=48, cores=6144, bw=280.0, l2=48.0, tdp=70, launch=1.2, usd=None),
    'RTX A4500': dict(match=r'RTX A4500', sm=56, cores=7168, bw=640.0, l2=6.0, tdp=200, launch=1.2, usd=None),
    'RTX 4070 Ti': dict(match=r'RTX 4070 Ti(?! SUPER)', sm=60, cores=7680, bw=504.0, l2=48.0, tdp=285, launch=1.1, usd=0.185),
    'RTX 4070 Ti SUPER': dict(match=r'RTX 4070 Ti SUPER', sm=66, cores=8448, bw=672.0, l2=48.0, tdp=285, launch=1.1, usd=0.19),
    'RTX 4080': dict(match=r'RTX 4080(?! SUPER)', sm=76, cores=9728, bw=716.8, l2=64.0, tdp=320, launch=1.1, usd=0.22),    # price of an RTX 4080 SUPER
    'RTX 4080 SUPER': dict(match=r'RTX 4080 SUPER', sm=80, cores=10240, bw=736.0, l2=64.0, tdp=320, launch=1.1, usd=0.22),
    'V100 SXM2': dict(match=r'V100-SXM2', sm=80, cores=5120, bw=900.0, l2=6.0, tdp=300, launch=2.9, usd=None),
    'A100 SXM4 40GB': dict(match=r'A100-SXM4-40GB', sm=108, cores=6912, bw=1555.0, l2=40.0, tdp=400, launch=1.8, usd=None),
    'A100 SXM4 80GB': dict(match=r'A100-SXM4-80GB', sm=108, cores=6912, bw=2039.0, l2=40.0, tdp=400, launch=1.8, usd=None),
    'H100 SXM5': dict(match=r'H100 80GB HBM3', sm=132, cores=16896, bw=3352.0, l2=50.0, tdp=700, launch=1.3, usd=None),
    'H100 PCIe': dict(match=r'H100 PCIe', sm=114, cores=14592, bw=2000.0, l2=50.0, tdp=350, launch=1.3, usd=None),
}
NO_TRACE = ('RTX 4070 Ti', 'RTX 4070 Ti SUPER', 'RTX 4080 SUPER', 'A100 SXM4 80GB', 'H100 PCIe')    # launch time not measured
REF = 'RTX 4080'
MARK = '<!-- tables written by gpu_roofline_scorecard.py, do not edit below -->'
CLEAN = 0.10            # stock counts as clean if there are two or more rounds, all positive, that differ by at most 10 %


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
    ok = len(legs) > 1 and min(legs) > 0 and max(legs) <= (1 + CLEAN) * min(legs)
    return (t if t and t > 0 else None), ok


def steps_of(v):
    """(us per step of the steps alone, rounds if they differ too much and the faster one was taken)"""
    legs = [x for x in v.get('md_graph_us_per_step_legs') or [] if x is not None and x > 0]
    return (min(legs), legs) if len(legs) > 1 and max(legs) > (1 + CLEAN) * min(legs) else (v.get('md_graph_us_per_step_med'), None)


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


def merge(bench):
    """Any number of files per site. Returns {site: card} and {(site, box): (dt_ps, {variant: [(time, file number, entry), ...], oldest first})}"""
    cards, boxes = {}, {}
    for k, d in enumerate(bench):
        site, card = d['site'], card_of(d['gpu'])
        if cards.setdefault(site, card) != card: sys.exit('two cards at %s: %s and %s; please give one of them another site name' % (site, cards[site], card))
        for r in d['rows']:
            b = boxes.setdefault((site, r['id']), (r['dt_ps'], {}))
            if b[0] != r['dt_ps']: sys.exit('two time steps at %s for %s' % (site, r['id']))
            for v, e in r['variants'].items(): b[1].setdefault(v, []).append((d.get('timestamp_utc') or '', k, e))
    for b in boxes.values():
        for l in b[1].values(): l.sort(key=lambda x: x[:2])
    return cards, boxes


def method(v):
    """how the engine handled the charges in this run"""
    hit = re.findall(r'\btier=(\w+)', ' '.join(str(m.get(k) or '') for m in v.get('leg_metas') or [] for k in ('path_line', 'path_end')))
    return ' and '.join(sorted({{'spme': 'mesh', 'direct': 'direct sum', 'none': 'none'}.get(h, h) for h in hit})) or '?'


def score(bench, work, steps=None, lists=None, telemetry=None, engine=None, before=None, stock=None, steps_engine='v77'):
    """bench: list of dicts (content of the benchmark files). Returns the rows (one per site and box), the pairs before/after and what was left out."""
    cards, boxes = merge(bench)
    runs = {s for (s, _), (_, V) in boxes.items() if set(V) - {'stock'}}                       # sites that ran more than stock
    names = {s: c if s in runs and sum(cards[x] == c for x in runs) == 1 else '%s (%s)' % (c, s) for s, c in cards.items()}
    e = engine or next((k for k in ('v78', 'v77') if any(k in v for _, v in boxes.values())), None)
    if e is None: sys.exit('no V77 or V78 in the benchmark files')
    if before is None and e == 'v78': before = 'v77'
    if stock and stock not in cards: sys.exit('no site %s in the benchmark files, there are: %s' % (stock, ', '.join(cards)))
    left = []

    def usable(site, box, name, v):
        ok = str(v.get('path_status', 'OK')).startswith('OK')
        if not ok and (site, box, name, v['path_status']) not in left: left.append((site, box, name, v['path_status']))
        return ok

    def alone(site, box, name, v):                                                             # us per step without start and end of the run
        t = steps_of(v)[0]
        return t if t is not None or name != steps_engine else (steps or {}).get(site, {}).get(box)

    def stock_near(site, box):                                                                 # stock on the same kind of card: (us per step, clean?, site)
        for s in [site] + sorted(s for s in cards if cards[s] == cards[site] and s not in runs):
            V = boxes.get((s, box), (0, {}))[1]
            if 'stock' in V: return stock_of(V['stock'][-1][2]) + (s,)
        return None, False, None

    def row(site, box, dt, name, v, t, src):
        if box not in work: sys.exit('no work count for box %s: add it to a --work file (count_work.py)' % box)
        tel = (telemetry or {}).get(site, {}); tel = tel.get(box, tel.get('*', {})); load = v if v.get('steady_state_ok', True) else {}
        f, fs = load.get('sm_mhz_sust'), 'under load'
        if f is None: f, fs = tel.get('f_sust_mhz'), tel.get('source', 'telemetry file')
        if f is None: f, fs = v.get('sm_mhz_med'), 'whole short run'
        if not t or t <= 0 or not f: sys.exit('no usable time or clock: %s %s %s' % (site, box, name))
        m = metrics(cards[site], t, f, load.get('power_w_sust') or tel.get('p_sust_w'), dt, work[box], (lists or {}).get(box))
        m.update(site=site, card=cards[site], name=names[site], box=box, engine=name, time_source=src, clock_source=fs, dt_ps=dt); return m

    rows, pairs = [], []
    for (site, box), (dt, V) in boxes.items():
        if e not in V: continue
        _, k, v = V[e][-1]; st, ok, where = stock_near(site, box)
        if not usable(site, box, e, v): continue
        t = alone(site, box, e, v); m = row(site, box, dt, e, v, v['us_per_step_med'] if t is None else t, 'whole run' if t is None else 'steps alone')
        m['stock_us'] = st; m['stock_clean'] = ok; m['stock_site'] = where; m['s_raw'] = st / m['t_step_us'] if ok else None; rows.append(m)
        if not before or before not in V: continue
        _, k0, v0 = ([x for x in V[before] if x[1] == k] or V[before])[-1]                     # same job, same card if possible
        if not usable(site, box, before, v0): continue
        t0 = alone(site, box, before, v0); src = 'whole run' if t is None or t0 is None else 'steps alone'   # the same kind of time for both
        old, new = [row(site, box, dt, n, x, x['us_per_step_med'] if src == 'whole run' else y, src) for n, x, y in ((before, v0, t0), (e, v, t))]
        for x in (old, new): x['s_raw'] = st / x['t_step_us'] if ok else None
        cut = [(n, steps_of(x)[1]) for n, x in ((before, v0), (e, v)) if src != 'whole run' and steps_of(x)[1]]
        g0, g1 = [x.get('us_per_step_legs' if src == 'whole run' else 'md_graph_us_per_step_legs') or [] for x in (v0, v)]
        q = [a / b for a, b in zip(g0, g1) if a > 0 and b > 0] if k0 == k and len(g0) == len(g1) else []
        pairs.append(dict(site=site, name=names[site], box=box, before=old, after=new, speedup=old['t_step_us'] / new['t_step_us'], spread=(max(q) - min(q)) / 2 if len(q) > 1 and not cut else None,
                          faster_round=cut, same_file=k0 == k, time_source=src, method_before=method(v0), method_after=method(v)))
    ref = {}                                                                                   # rows of the RTX 4080
    for m in rows:
        if m['card'] == REF: ref.setdefault(m['box'], m)
    at = {(m['site'], m['box']): m for m in rows}; stock_ref = {}
    for (site, box), (dt, V) in boxes.items():                                                 # stock reference: rate, clean?, roof of the card on which it ran
        st, ok = stock_of(V['stock'][-1][2] if 'stock' in V else None)
        if not st or box not in work or (site != stock if stock else cards[site] != REF): continue
        v = V['stock'][-1][2]; f = (v.get('sm_mhz_sust') if v.get('steady_state_ok', True) else None) or v.get('sm_mhz_med')
        o = at.get((site, box)) or (metrics(cards[site], st, f, None, dt, work[box], (lists or {}).get(box)) if f else None)
        if o: stock_ref[box] = dict(rate=86400e6 / st * dt / 1000, clean=ok, t_roof_us=o['t_roof_us'], t_roof_l2_us=o['t_roof_l2_us'])
    for m in rows + [p[k] for p in pairs for k in ('before', 'after')]:
        o = ref.get(m['box']); s = stock_ref.get(m['box'])
        for k, roof in (('', 't_roof_us'), ('_l2', 't_roof_l2_us')):
            m['c_hw' + k] = o[roof] / m[roof] if o else None                                   # R_roof(card) / R_roof(RTX 4080)
            m['s_norm' + k] = m['ns_per_day'] / s['rate'] / (s[roof] / m[roof]) if s else None
            m['vs_ref' + k] = m['ns_per_day'] / o['ns_per_day'] / m['c_hw' + k] if o else None  # same ranking, without any stock run
        m['tflops_vs_ref'] = m['nsd_per_tflops'] / o['nsd_per_tflops'] if o else None
        m['stock_ref_clean'] = s['clean'] if s else None
    return rows, pairs, left, dict(site=stock, name=names[stock], boxes=len(stock_ref), clean=sum(s['clean'] for s in stock_ref.values())) if stock else None


def num(x, d=1, unit=''): return 'n/a' if x is None else '{:,.{}f}{}'.format(x, d, unit)


def table(head, lines):
    return '\n'.join(['| ' + ' | '.join(head) + ' |', '|---|' + '---:|' * (len(head) - 1)] + ['| ' + ' | '.join(l) + ' |' for l in lines])


def before_after(pairs, cards):
    old, new = [pairs[0][k]['engine'].upper().replace('_', '.') for k in ('before', 'after')]; to = lambda a, b: '%s → %s' % (a, b)

    def change(ps, k, d=1, unit='', f=1.0):                                                     # medians over the boxes that have both values
        v = [(p['before'][k], p['after'][k]) for p in ps if p['before'][k] is not None and p['after'][k] is not None]
        return to(*['{:,.{}f}'.format(f * statistics.median(x), d) for x in zip(*v)]) + unit + ('' if len(v) == len(ps) else ' (%d boxes)' % len(v)) if v else 'n/a'
    cols = (('nsd_per_tflops', 0, '', 1), ('pct_fp32', 1, ' %', 1), ('pct_dram', 1, ' %', 1), ('eta_roof', 1, ' %', 100), ('s_raw', 1, '', 1), ('s_norm', 1, '', 1), ('nsd_per_w', 0, '', 1))
    head = ['ns/day per TFLOPS', 'FP32 peak', 'DRAM peak', 'η_roof', 'S_raw', 'S_norm', 'ns/day per W']; lines = []
    for c in cards:
        ps = [p for p in pairs if p['name'] == c]; s = [p['speedup'] for p in ps]
        if s: lines.append([c, str(len(s)), '%.3f' % math.exp(statistics.mean(math.log(x) for x in s)), '%.2f to %.2f' % (min(s), max(s))] + [change(ps, *x) for x in cols])
    out = ['### Before and after 1. %s against %s, by card' % (new, old), '', 'Medians over the boxes; the speedup is the geometric mean. Both versions are measured with the same work, because `t_roof` depends only on card and box (SPEC-08).', '',
           table(['Card', 'Boxes', 'Speedup', 'Range'] + head, lines), '', '### Before and after 2. By box and card', '',
           '±: half the difference between the rounds. S_raw: times stock on the same kind of card, n/a without a clean stock run. S_norm with ~: the stock value is not clean.', '']
    lines = []; order = {b: i for i, b in enumerate(dict.fromkeys(p['box'] for p in pairs))}
    for p in sorted(pairs, key=lambda p: (order[p['box']], cards.index(p['name']))):
        mark = ('' if p['same_file'] else ' ¹') + ('' if p['time_source'] == 'steps alone' else ' ²') + (' ³' if p['faster_round'] else '')
        lines.append([p['box'], p['name'], to(num(p['before']['t_step_us'], 2), num(p['after']['t_step_us'], 2)), '%.3f%s%s' % (p['speedup'], '' if p['spread'] is None else ' ± %.3f' % p['spread'], mark)]
                     + [change([p], *x) + (' ~' if x[0] == 's_norm' and p['after']['s_norm'] is not None and not p['after']['stock_ref_clean'] else '') for x in cols]
                     + [p['method_after'] if p['method_after'] == p['method_before'] else to(p['method_before'], p['method_after'])])
    out += [table(['Box', 'Card', 't_step (µs)', 'Speedup'] + head + ['Charges'], lines), '']
    if any(not p['same_file'] for p in pairs): out += ['¹ %s is from another job, so the two runs are not a pair.' % old, '']
    if any(p['time_source'] != 'steps alone' for p in pairs): out += ['² Time of the whole run, because one version has no time of the steps alone.', '']
    cut = ['%s on %s: %s %s µs' % (p['box'], p['name'], n.upper(), ' and '.join('%.1f' % x for x in legs)) for p in pairs for n, legs in p['faster_round']]
    if cut: out += ['³ The rounds differ by more than %.0f %%, so the faster one counts: %s.' % (100 * CLEAN, '; '.join(cut)) + ' Clock and power still come from both rounds.', '']
    other = list(dict.fromkeys(p['box'] for p in pairs if p['method_after'] != p['method_before']))
    if other: out += ['%s handles the charges with another method in %s. Their useful work is still counted with the method of %s.' % (new, ', '.join(other), old), '']
    return out


def markdown(rows, work, pairs=(), left=(), stock=None):
    of = {m['name']: m['card'] for m in rows}; cards = sorted(of, key=lambda n: list(GPUS).index(of[n])); boxes = []
    for m in rows:
        if m['box'] not in boxes: boxes.append(m['box'])
    at = {(m['name'], m['box']): m for m in rows}; med = lambda c, k: statistics.median([m[k] for m in rows if m['name'] == c and m[k] is not None] or [float('nan')])

    def span(c, k, d=0):
        v = ['{:,.{}f}'.format(f([m[k] for m in rows if m['name'] == c]), d) for f in (min, max)]; return v[0] if v[0] == v[1] else ' to '.join(v)

    engines = sorted({m['engine'] for m in rows}); src = sorted({(m['name'], m['time_source'], m['clock_source']) for m in rows}, key=lambda s: (cards.index(s[0]), s))
    out = ['Engine: %s, %d rows. Where the numbers come from:' % (' and '.join(engines), len(rows)), ''] + ['- %s: time from the %s; clock: %s' % s for s in src] + ['']
    guess = ['%s (%d of %d boxes)' % (c, sum(m['roof_by'] == 'launch' for m in rows if m['name'] == c), sum(m['name'] == c for m in rows)) for c in cards if any(m['name'] == c and m['card'] in NO_TRACE for m in rows)]
    if guess: out += ['Launch time not measured, taken from a similar card: %s. In these boxes launches set the limit, so `η_roof` and `S_norm` are estimates there.' % ', '.join(guess), '']
    far = sorted({(m['name'], m['stock_site']) for m in rows if m.get('stock_site') not in (None, m['site'])})
    if far: out += ['Stock for S_raw comes from another job on the same kind of card: %s.' % ', '.join('%s from %s' % x for x in far), '']
    if stock: out += ['Stock reference of S_norm: %s, %d boxes, %d of them clean.' % (stock['name'], stock['boxes'], stock['clean']), '']
    if left: out += ['Left out, because the run was not clean:', ''] + ['- %s, %s, %s: %s' % x for x in left] + ['']
    if pairs: out += before_after(pairs, cards)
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
            table(['Box'] + [c + s for c in cards for s in ([' (ns/day per W)'] + ([' (ns/day per $/h)'] if GPUS[of[c]]['usd'] else []))],
                  [[b] + [x for c in cards for x in (['n/a'] * (2 if GPUS[of[c]]['usd'] else 1) if (c, b) not in at else
                                                     ['%s at %.0f W' % (num(at[c, b]['nsd_per_w'], 0), at[c, b]['p_sust_w']) if at[c, b]['nsd_per_w'] else '≥ ' + num(at[c, b]['nsd_per_w_tdp'], 0)] + ([num(at[c, b]['nsd_per_usd_h'], 0)] if GPUS[of[c]]['usd'] else []))] for b in boxes]), '']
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
    (a, b), pairs, left, _ = score([d4080, ada], w, lists={'X': 20.0})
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
    x = score([d4080], w, steps={'a': {'X': 40.0}}, telemetry={'a': {'*': {'f_sust_mhz': 2800, 'p_sust_w': 100, 'source': 't'}}})[0][0]
    is_('steps file', x['t_step_us'], 40.0); is_('telemetry file, clock', x['f_sust_mhz'], 2800); is_('telemetry file, power', x['nsd_per_w'], 432.0); is_('no list file', x['fits_l2'], None)
    is_('card names', ' '.join(card_of(t) for t in ('NVIDIA GeForce RTX 4070 Ti SUPER', 'NVIDIA GeForce RTX 4070 Ti', 'Tesla V100-SXM2-32GB')), 'RTX 4070 Ti SUPER RTX 4070 Ti V100 SXM2')
    is_('names of data center cards', ', '.join(card_of(t) for t in ('NVIDIA A100-SXM4-40GB, 580.1, 8.0', 'NVIDIA A100-SXM4-80GB', 'NVIDIA H100 80GB HBM3', 'NVIDIA H100 PCIe')), 'A100 SXM4 40GB, A100 SXM4 80GB, H100 SXM5, H100 PCIe')
    is_('FP32 units per SM', {k: g['cores'] / g['sm'] for k, g in GPUS.items()} == {k: 64 if k[:4] in ('V100', 'A100') else 128 for k in GPUS}, True)
    is_('no V78, no comparison', len(pairs) + len(left), 0)
    # V77 and V78 in one file, stock alone on another card, a run with a fallback, a repeated run
    meta = lambda tier: [dict(path_line='GMX5X_PATH lj=shd tier=%s mesh=0x0x0' % tier, path_end='')]
    run = lambda t, legs, mhz, watt, tier, **k: dict(dict(md_graph_us_per_step_med=t, md_graph_us_per_step_legs=legs, us_per_step_med=t + 5, us_per_step_legs=[t + 5, t + 5], sm_mhz_sust=mhz, sm_mhz_med=mhz,
                                                         power_w_sust=watt, steady_state_ok=True, path_status='OK(4/4 0x0)', leg_metas=meta(tier)), **k)
    v77, v78 = run(50.0, [49.0, 51.0], 2500.0, 100.0, 'spme'), run(40.0, [40.0, 40.0], 2500.0, 120.0, 'direct')
    new = dict(site='a', gpu='NVIDIA GeForce RTX 4080, 1', timestamp_utc='2', rows=[dict(id='X', dt_ps=0.02, variants=dict(v78=v78, v77=v77)), dict(id='Y', dt_ps=0.02, variants=dict(v78=dict(v78, path_status='FALLBACK(4/4)'), v77=v77))])
    linux = dict(site='l', gpu='NVIDIA GeForce RTX 4080 SUPER, 1', timestamp_utc='2', rows=[dict(id='X', dt_ps=0.02, variants=dict(stock=dict(us_per_step_med=200.0, us_per_step_legs=[198.0, 202.0], sm_mhz_sust=2500.0, steady_state_ok=True)))])
    w['Y'] = w['X']; old = json.loads(json.dumps(new)); old['timestamp_utc'] = '1'; old['rows'][0]['variants']['v78']['md_graph_us_per_step_med'] = 1.0
    tel = {'a': {'*': {'f_sust_mhz': 1000, 'p_sust_w': 1, 'source': 't'}}}
    is_('launch time not measured', ['Launch time not measured' in markdown(score([dict(new, gpu=g)], w)[0], w) for g in (new['gpu'], 'NVIDIA H100 80GB HBM3', 'NVIDIA H100 PCIe')] == [False, False, True], True)
    rows, pairs, left, stock = score([new, linux, old], w, telemetry=tel, stock='l'); r, p = rows[0], pairs[0]
    is_('one row, one pair', (len(rows), len(pairs)) == (1, 1), True); is_('fallback is left out', left[0][3], 'FALLBACK(4/4)'); is_('V78 is scored', r['engine'], 'v78'); is_('newer run counts', r['t_step_us'], 40.0)
    is_('clock of the run wins over the file', r['f_sust_mhz'], 2500.0); is_('power of the run', r['nsd_per_w'], 360.0); is_('speedup', p['speedup'], 1.25); is_('spread of the rounds', p['spread'], 0.025)
    is_('eta before', p['before']['eta_roof'], 0.2); is_('eta after', p['after']['eta_roof'], 0.25); is_('same job', p['same_file'], True); is_('method before', p['method_before'], 'mesh'); is_('method after', p['method_after'], 'direct sum')
    is_('S_norm with stock on another card', r['s_norm'], 5 * 736 / 716.8); is_('S_norm before', p['before']['s_norm'], 4 * 736 / 716.8); is_('one round is not enough', stock_of(dict(us_per_step_med=9.0, us_per_step_legs=[9.0]))[1], False); is_('stock reference', '%(name)s %(boxes)d %(clean)d' % stock, 'RTX 4080 SUPER (l) 1 1')
    text = markdown(rows, w, pairs, left, stock); is_('tables', all(k in text for k in ('| X | RTX 4080 | 50.00 → 40.00 | 1.250 ± 0.025 |', 'mesh → direct sum', 'Y, v78: FALLBACK(4/4)')), True)
    only = json.loads(json.dumps(new)); [x['variants'].pop('v77') for x in only['rows']]; gone = json.loads(json.dumps(old)); gone['rows'][0]['variants']['v77'].pop('md_graph_us_per_step_med')
    p = score([only, gone], w)[1][0]; is_('V77 from another job', p['same_file'], False); is_('no spread then', p['spread'], None); is_('same kind of time', p['speedup'], 55 / 45)
    # one slow round; stock in a job of its own on the same kind of card
    slow = json.loads(json.dumps(new)); x = slow['rows'][0]['variants']['v77']; x['md_graph_us_per_step_legs'] = [70.0, 50.0]; x['md_graph_us_per_step_med'] = 60.0
    same = json.loads(json.dumps(linux)); same.update(site='s', gpu='NVIDIA GeForce RTX 4080, 1')
    rows, pairs, _, stock = score([slow, linux, same], w, stock='l'); p = pairs[0]; text = markdown(rows, w, pairs, (), stock)
    is_('faster round counts', p['speedup'], 1.25); is_('no spread for it', p['spread'], None); is_('it is marked', '| 1.250 ³ |' in text and '³ The rounds differ by more than 10 %, so the faster one counts: X on RTX 4080: V77 70.0 and 50.0 µs.' in text, True)
    is_('rounds within 10 %', steps_of(v77)[0], 50.0); is_('stock from the same kind of card', rows[0]['s_raw'], 5.0); is_('S_raw before', p['before']['s_raw'], 4.0); is_('its site', rows[0]['stock_site'], 's')
    part = json.loads(json.dumps(p)); part['before']['s_raw'] = None
    is_('median over some boxes', [x in '\n'.join(before_after(q, ['RTX 4080'])) for q in ([p, part], [p, p]) for x in ('| 4.0 → 5.0 (1 boxes) |', '| 4.0 → 5.0 |')] == [True, True, False, True], True)
    is_('its site is named', 'RTX 4080 from s.' in text, True); is_('other cards are no S_raw', score([slow, linux], w)[0][0]['s_raw'], None); is_('names', (rows[0]['name'], stock['name']) == ('RTX 4080', 'RTX 4080 SUPER (l)'), True)
    only['rows'][0]['variants']['v78']['steady_state_ok'] = False; is_('clock without load is not used', score([only], w, telemetry=tel)[0][0]['f_sust_mhz'], 1000)
    with tempfile.TemporaryDirectory() as t:
        for k, (u, i) in enumerate(((10, 'lj_rf_pairs'), (11, 'lj_rf_pairs'))):
            open(os.path.join(t, '%d.csv' % k), 'w').write('system,item,units_per_step,flops_per_unit,bytes_per_step,stages,note\nX,%s,%d,2,5,1,"a, b"\n' % (i, u))
        W, C = read_work([os.path.join(t, '0.csv'), os.path.join(t, '1.csv')]); is_('first count wins', W['X']['flops'], 20.0); is_('second count is a check', C[0][2], 1.1)
    markdown([a, b], w)
    print('self-test: %d of %d OK' % (n[1], sum(n))); return n[0] == 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--bench', nargs='+'); p.add_argument('--work', nargs='+'); p.add_argument('--steps', nargs='*', default=[]); p.add_argument('--lists'); p.add_argument('--telemetry')
    p.add_argument('--engine'); p.add_argument('--before'); p.add_argument('--stock', metavar='SITE'); p.add_argument('--out-md'); p.add_argument('--out-json'); p.add_argument('--selftest', action='store_true'); a = p.parse_args()
    if a.selftest: sys.exit(0 if selftest() else 1)
    if not a.bench or not a.work: p.error('--bench and --work are needed')
    bench = [json.load(open(f)) for f in a.bench]; work, checks = read_work(a.work)
    se = a.engine if a.engine and a.engine != 'v78' else 'v77'; steps = {s.split('=', 1)[0]: read_steps(s.split('=', 1)[1], se) for s in a.steps}   # V78's files hold these times
    lists = {r['system']: float(r['sum_MB']) for r in csv.DictReader(open(a.lists))} if a.lists else None
    rows, pairs, left, stock = score(bench, work, steps, lists, json.load(open(a.telemetry)) if a.telemetry else None, a.engine, a.before, a.stock, se)
    text = markdown(rows, work, pairs, left, stock); bad = [c for c in checks if not 0.8 <= c[2] <= 1.25]
    extra = {k: v for k, v in (('before_after', pairs), ('left_out', left), ('stock_reference', stock)) if v}
    if a.out_json: json.dump(dict({'gpus': GPUS, 'reference': REF, 'work': work, 'second_counts': checks, 'rows': rows}, **extra), open(a.out_json, 'w'), indent=1)
    if a.out_md:                                                                            # text above the marker line is kept
        old = open(a.out_md).read() if os.path.exists(a.out_md) else ''; open(a.out_md, 'w').write((old.split(MARK)[0] + MARK + '\n\n' if MARK in old else '') + text)
    else: print(text)
    print('%d rows, %d cards, %d boxes; %d work items counted twice, %d differ by more than 25 %%%s' % (
        len(rows), len({m['card'] for m in rows}), len({m['box'] for m in rows}), len(checks), len(bad), ''.join('\n  %s %s: %.2f' % c for c in bad)), file=sys.stderr)
    none = sorted({d['site'] for d in bench} - {m['site'] for m in rows} - {a.stock})
    if none: print('nothing scored for: %s (no run of %s there)' % (', '.join(none), rows[0]['engine'] if rows else 'this engine'), file=sys.stderr)
    at = sorted({d['site'] for d in bench for r in d['rows'] if 'stock' in r['variants']})
    if at and not any(m['stock_ref_clean'] is not None for m in rows): print('no S_norm: no stock on the %s, but at %s; choose it with --stock' % (REF, ', '.join(at)), file=sys.stderr)
    if pairs or left: print('%d pairs before and after, %d runs left out%s' % (len(pairs), len(left), ''.join('\n  %s %s %s: %s' % x for x in left)), file=sys.stderr)


main()
