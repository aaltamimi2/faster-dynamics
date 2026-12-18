#!/usr/bin/env python3
"""Run untimed matched System C ensembles and audit both PME controls independently."""
from __future__ import annotations
import argparse
from pathlib import Path
import re
import astra_c_confirm as conf
import astra_c_gate as gate
import astra_confirm
import astra_phase4
import verify_equiv as eq


def selection(version):
    base = conf.TREE / version / 'C'
    locked = eq.read_json(conf.TREE / 'stock-locked.json')
    stock = base.parent / 'stock-confirm.json'
    eq.require(eq.sha256(stock) == locked['confirm_sha256'][version], 'Changed stock selection')
    arms = eq.read_json(stock)
    winner = max(arms, key=lambda a: arms[a]['median_ns_day'])
    config = arms[winner]['config']
    eq.require(config == conf.selection()[version][winner], 'Unexpected benchmark flags')
    return base, 'locked-'+winner, config


def ensure(base, label, parent, flags, length, launch):
    pre = eq.load_run(base / parent / 'step0', 'step0')
    folder = base / label / 'thermo'
    if launch and not folder.exists():
        astra_phase4.check_build(pre)
        astra_confirm.perform('C',base.parent.name,label,flags,'thermo',1,length,0,
                              binary=Path(pre.meta['build']['gmx']))
    run = eq.load_run(folder,'thermo')
    eq.same_configuration(pre,run)
    eq.require(run.meta['nsteps'] == length and run.meta['resetstep'] == 0,
               'Incorrect thermodynamic measurement length')
    return run


def evaluate(version, length, tag, launch, comparisons):
    base, best, config = selection(version)
    modes = ['fixed', 'tuned'] + (['candidate'] if tag else [])
    eq.require(launch <= set(modes) and set(comparisons) <= {'thermo','structure','step0'}, 'Unsupported request')
    eq.require(not tag or re.fullmatch(r'c[0-9][a-zA-Z0-9_-]{0,32}',tag), 'Bad candidate name')
    parents = dict(fixed=gate.STOCK,tuned=best,candidate=tag)
    flags = dict(fixed=conf.GRID['gg00t8'],tuned=conf.GRID[config])
    labels = {mode:f'{parents[mode]}-{length}' for mode in modes}
    if 'candidate' in launch:
        pre = eq.load_run(base / tag / 'step0','step0')
        check = eq.compare('step0',base / gate.STOCK, base / tag)
        eq.require(check['ok'],'Complete step-zero validation before running an ensemble')
        flags['candidate'] = astra_phase4.command(pre.meta,True) + ['--pme','cpu','--no-tunepme']
    for mode in modes:
        if mode not in launch and not ({'thermo','structure'} & set(comparisons)):
            continue
        run = ensure(base,labels[mode],parents[mode],flags.get(mode),length,mode in launch)
        details = conf.pme_details(run.path)
        if mode=='fixed':
            eq.require(not details['last_tuning_step'] and run.meta['flags']['tunepme'] is False,
                       'Unexpected PME load balancing in fixed control')
        if mode=='tuned':
            eq.same_configuration(eq.load_run(base / best / 'time01','time'),run)
        if mode!='candidate':
            print(mode,labels[mode],details['pme'],details['last_tuning_step'],flush=True)
    pairs=[('fixed','tuned')]
    if tag:
        pairs.extend([('fixed','candidate'),('tuned','candidate')])
    failed=[]
    for metric in comparisons:
        for m,n in pairs:
            # Both controls evaluate the initial coordinates on the original grid.
            # The stock control pair is also preserved for the ensemble tests.
            if metric=='step0' and n!='candidate':
                continue
            paths=parents if metric=='step0' else labels
            a,b=base/paths[m],base/paths[n]
            report=eq.compare(metric,a,b)
            path=b/(metric+'-vs-'+m+('-locked' if metric=='structure' else '')+'.json')
            gate.save(path,report,True)
            print(metric,m,n,report['ok'],report[metric].get('failures',[]),flush=True)
            if not report['ok']:
                failed.append((metric,m,n))
    eq.require(not failed, f'Failed comparisons {failed}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--version',choices=conf.VERSIONS,default='main')
    p.add_argument('--steps',type=int,choices=(1000000,2500000),default=1000000)
    p.add_argument('--candidate')
    p.add_argument('--run',help='comma-separated subset of fixed,tuned,candidate')
    p.add_argument('--compare',help='comma-separated subset of step0,thermo,structure')
    a=p.parse_args()
    eq.require(eq.ROOT==Path('/workspace/gmx5x-lab') and (a.run or a.compare),'Specify a run or comparison on the assigned host')
    evaluate(a.version,a.steps,a.candidate,set(a.run.split(',')) if a.run else set(),
             a.compare.split(',') if a.compare else [])
