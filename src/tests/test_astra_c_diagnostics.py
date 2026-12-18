"""Synthetic tests for the supplemental C03 diagnostics. No mdrun invocations."""
from pathlib import Path
import sys
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import astra_c_contract as ops
import astra_c_distributions as dist
import astra_c_lambda as kick
import verify_equiv as eq


class DistributionTests(TestCase):
    def test_equal_weight_transport(self):
        same=dist.empirical([2.,2.,0.,1.],[1.,0.,2.,2.])
        self.assertEqual(same,dict(mean_delta=0.,W1=0.,CDF_sup=0.))
        x=dist.empirical([1,1,3,5],[1,2,2,2])
        self.assertEqual(x,dict(mean_delta=-.75,W1=1.25,CDF_sup=.5))
        self.assertEqual(dist.empirical([0,0],[1,1]),dict(mean_delta=1.,W1=1.,CDF_sup=1.))

    def test_bad_distributions(self):
        for a,b in (([],[]),([1],[1,2]),([np.nan],[3]),([[1]],[[1]]),([np.inf],[9]),(0,0)):
            with self.assertRaises(eq.Invalid):
                dist.empirical(a,b)
        for bad in ([1.],[],[np.nan,1],[[1,2]]):
            with self.assertRaises(eq.Invalid):
                dist.describe(bad)
        for bad in ([1,2,3,4],[1,np.inf,2]):
            with self.assertRaises(eq.Invalid):
                dist.drift(bad)

    def test_linear_quantiles(self):
        row=dist.describe([4.,0.,2.,6.])
        self.assertEqual((row["mean"],row["q25"],row["q50"],row["q75"]),(3.,1.5,3.,4.5))
        self.assertAlmostEqual(row["sample_sd"],(20./3.)**.5)

    def test_interval_and_ols_units(self):
        seq=np.arange(101)*dist.SP.atoms*.5
        np.testing.assert_array_equal(dist.intervals(seq),np.ones(100))
        for length in (41,101):
            for k in (2.,-1.5,0.):
                series=seq[:length]*k-8192.
                for _,s in dist.drift(series).items():
                    self.assertAlmostEqual(s,k)
        for obs in ([0,1,2,1,0],):
            y=dist.drift(np.array(obs)*dist.SP.atoms*.5)
            self.assertEqual(y,dict(ols=0.,first_half_ols=1.,second_half_ols=-1.,endpoint=0.))

    def test_39_measured_terms(self):
        self.assertEqual(len(dist.NAMES),39)
        self.assertFalse(set(dist.NAMES)&{"Coul_tot",dist.FIELD})
        self.assertEqual(len(dist.PAIRS_20),7)
        self.assertEqual(len(set(dist.PAIRS_20)),7)
        for name in ("Pres","Vir"):
            self.assertTrue(all(name+"-"+a+b in dist.NAMES for a in "XYZ" for b in "XYZ"))

    def test_pressure_identities(self):
        e={k:np.zeros(2) for k in dist.NAMES}
        e["Coul_tot"]=np.zeros(2)
        v=np.ones(2)
        e["Volume"]=v
        for a in "XYZ":
            e["Box-"+a]=v
            e["Vir-"+a+a]=-3*v
            e["Pres-"+a+a]=6*dist.scalar.PRESFAC*v
        e["Pressure"]=e["Pres-XX"]
        e["Pres-XY"]=v*.5
        e["Vir-YX"]=v*3
        with patch.object(dist.sm,"system_masses",return_value=np.ones(2)):
            row=dist.balances(e)
        self.assertAlmostEqual(row["pressure_trace_bar"],0.)
        self.assertAlmostEqual(row["pressure_from_virial_bar"],0.)
        self.assertEqual(row["Vir_antisymmetry_kJ_mol"],3.)
        self.assertEqual(row["Pres_antisymmetry_bar"],.5)
        self.assertEqual(row["surface_term_bar_nm"],0.)


class ThermostatTests(TestCase):
    def test_scale_sign_and_domain(self):
        old=dict(thermostat=0.,barostat=3.,ekin_half_dump=16.)
        for delta,expected in ((0.,1.),(12.,.5),(-20.,1.5)):
            self.assertEqual(kick.infer_scale(old,dict(thermostat=delta,barostat=3.)),expected)
        for other in ((16.,3.),(np.nan,3.),(0.,2.)):
            with self.assertRaises(eq.Invalid):
                kick.infer_scale(old,dict(thermostat=other[0],barostat=other[1]))


class ContractTests(TestCase):
    def test_cases_remain_separate(self):
        opts={k:ops.config(k) for k in ops.CASES}
        self.assertEqual(len(opts),6)
        for k,a in opts.items():
            self.assertEqual("-cpi" in a,k in ("append","stock_resume","off_boundary"))
            self.assertEqual("-noappend" in a,k in ("stock_resume","off_boundary"))
            self.assertNotIn("-append",a)
            self.assertEqual("-resetstep" in a,k=="box_guard")
            self.assertEqual("-maxh" in a,k=="maxh")
            self.assertEqual(a[a.index("-update")+1],"gpu" if k=="two_ranks_gpu_update" else "cpu")
            self.assertFalse(set(a)&{"-noconfout","-rerun","-nstlist"})
        with self.assertRaises(eq.Invalid):
            ops.config("unscheduled")

    def test_refusal_classification(self):
        out=ops.classify("Fatal error:\n gmx5x native path failed: gmx5x unsafe epoch ending before 2"
                         " list flags 0 force/LINCS\nflags 65538 pressure warnings 3 RNG misses 0")
        self.assertTrue(out["markers"]["native_failed"])
        self.assertEqual(out["unsafe"],dict(list=0,force=65538,pressure_warnings=3,rng_misses=0,
                                            ewald_range_bit=True))
        self.assertNotIn("unsafe",ops.classify("Fatal error: usage"))
        self.assertFalse(ops.classify("list flags 0 force/LINCS flags 2 pressure warnings 3 "
                                      "RNG misses 0")["unsafe"]["ewald_range_bit"])

    @skipUnless((eq.BENCH/ops.SP.directory/ops.SP.gro).is_file(),"Private System C coordinates")
    def test_stress_gro(self):
        import hashlib
        path=eq.BENCH/ops.SP.directory/ops.SP.gro
        before=path.read_bytes()
        after=ops.scaled_gro(path)
        self.assertEqual(hashlib.sha256(after).hexdigest(),ops.STRESS_GRO)
        self.assertEqual(path.read_bytes(),before)
        for a,b in zip(before.splitlines()[2:-1],after.splitlines()[2:-1]):
            self.assertEqual((a[:20],a[44:]),(b[:20],b[44:]))
