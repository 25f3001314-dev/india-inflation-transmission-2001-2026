"""Run the whole pipeline in order. Usage: python code/run_all.py"""
import os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ['00_export_raw.py', '01_build_monthly.py', '02_audit_and_panels.py', '03_local_projections_base.py', '04_factor_tests.py', '05_overview_graphs.py',
         '06_policy_path.py', '07_pairwise_tests.py', '08_pairwise_summary.py', '09_unified_model.py', '10_unified_graphs.py',
         ('11_scenarios.py', {'FOODW': '0.4586', 'SUF': '_w2012'}), '11_scenarios.py', '12_scenario_graphs.py',
         '13_repo_lever.py', '14_policy_optimiser.py', '15_policy_graphs.py', '16_seesaw.py', '17_export_tables.py', '18_household_and_reserves.py', '19_cross_check.py']
for st in STEPS:
    f, env = (st if isinstance(st, tuple) else (st, {}))
    t = time.time(); print(f'> {f} {env or ""}', flush=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, f)], env={**os.environ, **env}, cwd=os.path.dirname(HERE), capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-4000:]); sys.exit(f'Step failed: {f}')
    print(f'  done in {time.time() - t:.0f}s', flush=True)
print('All steps finished. Results are in outputs/.')
