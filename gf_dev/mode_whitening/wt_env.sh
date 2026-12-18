# Development only: run this worktree's lisatools and the Eryn worktree of the same branch with the shared venv.
#     source gf_dev/mode_whitening/wt_env.sh
# lisatools: the sitecustomize of gf_dev/card_workers/wt_site (the venv's editable finder wins over PYTHONPATH).
# Eryn: installed through a .pth path, which PYTHONPATH precedes.
export WT_LAT=/data/asantini/globalfit/erebor_org_setup/lisa-analysis-tools/.claude/worktrees/mode-whitening
export WT_ERYN=/data/asantini/globalfit/erebor_org_setup/Eryn/.claude/worktrees/mode-whitening
export PY=/data/asantini/globalfit/erebor_org_setup/.venv/bin/python
export DEV=/data/asantini/globalfit/erebor_org_setup/gf_dev/mode_whitening
export PYTHONPATH=$WT_LAT/gf_dev/card_workers/wt_site:$WT_ERYN/src
# shared machine with 256 cores: torch and numpy would take all of them for networks of a few thousand weights
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
