# The fused end-to-end suite on this PC (packaging/p150_e2e.py --run wavefive); each job takes the card lock.
source ~/ts-wf/ts_env.sh
export TOTALSEG_WEIGHTS_DIR=~/data/totalsegmentator-p150/weights
R=~/ports/totalsegmentator-p150; E=$R/packaging/evidence/p150/wavefive-r7-9700x/e2e_fused; mkdir -p $E/logs
cd $R/code
until [ -f ~/ts-wf/LANE_DONE ]; do sleep 30; done
echo "$(date -u +%FT%TZ) start e2e queue commit $(git -C $R rev-parse --short HEAD)"
MAX=1 POLL=5 LOGDIR=$E/logs bash $R/jobs/run_queue.sh $R/jobs/p150_e2e_fused_wavefive.jobs > $E/runner.log 2>&1
echo "$(date -u +%FT%TZ) e2e queue done"; sync
