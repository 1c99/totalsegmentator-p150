# Second half of ts_wf_lane.sh after the card dropped off PCIe at 12:15Z (tt-smi -r 0 cleared it). A step whose log
# shows a card drop or hang is kept as <name>.hang.log, the card is reset, and the step runs once more.
source ~/ts-wf/ts_env.sh
R=~/ts-wf/run; O=~/ts-wf/out; mkdir -p $O/negctl $O/speed
export PYTHONPATH=$R/code TOTALSEG_WEIGHTS_DIR=~/data/totalsegmentator-p150/weights
unset TT_TOTALSEG_FUSED_NORM
HANG="board should be reset|NOC0 is hung|0xffffffff|Timeout waiting for"
reset_card() { echo "$(date -u +%FT%TZ) reset card"; flock ~/.p150.lock tt-smi -r 0 > /dev/null 2>&1; sleep 10; }
run1() { local name=$1 t=$2; shift 2; flock ~/.p150.lock timeout $t "$@" > $O/$name.log 2>&1; echo $? > $O/$name.log.exit; }
step() { local name=$1 t=$2; shift 2; echo "$(date -u +%FT%TZ) start $name"; run1 $name $t "$@"
  if [ "$(cat $O/$name.log.exit)" != 0 ] && grep -q -E "$HANG" $O/$name.log; then
    mv $O/$name.log $O/$name.hang.log; mv $O/$name.log.exit $O/$name.hang.log.exit; reset_card; run1 $name $t "$@"; fi
  echo "$(date -u +%FT%TZ) end $name exit $(cat $O/$name.log.exit)"; sync; sleep 5; }
cd $R/code
TT_E2E_PROFILE=accurate step device_tests_e2e_accurate 2400 python -m pytest -q -p no:cacheprovider -rA tt_totalseg/tests/test_e2e_device.py
TT_E2E_PROFILE=fast step device_tests_e2e_fast 2400 python -m pytest -q -p no:cacheprovider -rA tt_totalseg/tests/test_e2e_device.py
step e2e_heldout_s0829_fast 1200 python -m tt_totalseg.tests.test_e2e_device --split heldout --subject s0829 --profile fast --out $O/e2e_heldout_s0829_fast.json
for f in F1 F2 F3 F4 F5 F7 F9 F11; do for p in fast accurate; do
  step negctl/family_full_${f}_$p 900 python -m tt_totalseg.tests.test_family_pcc_device --family $f --tile full --profile $p --neg-control
done; done
step negctl/pcc_full_s0802_accurate 900 python -m tt_totalseg.tests.test_pcc_device --tile full --sample s0802 --profile accurate --neg-control
cd $R
for p in accurate fast; do
  step speed/norm_bench_$p 1500 python tools/p150_norm_bench.py --profile $p --iters 10 --out $O/speed/fused_norm_bench_$p.json
  for f in 1 0; do
    TT_TOTALSEG_FUSED_NORM=$f step speed/warm_total_fast_${p}_fused$f 600 python tools/p150_warm_bench.py --profile $p --out $O/speed/warm_total_fast_${p}_fused$f.json
    TT_TOTALSEG_FUSED_NORM=$f step speed/warm_trunk_cavities_${p}_fused$f 600 python tools/p150_warm_bench.py --profile $p --variant trunk_cavities --input ~/data/totalsegmentator-p150/eval_cts/s0802/ct.nii.gz --iters 3 --tile-iters 5 --out $O/speed/warm_trunk_cavities_${p}_fused$f.json
  done
done
for i in 1 2; do python code/scripts/bench.py --host-only --warm 1 --iters 10 --out $O/speed/host_only_$i.json > $O/speed/host_only_$i.log 2>&1; echo $? > $O/speed/host_only_$i.log.exit; done
export TOTALSEG_BACKEND=tt O
for p in accurate fast; do for f in 1 0; do
  echo "$(date -u +%FT%TZ) start served $p fused$f"
  flock ~/.p150.lock timeout 1500 bash -c "
    TOTALSEG_PROFILE=$p TT_TOTALSEG_FUSED_NORM=$f python -m uvicorn --host 127.0.0.1 --port 20417 --lifespan on tt_totalseg.server.app:app > \$O/speed/served_${p}_fused$f.server.log 2>&1 &
    S=\$!
    python code/tt_totalseg/server/smoke_test.py --url http://127.0.0.1:20417 --wait 900 --pid \$S --expect-backend tt --profile $p --out \$O/speed/served_smoke_${p}_fused$f.json > \$O/speed/served_smoke_${p}_fused$f.log 2>&1; echo \$? > \$O/speed/served_smoke_${p}_fused$f.log.exit
    python tools/p150_served_bench.py --url http://127.0.0.1:20417 --warm 1 --iters 10 --out \$O/speed/served_${p}_fused$f.json > \$O/speed/served_${p}_fused$f.log 2>&1; echo \$? > \$O/speed/served_${p}_fused$f.log.exit
    kill -TERM \$S; wait \$S"
  echo "$(date -u +%FT%TZ) end served $p fused$f smoke $(cat $O/speed/served_smoke_${p}_fused$f.log.exit) bench $(cat $O/speed/served_${p}_fused$f.log.exit)"; sync; sleep 5
done; done
echo "$(date -u +%FT%TZ) device lane done"
