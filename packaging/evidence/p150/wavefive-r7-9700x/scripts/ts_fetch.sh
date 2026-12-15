# Public weights and evaluation data for totalsegmentator-p150 on this PC, from upstream (GitHub releases, Zenodo, OpenNeuro).
source ~/ts-wf/ts_env.sh
cd ~/ports/totalsegmentator-p150
echo "$(date -u +%FT%TZ) start"
flock ~/.pyenv.lock uv pip install -q remotezip
python -c "import ttnn, transformers, pyarrow, fastapi, remotezip; print(\"imports ok\")"
mkdir -p ~/data/totalsegmentator-p150
( nice -n 10 ionice -c3 python code/scripts/fetch_eval_data.py > ~/ts-wf/fetch_eval.log 2>&1; echo $? > ~/ts-wf/fetch_eval.exit
  nice -n 10 ionice -c3 python code/scripts/fetch_mr_eval_data.py > ~/ts-wf/fetch_mr.log 2>&1; echo $? > ~/ts-wf/fetch_mr.exit
  nice -n 10 ionice -c3 python code/scripts/fetch_specialist_samples.py > ~/ts-wf/fetch_spec.log 2>&1; echo $? > ~/ts-wf/fetch_spec.exit ) &
nice -n 10 ionice -c3 python code/scripts/fetch_variant_weights.py --jobs 3 > ~/ts-wf/fetch_weights.log 2>&1; echo $? > ~/ts-wf/fetch_weights.exit
wait; sync
echo "$(date -u +%FT%TZ) done"
