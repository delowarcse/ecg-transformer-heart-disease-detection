#!/usr/bin/env bash
# Full study behind results/: MAE pre-training, then three systems x three label budgets.
# About 10 hours on a 4-core desktop CPU. Finished runs (summary.json present) are skipped.
set -euo pipefail
E="python -m ecgdx.cli -v"
done_() { [ -f "runs/$1/summary.json" ]; }

[ -f data/processed/ptbxl100.npz ] || $E prepare
done_ mae || $E pretrain --config configs/pretrain-mae.yaml

# label percent : optimisation steps : evaluation interval
for spec in 100:2500:100 10:1000:50 1:500:25; do
  IFS=: read -r pct steps every <<< "$spec"
  frac=$(python -c "print($pct/100)")
  done_ "tf-mae-$pct"     || $E train --config configs/transformer.yaml --name "tf-mae-$pct" \
                               --label-fraction "$frac" --steps "$steps" --eval-every "$every" \
                               --init-from runs/mae/encoder.pt
  done_ "tf-scratch-$pct" || $E train --config configs/transformer.yaml --name "tf-scratch-$pct" \
                               --label-fraction "$frac" --steps "$steps" --eval-every "$every"
  done_ "resnet-$pct"     || $E train --config configs/resnet.yaml --name "resnet-$pct" \
                               --label-fraction "$frac" --steps "$steps" --eval-every "$every"
done
$E report
for id in $(python -c "
from ecgdx.data import Dataset; import numpy as np
ds = Dataset.load('data/processed/ptbxl100.npz'); t = ds.split('test')
# first test ECG whose only label is MI, and first whose only label is CD
for c in (1, 3):
    i = t[np.flatnonzero((ds.y[t].sum(1) == 1) & (ds.y[t][:, c] == 1))[0]]
    print(int(ds.ecg_id[i]))"); do
  $E explain --run runs/tf-mae-100 --ecg-id "$id" --out "results/explain_ecg_$id.png"
done
