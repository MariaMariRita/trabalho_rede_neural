#!/usr/bin/env bash
# run_experiments.sh - roda 3 seeds e grava resultados em results.csv
set -e
mkdir -p results
echo "seed,model,accuracy,f1" > results/results.csv

for seed in 42 43 44; do
  python -m src.train --model cnn --epochs 30 --batch_size 64 --seed $seed --max_samples 10000
  # assumimos que o train salva 'src/final_model.h5' e 'figures/result_confmat.png'
  # ler métricas impressas ou salvas: simplificarei lendo um arquivo metrics.json gerado ao final
  if [ -f metrics.json ]; then
    python - <<PY
import json, csv
m=json.load(open('metrics.json'))
print(m)
with open('results/results.csv','a') as f:
    f.write(f"{${seed}},cnn,{m['accuracy']},{m['f1']}\n")
PY
  else
    echo "Nenhum metrics.json encontrado; salve manualmente."
  fi
done

# calcular média ± desvio (pode fazer em python ou manual)
python - <<PY
import pandas as pd
df=pd.read_csv('results/results.csv')
print(df)
print('Média acc:', df['accuracy'].mean(), 'std:', df['accuracy'].std())
print('Média f1:', df['f1'].mean(), 'std:', df['f1'].std())
PY
