# QuickDraw - Mini Projeto (Rede Neural)

## Requisitos
pip install -r requirements.txt

## Treino (exemplo)
python -m src.train --model cnn --epochs 30 --batch_size 64 --seed 42 --max_samples 10000

## Rodar 3 seeds (agregar média ± desvio)
chmod +x run_experiments.sh
./run_experiments.sh

## App (Streamlit)
streamlit run src/app.py

## Notas
- seed padrão = 42
- limite de parâmetros verificado no treino (assert <= 1e6)
- salvamos figuras em `figures/` (history.png, result_confmat.png, gradcam_*.png)
