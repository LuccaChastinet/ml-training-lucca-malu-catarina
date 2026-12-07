# Rodando em um cluster HPC (vários nós e várias GPUs)

O [training_hpc.py](training_hpc.py) é a versão do treino para clusters. Ele usa
os mesmos modelos, datasets e laço de treino do `training.py`, mas divide **um
único treino** entre vários nós e várias GPUs.

| | `training.py` (PCs) | `training_hpc.py` (cluster) |
| --- | --- | --- |
| Quem cria os processos | O próprio script (`mp.spawn`) | O Slurm (`srun`) ou o `torchrun` |
| Nós | 1 | 1 ou mais, conectados por TCP |
| GPUs | 1, dividida por todos os processos | 1 por processo, em quantos nós houver |
| Comunicação | gloo | NCCL entre GPUs, gloo entre CPUs |
| Batch | 64 por processo (o global cresce) | 64 no total (configurável) |
| Processos e threads | N processos de 1 thread, ou 1 processo de N threads | Qualquer combinação |
| Resultados | Tempo e qualidade | Também speedup e eficiência |

## O que foi testado

- **Testado:** o `treino.sbatch` em um Slurm 24.11 com dois nós simulados em
  containers, treinando na CPU com 1 a 16 processos. No lugar do Apptainer havia
  um substituto simples.
- **Não testado:** GPU, NCCL, Apptainer e um cluster real. Comece pelo teste
  rápido do passo 2.

## Passo 1: Preparar

Clusters raramente permitem Docker, porque ele exige root. O **Apptainer** (antigo
Singularity) roda a mesma imagem sem root.

Copie `training_hpc.py` e `treino.sbatch` para uma pasta do cluster **visível em
todos os nós** (em geral a home ou o scratch). No nó de login, nessa pasta:

```bash
apptainer pull ml-training.sif docker://luccachastinet/ml-training:1.1
```

Os datasets já estão na imagem, então os nós de computação não precisam de
internet. O `training_hpc.py` é lido da pasta, então não é preciso refazer a imagem.

## Passo 2: Teste rápido

Dois nós com uma GPU cada, no menor dataset. Deve levar poucos minutos:

```bash
DATASETS=breast_cancer SEEDS=42 LAYOUTS="1x1x1 2x1x1" sbatch --gpus-per-node=1 --time=00:15:00 treino.sbatch
```

No log `treino_<job>.log`, o segundo layout deve mostrar `Nós: 2`, `GPUs: 2` e
`backend: nccl`.

## Passo 3: Rodar o experimento

```bash
sbatch treino.sbatch                                    # GPU
DEVICE=cpu sbatch --gpus-per-node=0 treino.sbatch       # só CPU
```

Cada job mede vários **layouts**, um após o outro, nos mesmos nós. Um layout é
`NÓS x PROCESSOS POR NÓ x THREADS POR PROCESSO`:

| Padrão na GPU | Significado |
| --- | --- |
| `1x1x4` | 1 GPU (base de comparação) |
| `1x2x4` | 2 GPUs no mesmo nó |
| `2x2x4` | 4 GPUs em 2 nós |

Na CPU, o padrão é `1x1x1 1x1x8 1x8x1 2x1x8 2x8x1`: um processo com threads,
vários processos e os dois combinados, em 1 e 2 nós.

Para 4 nós com 4 GPUs cada, por exemplo:

```bash
LAYOUTS="1x1x2 1x4x2 2x4x2 4x4x2" sbatch --nodes=4 --gpus-per-node=4 treino.sbatch
```

## Parâmetros

No `treino.sbatch`, use as variáveis. Chamando o script direto, use as opções.

| Variável | Opção | Padrão | O que faz |
| --- | --- | --- | --- |
| `DEVICE` | `--device` | `gpu` (no script, `cpu`) | `gpu` ou `cpu` |
| `LAYOUTS` | `--threads` | veja acima | Nós, processos e threads. O script recebe só as threads; o resto vem do `srun` |
| `DATASETS` | `--dataset` | `all` (no script, obrigatório) | Nomes separados por vírgula, ou `all` |
| `SEEDS` | `--seed` | `42,43,44` (no script, `42`) | Cada seed repete os treinos |
| `EPOCHS` | `--epochs` | `10` | Número de épocas |
| `BATCH_SIZE` | `--batch-size` | `64` | Tamanho do batch |
| `BATCH_SCOPE` | `--batch-scope` | `global` | `global`: o batch é dividido entre os processos. `processo`: cada processo usa o batch inteiro |
| `LR_SCALING` | `--lr-scaling` | `none` | Aumenta o learning rate quando o batch global passa de 64: `none`, `sqrt` ou `linear` |
| `BACKEND` | `--backend` | `auto` | `auto`, `nccl` ou `gloo` |
| `IMAGE` | | `ml-training.sif` | Arquivo da imagem |
| | `--data-dir` | `data` | Pasta dos datasets |
| | `--results-dir` | `results` | Pasta dos resultados |

Pedidos ao Slurm (`--nodes`, `--ntasks-per-node`, `--gpus-per-node`, `--mem`,
`--time`, `--partition`, `--account`) vão na linha do `sbatch` ou no topo do
arquivo. `--ntasks-per-node` é o total de CPUs por nó: em cada layout, processos x
threads não pode passar dele.

### Batch e qualidade

Com o batch `global`, todos os layouts dão o mesmo número de passos, então a
qualidade não cai com a escala e só o tempo muda. Esse é o padrão porque, no
`training.py`, o batch crescia junto com os processos e a acurácia caía.

Aumentar o learning rate não resolve em todos os casos. Medido com 1 processo,
seed 42, 10 épocas (acurácia; no `jena_climate`, MAE, em que menor é melhor):

| Batch global e learning rate | breast_cancer | speech_commands | imdb | jena_climate |
| --- | --- | --- | --- | --- |
| 64 (padrão) | 97,35% | 90,21% | 85,90% | 2,43 |
| 512, `none` | 87,61% | 86,38% | 84,32% | 2,68 |
| 512, `sqrt` | 91,15% | 87,02% | 85,89% | 3,25 |
| 512, `linear` | 95,58% | **10,28%** (não aprendeu) | 84,21% | 2,41 |

## Resultados

Ficam em `resultados_hpc/<job>/all_results.csv`, com as mesmas colunas do
`training.py` e mais estas:

| Coluna | Significado |
| --- | --- |
| `nos`, `nomes_nos`, `gpus_total` | Onde o treino rodou |
| `speedup` | Quantas vezes mais rápido que o menor layout do job (mesmo dataset e seed) |
| `eficiencia` | `speedup` dividido pelo aumento de recursos (GPUs ou CPUs). 1 é o ideal |
| `escopo_batch`, `batch_size_pedido`, `lr_scaling`, `backend_pedido`, `slurm_job_id` | Configuração usada |

## Limitações (importante para a avaliação)

1. **Mais nós podem deixar o treino mais lento.** Os modelos são pequenos (cerca de
   420 mil parâmetros no MNIST) e cada processo recebe só uma fatia do batch de 64. O
   tempo de sincronizar os gradientes pode superar o do cálculo. Medir esse limite
   é um resultado válido; para ver ganho, aumente `BATCH_SIZE`, atento à qualidade.
2. **Sem checkpoint.** Os treinos concluídos ficam salvos, mas um treino
   interrompido recomeça do zero. São treinos de minutos.
3. **Cada processo carrega o dataset inteiro na memória**, com pico de 2,7 GB no
   CIFAR-10. Reserve cerca de 3 GB por processo em `--mem`.
4. **Só paralelismo de dados.** O modelo inteiro precisa caber em cada GPU.
5. **Driver NVIDIA.** A imagem 1.1 usa PyTorch 2.15.0 com **CUDA 13.2**, que exige
   driver da série 580 ou mais novo. O `Dockerfile` atual usa PyTorch 2.14.1 com
   CUDA 12.6, para drivers antigos; é preciso gerar e publicar outra imagem.
6. **Tempos não comparáveis com os do PC1, PC2 e PC3**: o hardware é outro e o
   batch padrão também. Compare os layouts do cluster entre si.

## Problemas comuns

- **`apptainer: command not found`:** rode `module avail` e carregue o módulo do
  Apptainer. Se só houver `singularity`, troque o nome no `treino.sbatch`.
- **O Slurm recusa o job:** falta `--partition` ou `--account`, ou o cluster não
  aceita `--exclusive` ou `--gpus-per-node` (troque por `--gres=gpu:2`).
- **Trava ou dá timeout com 2 nós:** quase sempre é a interface de rede errada.
  Veja o nome com `ip addr` em um nó e envie com
  `export GLOO_SOCKET_IFNAME=ib0 NCCL_SOCKET_IFNAME=ib0` antes do `sbatch`.
- **Erro do NCCL:** rode com `NCCL_DEBUG=INFO` para ver a causa, ou use
  `BACKEND=gloo` (mais lento).
- **`nenhuma GPU NVIDIA disponível`:** confira `nvidia-smi` no nó e a versão do
  driver (limitação 5).
- **`processos para N GPU(s)`:** o layout tem mais processos por nó do que GPUs.
- **`não é divisível`:** com batch `global`, o total de processos precisa dividir
  `BATCH_SIZE` (com 64: 1, 2, 4, 8, 16, 32 ou 64).

## Sem Slurm

Com `torchrun`, rode em cada nó, mudando só o `--node_rank` (0, 1, ...):

```bash
torchrun --nnodes=2 --nproc_per_node=2 --node_rank=0 \
  --master_addr=<nó 0> --master_port=29500 \
  training_hpc.py --dataset mnist --device gpu --threads 4
```
