"""Treino distribuído para clusters HPC: vários nós e várias GPUs.

Diferente do training.py, este script não cria processos. Quem cria é o srun
(Slurm) ou o torchrun: um processo por GPU ou, na CPU, quantos forem pedidos.
Cada execução mede um layout (nós x processos x threads); para comparar
layouts, o treino.sbatch chama o script várias vezes. Veja readme_hpc.md.

Modelos, datasets e laço de treino são os mesmos do training.py."""

import argparse
import json
import os
import socket
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from data_sources import DATASET_NAMES, load_dataset, prepare_dataset
from training import (BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS, RESULT_FILE_NAME,
                      build_model, collect_system_info, combine, format_metric,
                      run_epoch, save_plot, set_seed, write_results_table)

# Execuções com estes campos iguais só diferem no layout, então podem ser
# comparadas entre si no cálculo de speedup.
COMPARABLE_FIELDS = ("dataset", "gpu", "seed", "epochs", "escopo_batch",
                     "batch_size_pedido", "lr_scaling", "backend_pedido")


def read_launcher(env):
    """Devolve (rank, total de processos, rank dentro do nó)."""
    if "RANK" in env:   # torchrun
        return int(env["RANK"]), int(env["WORLD_SIZE"]), int(env["LOCAL_RANK"])
    # SLURM_STEP_NUM_TASKS só existe dentro de um srun. O SLURM_NTASKS também
    # existe no script do sbatch, onde o processo está sozinho e travaria
    # esperando os outros.
    if "SLURM_STEP_NUM_TASKS" in env:
        return (int(env["SLURM_PROCID"]), int(env["SLURM_STEP_NUM_TASKS"]),
                int(env["SLURM_LOCALID"]))
    return 0, 1, 0


def batch_per_process(batch_size, scope, world_size):
    if scope == "processo":
        return batch_size
    if batch_size % world_size:
        raise SystemExit(
            f"--batch-size {batch_size} (global) não é divisível por "
            f"{world_size} processos."
        )
    return batch_size // world_size


def scaled_lr(global_batch, rule):
    """Learning rate ajustado ao batch global, em relação ao batch 64 do
    training.py."""
    ratio = global_batch / BATCH_SIZE
    return LEARNING_RATE * {"none": 1, "sqrt": ratio ** 0.5,
                            "linear": ratio}[rule]


def add_speedup(results):
    """Preenche speedup e eficiência de cada resultado, em relação à execução
    comparável com menos recursos (GPUs ou, sem GPU, CPUs)."""
    def resources(result):
        return result["gpus_total"] or result["cpus"]

    groups = {}
    for result in results:
        key = tuple(result[field] for field in COMPARABLE_FIELDS)
        groups.setdefault(key, []).append(result)
    for group in groups.values():
        base = min(group, key=lambda r: (resources(r), r["workers"], r["cpus"]))
        for result in group:
            speedup = (base["tempo_total_segundos"]
                       / result["tempo_total_segundos"])
            result["speedup"] = round(speedup, 3)
            result["eficiencia"] = round(
                speedup * resources(base) / resources(result), 3)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Treino distribuído (vários nós e GPUs). Inicie com srun "
        "ou torchrun; sem eles, roda com 1 processo."
    )
    parser.add_argument(
        "--dataset", required=True,
        help="Dataset(s) separados por vírgula, ou 'all'. Opções: "
        + ", ".join(DATASET_NAMES) + ".")
    parser.add_argument(
        "--device", choices=["cpu", "gpu"], default="cpu",
        help="gpu: cada processo usa uma GPU NVIDIA. Padrão: cpu.")
    parser.add_argument(
        "--threads", type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)),
        help="Threads por processo (padrão: SLURM_CPUS_PER_TASK ou 1).")
    parser.add_argument(
        "--batch-size", type=int, default=BATCH_SIZE,
        help=f"Tamanho do batch (padrão: {BATCH_SIZE}). Veja --batch-scope.")
    parser.add_argument(
        "--batch-scope", choices=["global", "processo"], default="global",
        help="global (padrão): --batch-size é dividido entre os processos, e "
        "a qualidade não muda com a escala. processo: cada processo usa "
        "--batch-size (como no training.py), e o batch global cresce.")
    parser.add_argument(
        "--lr-scaling", choices=["none", "sqrt", "linear"], default="none",
        help="Ajuste do learning rate quando o batch global passa de "
        f"{BATCH_SIZE} (padrão: none).")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument(
        "--seed", default="42", help="Seed(s) separadas por vírgula.")
    parser.add_argument(
        "--backend", choices=["auto", "nccl", "gloo"], default="auto",
        help="Comunicação entre processos. auto: nccl na GPU, gloo na CPU. "
        "gloo com GPU é mais lento, mas serve se o NCCL falhar no cluster.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    args.datasets = (list(DATASET_NAMES) if args.dataset == "all"
                     else args.dataset.split(","))
    unknown = set(args.datasets) - set(DATASET_NAMES)
    if unknown:
        parser.error(f"dataset(s) desconhecido(s): {', '.join(sorted(unknown))}")
    try:
        args.seeds = [int(seed) for seed in args.seed.split(",")]
    except ValueError:
        parser.error(f"--seed inválido: {args.seed!r}")
    if min(args.threads, args.batch_size, args.epochs) < 1:
        parser.error("--threads, --batch-size e --epochs devem ser positivos.")
    if args.backend == "nccl" and args.device == "cpu":
        parser.error("--backend nccl só funciona com --device gpu.")
    # Mais threads do que CPUs reservadas invalidaria os tempos medidos.
    if hasattr(os, "sched_getaffinity"):
        allowed = len(os.sched_getaffinity(0))
        if args.threads > allowed:
            parser.error(f"--threads {args.threads}, mas este processo só pode "
                         f"usar {allowed} CPU(s).")
    return args


def select_device(args, local_rank):
    if args.device == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise SystemExit(
            f"{socket.gethostname()}: nenhuma GPU NVIDIA disponível. Confira o "
            "pedido de GPU no Slurm, o --nv do apptainer e o driver do nó."
        )
    # O módulo cobre os dois casos do Slurm: todas as GPUs do nó visíveis para
    # todos os processos, ou só uma GPU visível para cada processo.
    device = torch.device("cuda", local_rank % torch.cuda.device_count())
    torch.cuda.set_device(device)
    return device


def describe_cluster(device, distributed, backend):
    """Reúne o nó e a GPU de cada processo e impede dois processos na mesma
    GPU com NCCL (que não permite isso)."""
    gpu_id = (str(torch.cuda.get_device_properties(device).uuid)
              if device.type == "cuda" else None)
    places = [(socket.gethostname(), gpu_id)]
    if distributed:
        places = [None] * dist.get_world_size()
        dist.all_gather_object(places, (socket.gethostname(), gpu_id))
    hosts = sorted({host for host, _ in places})
    gpus = {gpu for _, gpu in places if gpu}
    if backend == "nccl" and len(gpus) < len(places):
        raise SystemExit(f"{len(places)} processos para {len(gpus)} GPU(s): "
                         "use um processo por GPU.")
    return hosts, len(gpus)


def train(bundle, seed, args, context):
    """Um treino completo. Devolve o resultado no rank 0 e None nos demais."""
    rank, world_size = context["rank"], context["world_size"]
    device, distributed = context["device"], world_size > 1
    is_regression = bundle.task == "regressao"
    batch = batch_per_process(args.batch_size, args.batch_scope, world_size)
    learning_rate = scaled_lr(batch * world_size, args.lr_scaling)

    set_seed(seed)
    sampler = (DistributedSampler(bundle.train, num_replicas=world_size,
                                  rank=rank, seed=seed)
               if distributed else None)
    train_loader = DataLoader(bundle.train, batch_size=batch, sampler=sampler,
                              shuffle=sampler is None)
    # Teste dividido entre os processos, sem repetir amostras.
    test_loader = DataLoader(
        Subset(bundle.test, range(rank, len(bundle.test), world_size)),
        batch_size=BATCH_SIZE)

    model = build_model(bundle).to(device)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    train_model = model
    if distributed:
        train_model = DistributedDataParallel(
            model, device_ids=[device] if device.type == "cuda" else None)
    if rank:
        # Os pesos já são iguais; o dropout deve ser diferente em cada processo.
        torch.manual_seed(seed + rank)
    criterion = nn.MSELoss() if is_regression else nn.CrossEntropyLoss()
    optimizer = optim.Adam(train_model.parameters(), lr=learning_rate)

    train_history, test_history = [], []
    if distributed:
        dist.barrier()
    start_time = time.time()
    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        train_history.append(combine(
            run_epoch(train_model, train_loader, criterion, device,
                      bundle.task, optimizer), bundle.task, distributed))
        test_history.append(combine(
            run_epoch(model, test_loader, criterion, device, bundle.task),
            bundle.task, distributed))
        if rank == 0:
            print(f"Época [{epoch + 1}/{args.epochs}] | "
                  f"Train Loss: {train_history[-1][0]:.4f} | "
                  f"Test Loss: {test_history[-1][0]:.4f} | "
                  f"Test {'MAE' if is_regression else 'Acc'}: "
                  f"{test_history[-1][1]:.4f}", flush=True)
    # O combine() da última época já esperou todos os processos terminarem.
    total_time = time.time() - start_time
    if rank:
        return None

    (train_loss, train_metric), (test_loss, test_metric) = (
        train_history[-1], test_history[-1])
    uses_gpu = device.type == "cuda"
    result = {
        # Mesmas colunas do training.py.
        "modo": "hpc_ddp" if distributed else "processo_unico_threads",
        "paralelismo": "data" if distributed else "threads",
        "dataset": bundle.name,
        "tipo_dado": bundle.kind,
        "tarefa": bundle.task,
        "descricao_dataset": bundle.description,
        "fonte_dados": bundle.source,
        "amostras_treino": len(bundle.train),
        "amostras_teste": len(bundle.test),
        "modelo": model.__class__.__name__,
        "parametros_modelo": parameters,
        "epochs": args.epochs,
        "cpus": world_size * args.threads,
        "workers": world_size,
        "threads_por_worker": args.threads,
        "backend_distribuido": context["backend"] if distributed else None,
        "batch_por_worker": batch,
        "batch_global": batch * world_size,
        "learning_rate": learning_rate,
        "device": device.type,
        "gpu": uses_gpu,
        "gpu_nome": torch.cuda.get_device_name(device) if uses_gpu else None,
        "tempo_total_segundos": round(total_time, 4),
        "loss_final_treino": train_loss,
        "loss_final_teste": test_loss,
        "acc_final_treino": None if is_regression else train_metric,
        "acc_final_teste": None if is_regression else test_metric,
        "mae_final_treino": train_metric if is_regression else None,
        "mae_final_teste": test_metric if is_regression else None,
        "seed": seed,
        "data_hora_execucao": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        **context["system_info"],
        # Colunas novas.
        "nos": len(context["hosts"]),
        "nomes_nos": ",".join(context["hosts"]),
        "gpus_total": context["gpus"],
        "escopo_batch": args.batch_scope,
        "batch_size_pedido": args.batch_size,
        "lr_scaling": args.lr_scaling,
        "backend_pedido": args.backend,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }

    output_dir = args.results_dir / bundle.name / (
        f"{args.device}_{len(context['hosts'])}nos_{world_size}proc_"
        f"{args.threads}thr_batch{args.batch_size}{args.batch_scope}_"
        f"lr{args.lr_scaling}_{args.backend}_ep{args.epochs}_seed{seed}")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / RESULT_FILE_NAME).write_text(
        json.dumps(result, indent=4, ensure_ascii=False), encoding="utf-8")
    save_plot([loss for loss, _ in train_history],
              f"Loss de Treinamento por Época ({bundle.name})", "Loss",
              output_dir / "training_loss.png")
    save_plot([metric for _, metric in test_history],
              f"Conjunto de Teste ({bundle.name})",
              "MAE" if is_regression else "Acurácia (%)",
              output_dir / "test_metric.png")
    return result


def write_table(results_dir):
    """Refaz all_results.csv com todos os layouts já medidos na pasta."""
    results = [json.loads(path.read_text(encoding="utf-8"))
               for path in sorted(results_dir.glob(f"*/*/{RESULT_FILE_NAME}"))]
    add_speedup(results)
    write_results_table(results, results_dir / "all_results.csv")


def main():
    args = parse_args()
    rank, world_size, local_rank = read_launcher(os.environ)
    # Falha já aqui se o batch não for divisível, antes de carregar os dados.
    batch_per_process(args.batch_size, args.batch_scope, world_size)
    torch.set_num_threads(args.threads)
    device = select_device(args, local_rank)
    backend = args.backend
    if backend == "auto":
        backend = "nccl" if args.device == "gpu" else "gloo"

    distributed = world_size > 1
    if distributed:
        if "MASTER_ADDR" not in os.environ or "MASTER_PORT" not in os.environ:
            raise SystemExit("Defina MASTER_ADDR (nó do rank 0) e MASTER_PORT; "
                             "o treino.sbatch já faz isso.")
        # Gradientes na GPU vão pelo NCCL; as somas de métricas do combine()
        # são tensores de CPU e vão pelo gloo.
        dist.init_process_group(
            "cpu:gloo,cuda:nccl" if backend == "nccl" else "gloo",
            init_method="env://", rank=rank, world_size=world_size)
    hosts, gpus = describe_cluster(device, distributed, backend)
    context = {"rank": rank, "world_size": world_size, "device": device,
               "backend": backend, "hosts": hosts, "gpus": gpus,
               "system_info": collect_system_info() if rank == 0 else {}}
    if rank == 0:
        print(f"Nós: {len(hosts)} ({', '.join(hosts)}) | processos: "
              f"{world_size} | threads por processo: {args.threads} | "
              f"GPUs: {gpus} | backend: {backend if distributed else '-'}",
              flush=True)

    for name in args.datasets:
        # Só o rank 0 baixa, se faltar (na imagem de container já está pronto).
        if rank == 0:
            prepare_dataset(name, args.data_dir)
        if distributed:
            dist.barrier()
        # shortcut: cada processo carrega o dataset inteiro na RAM; com dezenas
        # de processos por nó, trocar por um arquivo em memória compartilhada.
        bundle = load_dataset(name, args.data_dir)
        for seed in args.seeds:
            if rank == 0:
                print(f"\n===== {name}, seed {seed} =====", flush=True)
            result = train(bundle, seed, args, context)
            if rank == 0:
                write_table(args.results_dir)
                print(f"{result['tempo_total_segundos']:.2f}s | "
                      f"{format_metric(result)}", flush=True)
        del bundle

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
