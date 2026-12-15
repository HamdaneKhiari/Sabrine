"""
train.py
Boucle d'entraînement pour Sabrina: Codex.

Usage :
    python -m training.train
    python -m training.train --resume model/checkpoints/sabrina_codex_final.pt --target_iters 88000

Prérequis :
    - Un tokenizer déjà entraîné (tokenizer/sabrina_tokenizer.json)
    - Du corpus dans data/processed/
"""

import os
import copy
import time
import argparse
import torch
from torch.amp import autocast, GradScaler
from tokenizers import Tokenizer

from model.config import config as default_config
from model.architecture import SabrinaCodex
from training.dataloader import CodeDataset

THOUGHT_TOKENS = ["<thought>", "</thought>", "<code>", "</code>"]


def prepare_thought_tokenizer(base_path: str, out_path: str) -> int:
    """Crée une copie du tokenizer avec les 4 balises <thought>/<code> ajoutées."""
    tok = Tokenizer.from_file(base_path)
    tok.add_special_tokens(THOUGHT_TOKENS)
    tok.save(out_path)
    return tok.get_vocab_size()


def load_pretrained_with_resize(model: SabrinaCodex, ckpt_path: str, device: str) -> None:
    """Charge les poids d'un checkpoint et redimensionne token_emb/head si vocab_size a augmenté,
    en initialisant les nouveaux embeddings à la moyenne des existants + faible bruit.
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model_state"]
    old_emb = state["token_emb.weight"]
    new_vocab = model.token_emb.weight.shape[0]
    old_vocab = old_emb.shape[0]

    if new_vocab != old_vocab:
        assert new_vocab > old_vocab, f"Réduction de vocabulaire non supportée ({old_vocab} -> {new_vocab})"
        n_added = new_vocab - old_vocab
        mean_vec = old_emb.mean(dim=0, keepdim=True)
        noise = torch.randn((n_added, old_emb.shape[1]), dtype=old_emb.dtype, device=old_emb.device) * 0.01
        resized = torch.cat([old_emb, mean_vec.repeat(n_added, 1) + noise], dim=0)
        state["token_emb.weight"] = resized
        if "head.weight" in state:
            state["head.weight"] = resized
        print(f"[Sabrina: Codex] Embeddings redimensionnés : {old_vocab} -> {new_vocab} (+{n_added} tokens)")

    model.load_state_dict(state)


def estimate_loss(model, dataset, eval_iters, batch_size, device):
    """Moyenne la loss sur plusieurs batchs, en train et en val, pour un signal plus stable."""
    model.eval()
    results = {}
    with torch.no_grad():
        for split in ["train", "val"]:
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                x, y = dataset.get_batch(split, batch_size, device)
                _, loss = model(x, targets=y)
                losses[k] = loss.item()
            results[split] = losses.mean().item()
    model.train()
    return results


def get_lr(it: int, warmup_iters: int, max_iters: int, learning_rate: float, min_lr: float) -> float:
    """Warmup linéaire puis décroissance cosinus jusqu'à min_lr.

    Un LR fixe pendant tout l'entraînement tend à donner une loss qui oscille
    au lieu de descendre proprement (surtout en fin de run, quand le LR
    devrait diminuer pour affiner) — le warmup évite aussi une instabilité
    dans les toutes premières itérations où les gradients sont bruités.
    """
    if it < warmup_iters:
        return learning_rate * (it + 1) / warmup_iters

    if it >= max_iters:
        return min_lr

    decay_ratio = (it - warmup_iters) / max(max_iters - warmup_iters, 1)
    decay_ratio = min(max(decay_ratio, 0.0), 1.0)
    coeff = 0.5 * (1.0 + torch.cos(torch.tensor(decay_ratio * 3.141592653589793)).item())
    return min_lr + coeff * (learning_rate - min_lr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Chemin d'un checkpoint depuis lequel reprendre l'entraînement (modèle + optimizer + itération)."
    )
    parser.add_argument(
        "--target_iters", type=int, default=None,
        help="Itération totale à atteindre (utile surtout avec --resume). Sans --resume, config.max_iters est utilisé."
    )
    parser.add_argument("--init_from", type=str, default=None, help="Checkpoint pré-entraîné pour fine-tuning (nouveau run).")
    parser.add_argument("--data_dir", type=str, default="data/processed", help="Dossier des shards .jsonl.")
    parser.add_argument("--cache_dir", type=str, default="data/cache", help="Dossier du cache memmap.")
    parser.add_argument("--tokenizer_path", type=str, default="tokenizer/sabrina_tokenizer.json", help="Chemin du tokenizer.")
    parser.add_argument("--add_thought_tokens", action="store_true", help="Ajoute <thought>, </thought>, <code>, </code> dans un tokenizer dédié.")
    parser.add_argument("--out_prefix", type=str, default="sabrina_codex", help="Préfixe des checkpoints et logs.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning_rate.")
    parser.add_argument("--warmup_iters", type=int, default=None, help="Override warmup_iters.")
    parser.add_argument("--eval_interval", type=int, default=None, help="Override eval_interval.")
    parser.add_argument("--dropout", type=float, default=None, help="Override dropout (ex: 0.2 pour un fine-tuning sur peu de données).")
    parser.add_argument("--weight_decay", type=float, default=None, help="Override weight_decay.")
    parser.add_argument(
        "--structured_batches", action="store_true",
        help="Fine-tuning <thought>/<code> : batchs alignés sur le début des échantillons et loss ignorée sur la signature."
    )
    args = parser.parse_args()

    config = copy.deepcopy(default_config)
    if args.init_from:
        ckpt_meta = torch.load(args.init_from, map_location="cpu", weights_only=False)
        config = copy.deepcopy(ckpt_meta["config"])
    elif args.resume:
        ckpt_meta = torch.load(args.resume, map_location="cpu", weights_only=False)
        config = copy.deepcopy(ckpt_meta["config"])

    if args.lr is not None:
        config.learning_rate = args.lr
        config.min_lr = args.lr / 10.0
    if args.warmup_iters is not None:
        config.warmup_iters = args.warmup_iters
    if args.dropout is not None:
        config.dropout = args.dropout
    if args.weight_decay is not None:
        config.weight_decay = args.weight_decay
    if args.eval_interval is not None:
        config.eval_interval = args.eval_interval

    tokenizer_path = args.tokenizer_path
    if args.add_thought_tokens:
        tokenizer_path = "tokenizer/sabrina_tokenizer_thought.json"
        config.vocab_size = prepare_thought_tokenizer(args.tokenizer_path, tokenizer_path)
        print(f"[Sabrina: Codex] Tokenizer étendu sauvegardé dans {tokenizer_path} (vocab={config.vocab_size})")

    tok_vocab = Tokenizer.from_file(tokenizer_path).get_vocab_size()
    if tok_vocab > config.vocab_size:
        raise SystemExit(
            f"[Sabrina: Codex] Tokenizer incompatible : {tokenizer_path} a {tok_vocab} tokens, "
            f"le modèle en attend {config.vocab_size}. Vérifie que tokenizer/ est la version 16k de la Phase 1."
        )

    torch.manual_seed(config.seed)

    # Bascule automatiquement sur GPU si disponible (Colab, machine avec CUDA...),
    # reste sur CPU sinon — pas besoin d'éditer la config à la main selon la machine.
    config.device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Sabrina: Codex] Device utilisé : {config.device}")

    print("[Sabrina: Codex] Chargement des données...")
    dataset = CodeDataset(
        data_dir=args.data_dir,
        tokenizer_path=tokenizer_path,
        block_size=config.block_size,
        cache_dir=args.cache_dir,
        structured=args.structured_batches,
    )

    print("[Sabrina: Codex] Initialisation du modèle...")
    model = SabrinaCodex(config).to(config.device)
    if args.init_from:
        print(f"[Sabrina: Codex] Fine-tuning depuis : {args.init_from}")
        load_pretrained_with_resize(model, args.init_from, config.device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    # Mixed precision : poids fp32 gardés en maître, mais forward/backward en fp16
    # sur GPU — divise à peu près par 2 la mémoire des activations, essentiel à 319M
    # (à 15M ce n'était pas nécessaire, on n'a jamais eu besoin de le faire avant).
    # `enabled=False` sur CPU : autocast/scaler deviennent des no-op automatiquement.
    use_amp = config.device == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp)

    start_iter = 0

    if args.resume:
        print(f"[Sabrina: Codex] Reprise depuis le checkpoint : {args.resume}")
        checkpoint = torch.load(args.resume, map_location=config.device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])

        if "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            print("[Sabrina: Codex] État de l'optimizer restauré (momentum Adam préservé).")
        else:
            print(
                "[Sabrina: Codex] Attention : ce checkpoint n'a pas d'état d'optimizer sauvegardé "
                "(ancien format) — l'optimizer redémarre à zéro, un léger à-coup sur la loss est possible "
                "dans les toutes premières itérations après la reprise."
            )

        start_iter = checkpoint["iter"]
        print(f"[Sabrina: Codex] Reprise à partir de l'itération {start_iter}")

    max_iters = args.target_iters if args.target_iters is not None else config.max_iters

    if start_iter >= max_iters:
        raise ValueError(
            f"target_iters ({max_iters}) doit être supérieur à l'itération de reprise ({start_iter})."
        )

    os.makedirs("model/checkpoints", exist_ok=True)
    os.makedirs("training/logs", exist_ok=True)
    log_path = f"training/logs/{args.out_prefix}_log.csv" if args.out_prefix != "sabrina_codex" else "training/logs/train_log.csv"

    # En reprise, on continue le même fichier de log plutôt que de l'écraser
    if not args.resume or not os.path.exists(log_path):
        with open(log_path, "w") as f:
            f.write("iter,train_loss,val_loss,elapsed_s\n")

    start_time = time.time()
    best_val_loss = float("inf")

    print(
        f"[Sabrina: Codex] Entraînement de l'itération {start_iter} à {max_iters} "
        f"sur {config.device}"
    )

    for it in range(start_iter, max_iters):
        if it % config.eval_interval == 0 or it == max_iters - 1:
            losses = estimate_loss(model, dataset, config.eval_iters, config.batch_size, config.device)
            elapsed = time.time() - start_time
            current_lr = get_lr(it, config.warmup_iters, max_iters, config.learning_rate, config.min_lr)
            print(
                f"[iter {it:5d}] train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | lr {current_lr:.2e} | {elapsed:.1f}s"
            )
            with open(log_path, "a") as f:
                f.write(f"{it},{losses['train']:.4f},{losses['val']:.4f},{elapsed:.1f}\n")

            # Un seul checkpoint "latest", écrasé à chaque éval : à 15M un fichier par
            # itération tenait sur le disque (~240 Mo), à 319M chacun pèse plusieurs Go
            # et saturait Colab en quelques évals. On garde aussi "best" séparément,
            # uniquement quand la val loss s'améliore vraiment.
            checkpoint = {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "config": config,
                "iter": it,
            }
            torch.save(checkpoint, f"model/checkpoints/{args.out_prefix}_latest.pt")
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                torch.save(checkpoint, f"model/checkpoints/{args.out_prefix}_best.pt")

        # Accumulation de gradient : plusieurs micro-batchs enchaînés avant un seul
        # optimizer.step(), pour obtenir le même batch effectif (batch_size × grad_accum_steps)
        # qu'un vrai gros batch, sans jamais avoir plus d'un micro-batch d'activations en
        # mémoire à la fois. `loss / grad_accum_steps` : la moyenne des micro-losses doit
        # correspondre à ce qu'aurait donné un seul batch de la taille effective.
        optimizer.zero_grad(set_to_none=True)
        for _ in range(config.grad_accum_steps):
            x, y = dataset.get_batch("train", config.batch_size, config.device)

            with autocast("cuda", enabled=use_amp):
                logits, loss = model(x, targets=y)
                loss = loss / config.grad_accum_steps

            scaler.scale(loss).backward()

        lr = get_lr(it, config.warmup_iters, max_iters, config.learning_rate, config.min_lr)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        scaler.unscale_(optimizer)  # requis avant clip_grad_norm_, sinon la norme est calculée sur les gradients mis à l'échelle
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        scaler.step(optimizer)
        scaler.update()

    # Sauvegarde finale
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": config,
            "iter": max_iters,
        },
        f"model/checkpoints/{args.out_prefix}_final.pt",
    )
    print("[Sabrina: Codex] Entraînement terminé. Checkpoint final sauvegardé.")


if __name__ == "__main__":
    main()