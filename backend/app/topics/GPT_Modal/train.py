import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from tokenizer import data, vocab_size
from gpt_model import GPTLanguageModel

# Hyperparameters
batch_size = 16
block_size = 128
max_iters = 5000
eval_interval = 500
eval_iters = 30
learning_rate = 3e-4
embedding_dim = 256
num_heads = 8
num_layers = 6
dropout = 0.25
weight_decay = 0.15
early_stop_patience = 2  # Stop after 2 consecutive val_loss increases

device = "cuda" if torch.cuda.is_available() else "cpu"

split_index = int(0.9 * len(data))
train_data = data[:split_index]
val_data = data[split_index:]


def get_batch(split):
    data_split = train_data if split == "train" else val_data
    ix = torch.randint(len(data_split) - block_size, (batch_size,))
    x = torch.stack([data_split[i : i + block_size] for i in ix])
    y = torch.stack([data_split[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def compute_loss(model, xb, yb):
    logits = model(xb)
    B, T, C = logits.shape
    return F.cross_entropy(logits.view(B * T, C), yb.view(B * T))


@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split)
            losses[k] = compute_loss(model, xb, yb).item()
        out[split] = losses.mean().item()
    model.train()
    return out


def plot_losses(step_losses, eval_steps, eval_train_losses, eval_val_losses, filename="loss_curve.png"):
    steps = list(range(len(step_losses)))

    plt.figure(figsize=(10, 5))
    plt.plot(steps, step_losses, label="Step Cross-Entropy Loss (Train Batch)", alpha=0.45, linewidth=0.9)
    if eval_steps:
        plt.plot(eval_steps, eval_train_losses, marker="o", label="Eval Train Loss", linewidth=2)
        plt.plot(eval_steps, eval_val_losses, marker="s", label="Eval Val Loss", linewidth=2)

    plt.title("Training Cross-Entropy Loss per Step")
    plt.xlabel("Step")
    plt.ylabel("Cross-Entropy Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f"Saved loss graph to {filename}")
    plt.show()


if __name__ == "__main__":
    torch.manual_seed(42)
    model = GPTLanguageModel(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        block_size=block_size,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_iters, eta_min=learning_rate * 0.1
    )

    best_val_loss = float("inf")
    prev_val_loss = float("inf")
    val_rises = 0

    step_losses = []
    eval_steps = []
    eval_train_losses = []
    eval_val_losses = []

    for step in range(max_iters):
        if step % eval_interval == 0 or step == max_iters - 1:
            losses = estimate_loss(model)
            val_loss = losses["val"]
            eval_steps.append(step)
            eval_train_losses.append(losses["train"])
            eval_val_losses.append(val_loss)

            print(
                f"step {step:4d} | train loss: {losses['train']:.4f} | val loss: {val_loss:.4f}"
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), "gpt_best.pt")

            if step > 0 and val_loss > prev_val_loss:
                val_rises += 1
                if val_rises >= early_stop_patience:
                    print(
                        f"Stopping early at step {step}: val_loss rose {val_rises} times in a row."
                    )
                    break
            else:
                val_rises = 0
            prev_val_loss = val_loss

        xb, yb = get_batch("train")
        loss = compute_loss(model, xb, yb)
        step_losses.append(loss.item())

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

    torch.save(model.state_dict(), "gpt_checkpoint.pt")
    print(f"Saved best checkpoint to gpt_best.pt (best val loss: {best_val_loss:.4f})")

    plot_losses(step_losses, eval_steps, eval_train_losses, eval_val_losses)