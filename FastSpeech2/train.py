import argparse
import os
import sys
import time

import torch
import yaml
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from utils.model import get_model, get_vocoder, get_param_num
from utils.tools import to_device, log, synth_one_sample
from model import FastSpeech2Loss
from dataset import Dataset

from evaluate import evaluate

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_checkpoint(model, optimizer, train_config, step):
    """Pashto patch: save <step>.pth.tar atomically (a run killed mid-save leaves only a .tmp
    file), then delete older epoch checkpoints: every save_step one is kept, plus the newest
    step.keep_last (default 2) of the others."""
    ckpt_dir = train_config["path"]["ckpt_path"]
    path = os.path.join(ckpt_dir, "{}.pth.tar".format(step))
    torch.save(
        {"model": model.module.state_dict(), "optimizer": optimizer._optimizer.state_dict()},
        path + ".tmp",
    )
    os.replace(path + ".tmp", path)
    save_step = train_config["step"]["save_step"]
    keep_last = max(1, train_config["step"].get("keep_last", 2))
    steps = sorted(int(f.split(".")[0]) for f in os.listdir(ckpt_dir)
                   if f.endswith(".pth.tar") and f.split(".")[0].isdigit())
    for s in [s for s in steps if s % save_step != 0][:-keep_last]:
        os.remove(os.path.join(ckpt_dir, "{}.pth.tar".format(s)))


def save_best(model, train_config, step, val_losses):
    """Pashto patch: keep the model with the lowest validation total loss as best.pth.tar
    (model weights only), with best.json next to it: {"step", "val_total_loss", "val_losses"}.
    best.json carries over between sessions, so a resumed run only replaces a real improvement."""
    import json
    ckpt_dir = train_config["path"]["ckpt_path"]
    info_path = os.path.join(ckpt_dir, "best.json")
    best = float("inf")
    if os.path.exists(info_path):
        with open(info_path) as f:
            best = json.load(f)["val_total_loss"]
    if val_losses[0] >= best:
        return
    path = os.path.join(ckpt_dir, "best.pth.tar")
    torch.save({"model": model.module.state_dict()}, path + ".tmp")
    os.replace(path + ".tmp", path)
    with open(info_path + ".tmp", "w") as f:
        json.dump({"step": step, "val_total_loss": float(val_losses[0]),
                   "val_losses": [float(x) for x in val_losses]}, f)
    os.replace(info_path + ".tmp", info_path)
    print("\nnew best validation loss {:.4f} at step {} -> best.pth.tar".format(val_losses[0], step))


# Pashto phone -> closest English (ARPAbet) phone, to start the phone embeddings of a model
# initialised from the LJSpeech checkpoint from something better than random.
PASHTO_TO_ARPABET = {
    "a": "AH1", "\u0251": "AA1", "e": "EH1", "i": "IY1", "o": "OW1", "u": "UW1", "\u0259": "AH0",
    "b": "B", "p": "P", "t": "T", "d": "D", "k": "K", "\u0261": "G", "q": "K", "m": "M", "n": "N",
    "\u014b": "NG", "l": "L", "r": "R", "\u027d": "R", "w": "W", "j": "Y", "h": "HH", "s": "S",
    "z": "Z", "\u0283": "SH", "\u0292": "ZH", "f": "F", "x": "HH", "\u0263": "G",
    "t\u0361\u0283": "CH", "d\u0361\u0292": "JH", "t\u0361s": "T", "d\u0361z": "Z",
    "\u0288": "T", "\u0256": "D", "\u0273": "N", "sp": "sp", "spn": "spn", "sil": "sil",
}


def init_from_pretrained(model, path):
    """Pashto patch: start training from a pretrained FastSpeech2 (ming024 LJSpeech_900000):
    every tensor with the same shape is copied, except the pitch/energy bin edges (they come
    from this dataset's stats) and the sinusoid position tables (fixed). The phone embedding
    table has another size (361 English symbols); each Pashto phone gets the embedding of its
    closest English phone (PASHTO_TO_ARPABET). Loaded with weights_only=True: tensors and
    numpy scalars only, no arbitrary pickled code."""
    import numpy as np
    from text import cmudict, pinyin
    from text.symbols import symbols as pashto_symbols
    safe = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype,
            (type(np.dtype("float64")), "numpy.dtype[float64]")]
    with torch.serialization.safe_globals(safe):
        src = torch.load(path, map_location="cpu", weights_only=True)["model"]
    own = model.state_dict()
    skip = ("variance_adaptor.pitch_bins", "variance_adaptor.energy_bins")
    load = {k: v for k, v in src.items() if k in own and v.shape == own[k].shape and k not in skip}
    english = (["_", "-"] + list("!'(),.:;? ") + list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
               + ["@" + s for s in cmudict.valid_symbols] + ["@" + s for s in pinyin.valid_symbols]
               + ["@sp", "@spn", "@sil"])
    emb_key = "encoder.src_word_emb.weight"
    if emb_key in src and src[emb_key].shape[0] == len(english) + 1:  # the table has len(symbols) + 1 rows
        emb = own[emb_key].clone()
        mapped = 0
        for i, sym in enumerate(pashto_symbols):
            eng = PASHTO_TO_ARPABET.get(sym[1:]) if sym.startswith("@") else sym
            if eng is not None and (("@" + eng) in english or eng in english):
                j = english.index("@" + eng if ("@" + eng) in english else eng)
                emb[i] = src[emb_key][j]
                mapped += 1
        load[emb_key] = emb
        print("phone embeddings: {} of {} symbols from their closest English phone".format(
            mapped, len(pashto_symbols)))
    model.load_state_dict(load, strict=False)
    print("initialised {} of {} tensors from {}".format(len(load), len(own), path))


def early_stop(train_config, step):
    """Pashto patch: True once step.early_stop_patience steps have passed without a new best
    validation loss (best.json, written by save_best)."""
    import json
    patience = train_config["step"].get("early_stop_patience")
    info = os.path.join(train_config["path"]["ckpt_path"], "best.json")
    if not patience or not os.path.exists(info):
        return False
    with open(info) as f:
        best_step = json.load(f)["step"]
    return step - best_step >= patience


def main(args, configs):
    print("Prepare training ...")

    preprocess_config, model_config, train_config = configs

    # Get dataset
    dataset = Dataset(
        "train.txt", preprocess_config, train_config, sort=True, drop_last=True
    )
    batch_size = train_config["optimizer"]["batch_size"]
    group_size = 4  # Set this larger than 1 to enable sorting in Dataset
    # Pashto patch: tiny datasets (a handful of clips) can't fill 4 groups of batches
    group_size = max(1, min(group_size, len(dataset) // batch_size))
    assert batch_size * group_size <= len(dataset), (
        f"batch_size {batch_size} is larger than the {len(dataset)} training utterances")
    loader = DataLoader(
        dataset,
        batch_size=batch_size * group_size,
        shuffle=True,
        collate_fn=dataset.collate_fn,
    )

    # Prepare model
    model, optimizer = get_model(args, configs, device, train=True)
    # Pashto patch: pretrained init
    if args.restore_step == 0 and train_config.get("init_ckpt"):
        init_from_pretrained(model, train_config["init_ckpt"])
    model = nn.DataParallel(model)
    num_param = get_param_num(model)
    Loss = FastSpeech2Loss(preprocess_config, model_config).to(device)
    print("Number of FastSpeech2 Parameters:", num_param)

    # Load vocoder
    vocoder = get_vocoder(model_config, device)

    # Init logger
    for p in train_config["path"].values():
        os.makedirs(p, exist_ok=True)
    train_log_path = os.path.join(train_config["path"]["log_path"], "train")
    val_log_path = os.path.join(train_config["path"]["log_path"], "val")
    os.makedirs(train_log_path, exist_ok=True)
    os.makedirs(val_log_path, exist_ok=True)
    train_logger = SummaryWriter(train_log_path)
    val_logger = SummaryWriter(val_log_path)

    # Training
    step = args.restore_step + 1
    epoch = 1
    grad_acc_step = train_config["optimizer"]["grad_acc_step"]
    grad_clip_thresh = train_config["optimizer"]["grad_clip_thresh"]
    total_step = train_config["step"]["total_step"]
    log_step = train_config["step"]["log_step"]
    save_step = train_config["step"]["save_step"]
    synth_step = train_config["step"]["synth_step"]
    val_step = train_config["step"]["val_step"]

    outer_bar = tqdm(total=total_step, desc="Training", position=0)
    outer_bar.n = args.restore_step
    outer_bar.update()

    while True:
        inner_bar = tqdm(total=len(loader), desc="Epoch {}".format(epoch), position=1)
        for batchs in loader:
            for batch in batchs:
                batch = to_device(batch, device)

                # Forward
                output = model(*(batch[2:]))

                # Cal Loss
                losses = Loss(batch, output)
                total_loss = losses[0]

                # Backward
                total_loss = total_loss / grad_acc_step
                total_loss.backward()
                if step % grad_acc_step == 0:
                    # Clipping gradients to avoid gradient explosion
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip_thresh)

                    # Update weights
                    optimizer.step_and_update_lr()
                    optimizer.zero_grad()

                if step % log_step == 0:
                    losses = [l.item() for l in losses]
                    message1 = "Step {}/{}, ".format(step, total_step)
                    message2 = "Total Loss: {:.4f}, Mel Loss: {:.4f}, Mel PostNet Loss: {:.4f}, Pitch Loss: {:.4f}, Energy Loss: {:.4f}, Duration Loss: {:.4f}".format(
                        *losses
                    )

                    with open(os.path.join(train_log_path, "log.txt"), "a") as f:
                        f.write(message1 + message2 + "\n")

                    outer_bar.write(message1 + message2)

                    log(train_logger, step, losses=losses)
                    train_logger.add_scalar(
                        "Optim/learning_rate", optimizer._optimizer.param_groups[0]["lr"], step
                    )

                if step % synth_step == 0:
                    fig, wav_reconstruction, wav_prediction, tag = synth_one_sample(
                        batch,
                        output,
                        vocoder,
                        model_config,
                        preprocess_config,
                    )
                    log(
                        train_logger,
                        fig=fig,
                        tag="Training/step_{}_{}".format(step, tag),
                    )
                    sampling_rate = preprocess_config["preprocessing"]["audio"][
                        "sampling_rate"
                    ]
                    log(
                        train_logger,
                        audio=wav_reconstruction,
                        sampling_rate=sampling_rate,
                        tag="Training/step_{}_{}_reconstructed".format(step, tag),
                    )
                    log(
                        train_logger,
                        audio=wav_prediction,
                        sampling_rate=sampling_rate,
                        tag="Training/step_{}_{}_synthesized".format(step, tag),
                    )

                if step % val_step == 0:
                    model.eval()
                    message = evaluate(model, step, configs, val_logger, vocoder)
                    with open(os.path.join(val_log_path, "log.txt"), "a") as f:
                        f.write(message + "\n")
                    outer_bar.write(message)
                    # Pashto patch: best checkpoint (lowest validation total loss)
                    save_best(model, train_config, step, evaluate.last_losses)
                    if early_stop(train_config, step):
                        save_checkpoint(model, optimizer, train_config, step)
                        print("\nearly stopping at step {}: no better validation loss for {} steps"
                              .format(step, train_config["step"]["early_stop_patience"]))
                        sys.exit(0)

                    model.train()

                if step % save_step == 0:
                    torch.save(
                        {
                            "model": model.module.state_dict(),
                            "optimizer": optimizer._optimizer.state_dict(),
                        },
                        os.path.join(
                            train_config["path"]["ckpt_path"],
                            "{}.pth.tar".format(step),
                        ),
                    )

                if step == total_step:
                    quit()
                step += 1
                outer_bar.update(1)

            inner_bar.update(1)
        # Pashto patch: epoch checkpoints
        stop = time.time() > float(os.environ.get("FS2_STOP_AT", "inf"))
        if train_config["step"].get("save_every_epoch") or stop:
            save_checkpoint(model, optimizer, train_config, step - 1)
        if stop:
            print("\ntime limit reached: stopped after step {}".format(step - 1))
            sys.exit(0)
        epoch += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore_step", type=int, default=0)
    parser.add_argument(
        "-p",
        "--preprocess_config",
        type=str,
        required=True,
        help="path to preprocess.yaml",
    )
    parser.add_argument(
        "-m", "--model_config", type=str, required=True, help="path to model.yaml"
    )
    parser.add_argument(
        "-t", "--train_config", type=str, required=True, help="path to train.yaml"
    )
    args = parser.parse_args()

    # Read Config
    preprocess_config = yaml.load(
        open(args.preprocess_config, "r"), Loader=yaml.FullLoader
    )
    model_config = yaml.load(open(args.model_config, "r"), Loader=yaml.FullLoader)
    train_config = yaml.load(open(args.train_config, "r"), Loader=yaml.FullLoader)
    configs = (preprocess_config, model_config, train_config)

    main(args, configs)
