import torch
from tqdm import tqdm

TQDM_BAR_FORMAT = '{l_bar}{bar:10}| {n_fmt}/{total_fmt} {elapsed}'  # same fixed-width bar as train.py
VAL_COLS = ('Epoch', 'GPU_mem', 'Loss', 'Obj', 'NoObj', 'Pos', 'Dir', 'Temp', 'Instances', 'Size')

def eval(model, device, yolocriterion, val_loader, epoch):
    model.eval()

    running_loss = torch.zeros(6, device=device)  # running MEAN, not raw per-batch loss -- less jumpy

    print(('\n' + '%11s' * len(VAL_COLS)) % VAL_COLS)  # header row, printed once per epoch

    pbar = enumerate(val_loader)
    pbar = tqdm(pbar, total=len(val_loader), bar_format=TQDM_BAR_FORMAT)

    with torch.no_grad():
        for batch_idx, batch in pbar:
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            inputs = batch["video"].to(device)
            targets = batch['targets'].to(device)

            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(inputs)
                total_loss_batch, obj_loss, no_obj_loss, position_loss, direction_loss, temporal_loss = yolocriterion(outputs, targets)

            loss_items = torch.stack([
                total_loss_batch, obj_loss, no_obj_loss,
                position_loss, direction_loss, temporal_loss,
            ]).detach()
            running_loss = (running_loss * batch_idx + loss_items) / (batch_idx + 1)

            mem = f'{torch.cuda.memory_reserved() / 1e9 if torch.cuda.is_available() else 0:.3g}G'
            n_instances = (targets[..., 0] > 0).sum().item()
            pbar.set_description(
                ('%11s' * 2 + '%11.4g' * 8) %
                (f'{epoch + 1}', mem, *running_loss.tolist(), n_instances, inputs.shape[-1])
            )

    return running_loss[0].item(), {
        'val/total_loss':     running_loss[0].item(),
        'val/object_loss':    running_loss[1].item(),
        'val/no_object_loss': running_loss[2].item(),
        'val/position_loss':  running_loss[3].item(),
        'val/direction_loss': running_loss[4].item(),
        'val/temporal_loss':  running_loss[5].item(),
    }
