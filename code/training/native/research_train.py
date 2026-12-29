"""Mixed-precision training for the PersonViT encoder."""

from collections import defaultdict
from hashlib import sha256
from itertools import islice
from time import monotonic

import torch
import torch.distributed as dist

from official_ablation_train import official_losses


PRECISION = {"fp16": torch.float16, "bf16": torch.bfloat16}


def _train_epoch(epoch, model, teacher, batch_loader, sampler, loss_fn, optimizer, scaler, hook, args, device, rank,
                 study=None, scheduler=None):
    sampler.set_epoch(epoch)
    model.train()
    before_epoch = getattr(study, 'before_epoch', None)
    lr_trace = before_epoch(optimizer, scheduler, epoch) if before_epoch is not None else None
    steps_expected = len(batch_loader)
    if args.smoke_steps:
        steps_expected = min(steps_expected, args.smoke_steps)
    count = torch.tensor([steps_expected], dtype=torch.int64, device=device)
    counts = [torch.empty_like(count) for _ in range(dist.get_world_size())]
    dist.all_gather(counts, count)
    if steps_expected < 1 or any(int(value.item()) != steps_expected for value in counts):
        raise RuntimeError("Both ranks must have the same positive number of complete identity batches")

    updated = 0
    diagnostics = defaultdict(float)
    interventions = sha256()
    dtype = PRECISION[args.precision]
    sums = torch.zeros(4, dtype=torch.float64, device=device)
    started = monotonic()
    tracked = {name: tensor for name, tensor in model.module.named_parameters() if name in (
        "official.classifier.weight", "official.base.patch_embed.proj.weight",
    )}
    before = {name: tensor.detach().reshape(-1)[:64].clone() for name, tensor in tracked.items()}
    largest_forward = 0
    auxiliary_gradient_l2 = 0.0
    gradient_proof = None
    sample_audits = []
    study_loss = getattr(study, "supervised_loss", None)
    gradient_audit = getattr(study, "record_gradient_audit", None) if args.smoke_steps else None
    torch.cuda.reset_peak_memory_stats(device)

    def applied_step(_optimizer, _args, _kwargs):
        nonlocal updated
        updated += 1

    counter = optimizer.register_step_post_hook(applied_step)
    try:
        for step, batch in enumerate(islice(batch_loader, steps_expected), 1):
            if study is not None:
                batch, audit = batch[:4], batch[4]
                sample_audits.append(audit)
            batch = [value.to(device, non_blocking=True) for value in batch]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype):
                if hook is None:
                    if study_loss is None:
                        supervised, accuracy, _ = official_losses(batch, model, False, loss_fn, device)
                    else:
                        supervised, accuracy, _ = study_loss(batch, audit, model, loss_fn, device,
                                                             args.variant, epoch, step)
                    auxiliary = supervised.new_zeros(())
                    largest_forward = max(largest_forward, len(batch[0]))
                else:
                    images, pids, labels, confidence, image_keys, clothing = batch
                    expanded, context = hook.prepare_batch(
                        images, pids, labels, confidence, mode=args.variant, epoch=epoch, step=step,
                        seed=args.seed, image_keys=image_keys, clothing=clothing,
                    )
                    largest_forward = max(largest_forward, len(expanded))
                    interventions.update(context.fingerprint().encode("ascii"))
                    # ID logits and synchronized BN statistics use exactly the clean examples.
                    clean_neck = model.module.official.bottleneck.register_forward_pre_hook(
                        lambda _layer, inputs: (inputs[0][:len(images)],),
                    )
                    try:
                        output = model(expanded)
                    finally:
                        clean_neck.remove()
                    with torch.no_grad(), torch.autocast("cuda", enabled=False):
                        reference = teacher(expanded)["global"].float()
                    auxiliary, details = hook.auxiliary_loss(
                        output["global"].float(), context, reference_descriptors=reference,
                    )
                    if args.variant != 'baseline' and auxiliary_gradient_l2 == 0.0 and step <= 4:
                        gradient, = torch.autograd.grad(auxiliary, output['global'], retain_graph=True, allow_unused=True)
                        if gradient is None or not torch.isfinite(gradient).all():
                            raise RuntimeError('The T02 auxiliary loss has a missing or nonfinite descriptor gradient')
                        auxiliary_gradient_l2 = float(gradient.float().norm())
                    for key, value in details.items():
                        if isinstance(value, (float, int)):
                            diagnostics[key] += value
                        elif isinstance(value, torch.Tensor) and value.numel() == 1:
                            diagnostics[key] += value.detach()
                    prefix = {key: output[key][:len(images)] for key in ("global", "logits")}
                    supervised, accuracy, _ = official_losses(batch[:4], lambda _images: prefix, False, loss_fn, device)
                loss = supervised + auxiliary

            finite = loss.detach().isfinite().to(torch.int32)
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError(f"Non-finite loss before update at epoch {epoch}, step {step}")
            scaler.scale(loss).backward()
            updates_before = updated
            scaler.step(optimizer)
            scaler.update()
            if gradient_audit is not None:
                gradient_audit(epoch=epoch, step=step, applied=updated > updates_before)
            if args.target_steps is not None and gradient_proof is None and updated > updates_before:
                gradient_proof = {}
                for name, parameter in tracked.items():
                    gradient = parameter.grad
                    if gradient is None or not torch.isfinite(gradient).all():
                        raise RuntimeError(f'Missing or invalid gradient after accepted update: {name}')
                    gradient_proof[name] = float(gradient.detach().float().norm())
                if len(gradient_proof) != 2 or min(gradient_proof.values()) <= 0:
                    raise RuntimeError('The identity classifier and patch embedding must both receive gradients')
            sums += torch.stack((loss.detach(), supervised.detach(), auxiliary.detach(), accuracy.detach()))
            if rank == 0 and (step == 1 or step % 50 == 0):
                print(f"{args.variant} epoch={epoch} step={step}/{steps_expected} loss={float(loss.detach()):.4f}", flush=True)
    finally:
        counter.remove()

    change = {name: bool(torch.any(before[name] != tensor.detach().reshape(-1)[:64]).item())
              for name, tensor in tracked.items()}
    stats = dict(optimizer_steps=updated, largest_forward_batch=largest_forward, weight_probe_changed=change,
                 auxiliary_gradient_l2=auxiliary_gradient_l2,
                 gpu_peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
                 gpu_peak_reserved_mib=round(torch.cuda.max_memory_reserved(device) / 2**20, 1),
                 intervention_manifest_sha256=interventions.hexdigest() if hook is not None else None,
                 hook_diagnostics={key: float(value) for key, value in diagnostics.items()})
    if args.target_steps is not None:
        stats["first_applied_gradient_l2"] = gradient_proof
    if study is not None:
        stats["augmentation_audit"] = study.record_epoch(args.out, sample_audits, epoch, rank)
    per_rank = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(per_rank, stats)
    if any(row["optimizer_steps"] != updated for row in per_rank):
        raise RuntimeError("The two ranks performed different numbers of optimizer updates")
    if updated and not all(any(row["weight_probe_changed"].values()) for row in per_rank):
        raise RuntimeError("Optimizer steps executed without any observed update to tracked model weights")
    dist.all_reduce(sums)
    total, identity, auxiliary, accuracy = (sums / (steps_expected * dist.get_world_size())).tolist()
    result = dict(epoch=epoch, steps=steps_expected, optimizer_steps=updated, skipped_steps=steps_expected - updated,
                loss=total, identity_and_triplet=identity, auxiliary=auxiliary, train_accuracy=accuracy,
                lr=optimizer.param_groups[0]["lr"], seconds=round(monotonic() - started, 2), per_rank=per_rank)
    if lr_trace is not None:
        result['learning_rates'] = lr_trace
    return result
